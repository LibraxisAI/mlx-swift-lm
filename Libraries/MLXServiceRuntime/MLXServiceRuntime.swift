// MLXServiceRuntime: transport-neutral model runners for desktop hosts.
//
// One resident model at a time, loaded on demand and evicted on request or on
// cancellation. Hosts own scheduling, transport and process lifecycle; the
// runtime owns model loading, input validation, inference and MLX memory.

import AVFoundation
import CoreImage
import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import MLXAudioTTS
import MLXAudioVAD
import MLXEmbedders
import MLXGuidedGeneration
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXServiceContract
import MLXVLM
import MLXWhisper
import Tokenizers

#if canImport(Darwin)
    import Darwin
#endif

public struct MLXServiceRuntimeConfiguration: Sendable {
    /// Download missing model files from the Hugging Face Hub. Off for hosts
    /// that run offline and ship or pre-stage their weights.
    public var allowsDownloads: Bool
    public var hubCache: HubCache
    /// MLX buffer-cache limit applied when the runtime is created. `nil` keeps
    /// the process-wide value the host already set.
    public var cacheLimitBytes: Int?
    /// Metal library to load MLX kernels from, applied when the runtime is
    /// created. Bundled hosts (an XPC service, a helper tool) pass their
    /// `default.metallib`; `nil` keeps MLX's own lookup.
    public var metalLibrary: URL?
    /// Called before every model load. Throw to refuse the load.
    public var memoryGate: @Sendable () throws -> Void

    public init(
        allowsDownloads: Bool = true,
        hubCache: HubCache = .default,
        cacheLimitBytes: Int? = 64 * 1024 * 1024,
        metalLibrary: URL? = nil,
        memoryGate: @escaping @Sendable () throws -> Void = MLXMemoryGate.requireFreeMemory(
            percent: 15)
    ) {
        self.allowsDownloads = allowsDownloads
        self.hubCache = hubCache
        self.cacheLimitBytes = cacheLimitBytes
        self.metalLibrary = metalLibrary
        self.memoryGate = memoryGate
    }
}

public enum MLXMemoryGate {
    /// Refuses a load when reclaimable system memory is under `percent` of
    /// physical memory. Reads Mach VM statistics in-process, without blocking
    /// on a child process.
    public static func requireFreeMemory(percent minimum: Int) -> @Sendable () throws -> Void {
        {
            guard let percent = availableMemoryPercent(), percent >= minimum else {
                throw MLXServiceError.memoryPressure
            }
        }
    }

    /// Free and inactive pages as a percentage of physical memory, or `nil` when
    /// the statistics are unavailable. XNU already counts speculative pages in
    /// `free_count`, and purgeable pages overlap the active and inactive queues,
    /// so adding either would overstate what is available.
    public static func availableMemoryPercent() -> Int? {
        #if canImport(Darwin)
            var statistics = vm_statistics64_data_t()
            var count = mach_msg_type_number_t(
                MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
            let result = withUnsafeMutablePointer(to: &statistics) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
                }
            }
            let total = ProcessInfo.processInfo.physicalMemory
            let pageSize = UInt64(max(0, sysconf(_SC_PAGESIZE)))
            guard result == KERN_SUCCESS, total > 0, pageSize > 0 else { return nil }
            let pages = UInt64(statistics.free_count) + UInt64(statistics.inactive_count)
            return Int(min(100, pages * pageSize * 100 / total))
        #else
            return nil
        #endif
    }
}

/// Runs service requests one at a time. Concurrent callers queue: a request
/// never starts, loads or evicts while another one is still on the GPU.
public final class MLXServiceRuntime: Sendable {
    /// Operations this runtime serves, reported by `.capabilities`.
    public static let operations = [
        "transcribe", "generate", "embed", "detectSpeech", "diarize", "synthesize",
        "capabilities", "ping",
    ]

    private let engine: SerialAccessContainer<Engine>

    public init(configuration: MLXServiceRuntimeConfiguration = .init()) {
        if let library = configuration.metalLibrary { GPU.metallib = library }
        if let limit = configuration.cacheLimitBytes { Memory.cacheLimit = limit }
        engine = SerialAccessContainer(Engine(configuration: configuration))
    }

    /// Drops the resident model and the MLX buffer cache once the GPU is idle.
    public func evict() async {
        await engine.read { $0.evict() }
    }

    /// Frees the MLX buffer cache once the GPU is idle, keeping the resident
    /// model. For a memory-pressure warning; use `evict()` when critical.
    public func clearCache() async {
        await engine.read { _ in Engine.releaseBuffers() }
    }

    /// Runs one request, emitting its events in order. Throws `MLXServiceError`
    /// or `CancellationError`; the host turns either into its terminal event.
    public func run(_ request: MLXRequest, emit: @Sendable (MLXEvent) -> Void) async throws {
        try await engine.read { engine in try await engine.run(request, emit: emit) }
    }
}

/// Mutable runtime state. Only ever touched inside the runtime's serial container.
private final class Engine {
    private enum Kind: Equatable { case whisper, language, vision, embedding, vad, diarizer, tts }

    private enum Model {
        case whisper(WhisperEngine)
        case language(ModelContainer)
        case embedding(EmbedderModelContainer)
        case vad(SileroVAD)
        case diarizer(SerialAccessContainer<SortformerModel>)
        case tts(SerialAccessContainer<any SpeechGenerationModel>)
    }

    /// Weight files a cached model directory may hold, matching what a download fetches.
    private static let weightExtensions: Set<String> = ["safetensors", "npz", "pt"]

    private let configuration: MLXServiceRuntimeConfiguration
    private var resident: (id: String, kind: Kind, model: Model)?

    init(configuration: MLXServiceRuntimeConfiguration) {
        self.configuration = configuration
    }

    func evict() {
        // Drain the GPU before the model's arrays are released, then flush.
        Stream.defaultStream.synchronize()
        resident = nil
        Memory.clearCache()
    }

    /// Waits for queued GPU work, then frees the MLX buffer cache.
    static func releaseBuffers() {
        Stream.defaultStream.synchronize()
        Memory.clearCache()
    }

    func run(_ request: MLXRequest, emit: @Sendable (MLXEvent) -> Void) async throws {
        try Task.checkCancellation()
        guard request.contractVersion == MLXServiceContractVersion.current else {
            throw MLXServiceError.unsupportedContract
        }
        guard request.operation.isModelFree
            || (!request.model.isEmpty && request.model.utf8.count <= MLXServiceLimits.maxModelBytes)
        else { throw MLXServiceError.invalidRequest }
        if request.operation.isModelFree {
            try perform(request.operation, emit: emit)
            return
        }
        defer {
            if request.residencyHint == .evictAfter || Task.isCancelled {
                evict()
            } else {
                // Keep the weights warm, drop the per-request temporaries.
                Self.releaseBuffers()
            }
        }
        do {
            try await infer(request, emit: emit)
        } catch let error as MLXServiceError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if Task.isCancelled { throw CancellationError() }
            throw MLXServiceError.inferenceFailed
        }
    }

    private func perform(_ operation: MLXOperation, emit: @Sendable (MLXEvent) -> Void) throws {
        switch operation {
        case .capabilities:
            emit(
                .capabilities(
                    MLXCapabilities(
                        contractVersion: MLXServiceContractVersion.current,
                        operations: MLXServiceRuntime.operations)))
        case .ping:
            return
        default:
            throw MLXServiceError.invalidRequest
        }
    }

    private func infer(_ request: MLXRequest, emit: @Sendable (MLXEvent) -> Void) async throws {
        switch request.operation {
        case .ping, .capabilities:
            throw MLXServiceError.invalidRequest
        case .transcribe(let pcm, let language, let hotwords):
            try validate(pcm)
            guard hotwords.count <= MLXServiceLimits.maxHotwords,
                hotwords.allSatisfy({ $0.utf8.count <= MLXServiceLimits.maxHotwordBytes }),
                language.rawValue.utf8.count <= MLXServiceLimits.maxLanguageBytes
            else { throw MLXServiceError.invalidRequest }
            guard case .whisper(let model) = try await load(request.model, kind: .whisper) else {
                throw MLXServiceError.modelUnavailable
            }
            let options = WhisperTranscriptionOptions(
                language: language.whisperCode, alignWords: true,
                hotwords: hotwords.map { .init(term: $0, boost: 2) })
            let result = try await model.transcribe(pcm16kMono: pcm, options: options)
            try Task.checkCancellation()
            emit(
                .transcription(
                    text: result.text, language: language.tag(detected: result.detectedLanguage),
                    words: result.segments.flatMap { segment in
                        (segment.words ?? []).map {
                            MLXWord(
                                text: $0.word, start: $0.start, end: $0.end,
                                probability: $0.probability)
                        }
                    },
                    metrics: MLXTranscriptionMetrics(
                        audioSeconds: result.durationSeconds,
                        elapsedSeconds: result.elapsedSeconds,
                        generatedTokens: result.generationTokens,
                        noSpeechProbability: result.noSpeechProb,
                        averageLogProbability: result.avgLogprob,
                        compressionRatio: result.compressionRatio,
                        discardedHallucinationSegments: result.discardedHallucinationSegments)))
        case .generate(let prompt, let imageData, let maxTokens, let jsonSchema):
            guard !prompt.isEmpty, prompt.utf8.count <= MLXServiceLimits.maxPromptBytes,
                (1...MLXServiceLimits.maxGenerationTokens).contains(maxTokens),
                imageData.count <= MLXServiceLimits.maxImages,
                jsonSchema.map({ $0.utf8.count <= MLXServiceLimits.maxJSONSchemaBytes }) ?? true
            else { throw MLXServiceError.invalidRequest }
            let images = try imageData.map { data in
                guard let image = CIImage(data: data),
                    Double(image.extent.width) <= MLXServiceLimits.maxImageSide,
                    Double(image.extent.height) <= MLXServiceLimits.maxImageSide
                else { throw MLXServiceError.invalidRequest }
                return UserInput.Image.ciImage(image)
            }
            guard
                case .language(let model) = try await load(
                    request.model, kind: images.isEmpty ? .language : .vision)
            else { throw MLXServiceError.modelUnavailable }
            try await generate(
                model, prompt: prompt, images: images, maxTokens: maxTokens,
                jsonSchema: jsonSchema, emit: emit)
        case .embed(let text):
            guard !text.isEmpty, text.utf8.count <= MLXServiceLimits.maxEmbedBytes else {
                throw MLXServiceError.invalidRequest
            }
            guard case .embedding(let model) = try await load(request.model, kind: .embedding)
            else { throw MLXServiceError.modelUnavailable }
            let vector = await model.perform { context in
                let tokens = Array(
                    context.tokenizer.encode(text: text, addSpecialTokens: true)
                        .prefix(MLXServiceLimits.maxEmbedTokens))
                let input = MLXArray(tokens).expandedDimensions(axis: 0)
                let mask = MLXArray.ones(like: input)
                let output = context.model(
                    input, positionIds: nil, tokenTypeIds: nil, attentionMask: mask)
                return context.pooling(output, mask: mask, normalize: true, applyLayerNorm: true)
                    .asArray(Float.self)
            }
            try Task.checkCancellation()
            emit(.embedding(vector))
        case .detectSpeech(let audio):
            let pcm = try Self.analysisSamples(audio)
            guard case .vad(let model) = try await load(request.model, kind: .vad) else {
                throw MLXServiceError.modelUnavailable
            }
            let rate = Double(MLXServiceLimits.sampleRate)
            let ranges = try model.getSpeechTimestamps(
                MLXArray(pcm), sampleRate: MLXServiceLimits.sampleRate)
            try Task.checkCancellation()
            emit(.speechRanges(ranges.map { Double($0.start) / rate..<Double($0.end) / rate }))
        case .diarize(let audio, let options):
            guard options.chunkSeconds.map({ $0.isFinite && (0.5...60).contains($0) }) ?? true,
                options.threshold.map({ $0.isFinite && (0...1).contains($0) }) ?? true
            else { throw MLXServiceError.invalidRequest }
            let pcm = try Self.analysisSamples(audio)
            guard case .diarizer(let model) = try await load(request.model, kind: .diarizer) else {
                throw MLXServiceError.modelUnavailable
            }
            let turns = try await Self.diarize(pcm, options: options, with: model)
            try Task.checkCancellation()
            emit(.speakerTurns(turns))
        case .synthesize(let text, let voice, let language):
            guard !text.isEmpty, text.utf8.count <= MLXServiceLimits.maxSpeechTextBytes,
                voice.map(Self.isPlainField(maxBytes: MLXServiceLimits.maxVoiceBytes)) ?? true,
                language.map(Self.isPlainField(maxBytes: MLXServiceLimits.maxLanguageBytes)) ?? true
            else { throw MLXServiceError.invalidRequest }
            guard case .tts(let model) = try await load(request.model, kind: .tts) else {
                throw MLXServiceError.modelUnavailable
            }
            // Await the synthesis itself so cancellation never overlaps another
            // model with still-running audio kernels from a detached stream producer.
            let (samples, rate) = try await model.read { model in
                let audio = try await model.generate(
                    text: text, voice: voice, refAudio: nil, refText: nil, language: language,
                    generationParameters: model.defaultGenerationParameters)
                return (audio.asArray(Float.self), model.sampleRate)
            }
            try Task.checkCancellation()
            // Non-finite samples would break every host's encoder; an overlong
            // render is a runaway decode, not speech.
            guard rate > 0, !samples.isEmpty,
                samples.count <= rate * MLXServiceLimits.maxSpeechOutputSeconds,
                samples.allSatisfy(\.isFinite)
            else { throw MLXServiceError.inferenceFailed }
            for start in stride(from: 0, to: samples.count, by: rate) {
                try Task.checkCancellation()
                emit(
                    .pcm(
                        samples: Array(samples[start..<min(start + rate, samples.count)]),
                        sampleRate: rate))
            }
        }
    }

    private static func isPlainField(maxBytes: Int) -> (String) -> Bool {
        { value in
            !value.isEmpty && value.utf8.count <= maxBytes
                && value.unicodeScalars.allSatisfy { !CharacterSet.controlCharacters.contains($0) }
        }
    }

    /// Resolves analysis audio to 16 kHz mono samples within the analysis limits.
    private static func analysisSamples(_ source: MLXAudioSource) throws -> [Float] {
        let rate = MLXServiceLimits.sampleRate
        let samples: [Float]
        switch source {
        case .pcm16kMono(let pcm):
            guard pcm.count <= MLXServiceLimits.maxAnalysisPCMSeconds * rate else {
                throw MLXServiceError.invalidRequest
            }
            samples = pcm
        case .file(let path):
            let url = try localURL(path, maxBytes: MLXServiceLimits.maxAudioPathBytes)
            let file: AVAudioFile
            do { file = try AVAudioFile(forReading: url) } catch {
                throw MLXServiceError.invalidRequest
            }
            let sourceRate = file.processingFormat.sampleRate
            guard sourceRate > 0,
                Double(file.length) / sourceRate <= Double(MLXServiceLimits.maxAnalysisFileSeconds)
            else { throw MLXServiceError.invalidRequest }
            do {
                samples = try loadAudioArray(from: url, sampleRate: rate).1.asArray(Float.self)
            } catch {
                throw MLXServiceError.invalidRequest
            }
        }
        guard !samples.isEmpty, samples.allSatisfy(\.isFinite) else {
            throw MLXServiceError.invalidRequest
        }
        return samples
    }

    /// An absolute path without parent references or NUL, with symlinks resolved
    /// (Hub snapshots link into the blob store).
    private static func localURL(_ path: String, maxBytes: Int) throws -> URL {
        guard path.hasPrefix("/"), path.utf8.count <= maxBytes, !path.contains("\0"),
            !path.split(separator: "/").contains("..")
        else { throw MLXServiceError.invalidRequest }
        return URL(fileURLWithPath: path).resolvingSymlinksInPath()
    }

    private func validate(_ pcm: [Float]) throws {
        guard !pcm.isEmpty,
            pcm.count <= MLXServiceLimits.maxAudioSeconds * MLXServiceLimits.sampleRate,
            pcm.allSatisfy(\.isFinite)
        else { throw MLXServiceError.invalidRequest }
    }

    private static func diarize(
        _ pcm: [Float], options: MLXDiarizationOptions,
        with model: SerialAccessContainer<SortformerModel>
    ) async throws -> [MLXSpeakerTurn] {
        let rate = MLXServiceLimits.sampleRate
        let duration = Double(pcm.count) / Double(rate)
        let raw: [(speaker: Int, start: Double, end: Double)] = try await model.read { model in
            try Task.checkCancellation()
            // Centered STFT needs a full window of input, even for a short clip.
            let padding = max(0, model.config.processorConfig.nFft - pcm.count)
            let samples = padding > 0 ? pcm + [Float](repeating: 0, count: padding) : pcm
            var turns: [(speaker: Int, start: Double, end: Double)] = []
            let stream = model.generateStream(
                audio: MLXArray(samples), sampleRate: rate,
                chunkDuration: options.chunkSeconds ?? 5, threshold: options.threshold ?? 0.5)
            for try await chunk in stream {
                try Task.checkCancellation()
                turns.append(
                    contentsOf: chunk.segments.map {
                        (speaker: $0.speaker, start: Double($0.start), end: Double($0.end))
                    })
            }
            return turns
        }
        return MLXSpeakerTimeline.normalize(raw, duration: duration)
    }

    private func load(_ id: String, kind: Kind) async throws -> Model {
        if let resident, resident.id == id, resident.kind == kind { return resident.model }
        evict()
        let directory = try await modelDirectory(id, requiresTokenizer: kind == .whisper)
        try Task.checkCancellation()
        try configuration.memoryGate()
        let model: Model
        do {
            switch kind {
            case .whisper:
                model = .whisper(try WhisperEngine(weightsDirectory: directory))
            case .language:
                model = .language(
                    try await LLMModelFactory.shared.loadContainer(
                        from: directory, using: #huggingFaceTokenizerLoader()))
            case .vision:
                model = .language(
                    try await VLMModelFactory.shared.loadContainer(
                        from: directory, using: #huggingFaceTokenizerLoader()))
            case .embedding:
                model = .embedding(
                    try await EmbedderModelFactory.shared.loadContainer(
                        from: directory, using: #huggingFaceTokenizerLoader()))
            case .vad:
                model = .vad(try SileroVAD.fromModelDirectory(directory))
            case .diarizer:
                let sortformer = try SortformerModel.fromModelDirectory(directory)
                guard sortformer.config.processorConfig.samplingRate == MLXServiceLimits.sampleRate
                else { throw MLXServiceError.modelUnavailable }
                model = .diarizer(SerialAccessContainer(sortformer))
            case .tts:
                model = .tts(SerialAccessContainer(try await loadSpeechModel(id, from: directory)))
            }
        } catch let error as MLXServiceError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXServiceError.modelUnavailable
        }
        try Task.checkCancellation()
        resident = (id, kind, model)
        return model
    }

    /// OmniVoice has no local-directory loader in `TTS.loadModel`, and its
    /// checkpoint name selects BF16 or row-wise INT8 storage, so it loads here
    /// with the requested id as that name. Every other family goes through
    /// `TTS.loadModel`, which reads the model type from the directory.
    private func loadSpeechModel(_ id: String, from directory: URL) async throws
        -> any SpeechGenerationModel
    {
        if Self.modelType(in: directory) == "omnivoice" {
            return try await OmniVoiceModel.fromModelDirectory(directory, checkpointName: id)
        }
        return try await TTS.loadModel(
            modelRepo: directory.path, modelType: nil, cache: configuration.hubCache)
    }

    private static func modelType(in directory: URL) -> String? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let type = object["model_type"] as? String
        else { return nil }
        return type.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private func generate(
        _ model: ModelContainer, prompt: String, images: sending [UserInput.Image], maxTokens: Int,
        jsonSchema: String?, emit: @Sendable (MLXEvent) -> Void
    ) async throws {
        let input = try await model.prepare(input: UserInput(prompt: prompt, images: images))
        try Task.checkCancellation()
        var parameters = MLXLMCommon.GenerateParameters(maxTokens: maxTokens, temperature: 0)
        parameters.kvBits = 8
        if let jsonSchema {
            let tokenizer = await model.tokenizer
            let configuration = await model.configuration
            guard let eos = tokenizer.eosTokenId, let grammarEOS = Int32(exactly: eos) else {
                throw MLXServiceError.modelUnavailable
            }
            var stops = Set([eos])
            stops.formUnion(configuration.eosTokenIds)
            for token in configuration.extraEOSTokens {
                if let stop = tokenizer.convertTokenToId(token) { stops.insert(stop) }
            }
            let vocabulary = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
            let grammarTokenizer = try GrammarTokenizer(
                vocab: vocabulary.vocab, vocabType: vocabulary.vocabType,
                eosTokenId: grammarEOS, stopTokenIds: stops.sorted())
            let constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer, jsonSchema: jsonSchema, anyWhitespace: false)
            try await model.perform(nonSendable: input) { context, prepared in
                try Task.checkCancellation()
                defer { Stream.defaultStream.synchronize() }
                _ = try GuidedGenerationLoop.run(
                    input: prepared, context: context, constraint: constraint,
                    maxTokens: maxTokens, vocabSize: grammarTokenizer.vocabSize, kvBits: 8
                ) { chunk in
                    guard !Task.isCancelled else { return false }
                    emit(.text(chunk))
                    return true
                }
            }
            try Task.checkCancellation()
            return
        }
        let (stream, producer) = try await model.generateTask(input: input, parameters: parameters)
        try await withTaskCancellationHandler {
            for await event in stream {
                if Task.isCancelled { break }
                if case .chunk(let text) = event { emit(.text(text)) }
            }
            await producer.value
            try Task.checkCancellation()
        } onCancel: {
            producer.cancel()
        }
    }

    /// Resolves `id` to a model directory: an absolute local path as is, or a
    /// Hub repository from the cache, downloading only when allowed.
    private func modelDirectory(_ id: String, requiresTokenizer: Bool) async throws -> URL {
        if id.hasPrefix("/") {
            let directory = try Self.localURL(id, maxBytes: MLXServiceLimits.maxModelBytes)
            try Self.probe(directory.appendingPathComponent("config.json"))
            if requiresTokenizer { try Self.probe(directory.appendingPathComponent("tokenizer.json")) }
            let weights = try Self.weightFiles(in: directory)
            guard !weights.isEmpty else { throw MLXServiceError.modelUnavailable }
            for file in weights { try Self.probe(file) }
            return directory
        }
        guard let repo = Repo.ID(rawValue: id) else { throw MLXServiceError.invalidRequest }
        let cache = configuration.hubCache
        let cached = cache.cachedFilePath(
            repo: repo, kind: .model, revision: "main", filename: "config.json")
        if let cached {
            try Self.probe(cached)
            let directory = cached.deletingLastPathComponent()
            let weights = try Self.weightFiles(in: directory)
            let hasTokenizer = FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("tokenizer.json").path)
            if !weights.isEmpty, !requiresTokenizer || hasTokenizer {
                for file in weights { try Self.probe(file) }
                return directory
            }
        }
        guard configuration.allowsDownloads else { throw MLXServiceError.modelUnavailable }
        let hub = HubClient(cache: cache)
        let snapshot: URL
        do {
            snapshot = try await hub.downloadSnapshot(
                of: repo,
                matching: ["*.json", "*.txt", "*.model"]
                    + Self.weightExtensions.sorted().map { "*.\($0)" })
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXServiceError.modelUnavailable
        }
        try Self.probe(snapshot.appendingPathComponent("config.json"))
        if requiresTokenizer { try Self.probe(snapshot.appendingPathComponent("tokenizer.json")) }
        return snapshot
    }

    private static func weightFiles(in directory: URL) throws -> [URL] {
        guard
            let files = try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)
        else { throw MLXServiceError.modelUnavailable }
        return files.filter { weightExtensions.contains($0.pathExtension) }
    }

    /// Reads one byte, so an evicted iCloud or not-yet-materialized file fails here
    /// instead of deep inside a model loader.
    private static func probe(_ file: URL) throws {
        guard let handle = try? FileHandle(forReadingFrom: file) else {
            throw MLXServiceError.modelUnavailable
        }
        defer { try? handle.close() }
        guard (try? handle.read(upToCount: 1))??.count == 1 else {
            throw MLXServiceError.modelUnavailable
        }
    }
}
