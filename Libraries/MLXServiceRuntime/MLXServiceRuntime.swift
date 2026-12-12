// MLXServiceRuntime: transport-neutral model runners for desktop hosts.
//
// One resident model at a time, loaded on demand and evicted on request or on
// cancellation. Hosts own scheduling, transport and process lifecycle; this
// actor owns model loading, input validation and inference.

import CoreImage
import Foundation
import HuggingFace
import MLX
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

public struct MLXServiceRuntimeConfiguration: Sendable {
    /// Download missing model files from the Hugging Face Hub. Off for hosts
    /// that run offline and ship or pre-stage their weights.
    public var allowsDownloads: Bool
    public var hubCache: HubCache
    /// Called before every model load. Throw to refuse the load.
    public var memoryGate: @Sendable () throws -> Void

    public init(
        allowsDownloads: Bool = true,
        hubCache: HubCache = .default,
        memoryGate: @escaping @Sendable () throws -> Void = MLXMemoryGate.requireFreeMemory(
            percent: 15)
    ) {
        self.allowsDownloads = allowsDownloads
        self.hubCache = hubCache
        self.memoryGate = memoryGate
    }
}

public enum MLXMemoryGate {
    /// Refuses a load when system-wide free memory is under `percent`, as
    /// reported by `/usr/bin/memory_pressure -Q`.
    public static func requireFreeMemory(percent minimum: Int) -> @Sendable () throws -> Void {
        {
            let probe = Process()
            probe.executableURL = URL(fileURLWithPath: "/usr/bin/memory_pressure")
            probe.arguments = ["-Q"]
            let output = Pipe()
            probe.standardOutput = output
            probe.standardError = FileHandle.nullDevice
            do { try probe.run() } catch { throw MLXServiceError.memoryPressure }
            let report = output.fileHandleForReading.readDataToEndOfFile()
            probe.waitUntilExit()
            guard probe.terminationStatus == 0,
                let percentLine = String(decoding: report, as: UTF8.self).split(separator: "\n")
                    .first(where: { $0.hasPrefix("System-wide memory free percentage: ") }),
                let percent = Int(percentLine.split(separator: " ").last?.dropLast() ?? ""),
                percent >= minimum
            else { throw MLXServiceError.memoryPressure }
        }
    }
}

public actor MLXServiceRuntime {
    private enum Kind: Equatable { case whisper, language, vision, embedding, vad, diarizer, tts }

    private enum Model {
        case whisper(WhisperEngine)
        case language(ModelContainer)
        case embedding(EmbedderModelContainer)
        case vad(SileroVAD)
        case diarizer(SerialAccessContainer<SortformerModel>)
        case tts(SerialAccessContainer<any SpeechGenerationModel>)
    }

    /// Operations this runtime serves, reported by `.capabilities`.
    public static let operations = [
        "transcribe", "generate", "embed", "detectSpeech", "diarize", "synthesize",
        "capabilities", "ping",
    ]

    private let configuration: MLXServiceRuntimeConfiguration
    private var resident: (id: String, kind: Kind, model: Model)?

    public init(configuration: MLXServiceRuntimeConfiguration = .init()) {
        self.configuration = configuration
    }

    /// Drops the resident model and the MLX buffer cache.
    public func evict() {
        resident = nil
        Memory.clearCache()
    }

    /// Runs one request, emitting its events in order. Throws `MLXServiceError`
    /// or `CancellationError`; the host turns either into its terminal event.
    public func run(_ request: MLXRequest, emit: @Sendable (MLXEvent) -> Void) async throws {
        try Task.checkCancellation()
        guard request.contractVersion == MLXServiceContract.version else {
            throw MLXServiceError.unsupportedContract
        }
        guard request.operation.isModelFree
            || (!request.model.isEmpty && request.model.utf8.count <= MLXServiceLimits.maxModelBytes)
        else { throw MLXServiceError.invalidRequest }
        defer {
            if request.residencyHint == .evictAfter || Task.isCancelled { evict() }
        }
        switch request.operation {
        case .ping:
            return
        case .capabilities:
            emit(
                .capabilities(
                    MLXCapabilities(
                        contractVersion: MLXServiceContract.version, operations: Self.operations)))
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
        case .detectSpeech(let pcm):
            try validate(pcm)
            guard case .vad(let model) = try await load(request.model, kind: .vad) else {
                throw MLXServiceError.modelUnavailable
            }
            let rate = MLXServiceLimits.sampleRate
            let ranges = try model.getSpeechTimestamps(MLXArray(pcm), sampleRate: rate)
            try Task.checkCancellation()
            emit(.speechRanges(ranges.map { Double($0.start) / Double(rate)..<Double($0.end) / Double(rate) }))
        case .diarize(let pcm):
            try validate(pcm)
            guard case .diarizer(let model) = try await load(request.model, kind: .diarizer) else {
                throw MLXServiceError.modelUnavailable
            }
            let turns = try await Self.diarize(pcm, with: model)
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

    private func validate(_ pcm: [Float]) throws {
        guard !pcm.isEmpty,
            pcm.count <= MLXServiceLimits.maxAudioSeconds * MLXServiceLimits.sampleRate,
            pcm.allSatisfy(\.isFinite)
        else { throw MLXServiceError.invalidRequest }
    }

    private static func diarize(
        _ pcm: [Float], with model: SerialAccessContainer<SortformerModel>
    ) async throws -> [MLXSpeakerTurn] {
        let rate = MLXServiceLimits.sampleRate
        let duration = Double(pcm.count) / Double(rate)
        let raw: [(speaker: Int, start: Double, end: Double)] = try await model.read { model in
            try Task.checkCancellation()
            // Centered STFT needs a full window of input, even for a short clip.
            let padding = max(0, model.config.processorConfig.nFft - pcm.count)
            let samples = padding > 0 ? pcm + [Float](repeating: 0, count: padding) : pcm
            var turns: [(speaker: Int, start: Double, end: Double)] = []
            for try await chunk in model.generateStream(audio: MLXArray(samples), sampleRate: rate) {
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
                let speech = try await TTS.loadModel(
                    modelRepo: directory.path, modelType: nil, cache: configuration.hubCache)
                model = .tts(SerialAccessContainer(speech))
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
            let directory = URL(fileURLWithPath: id, isDirectory: true).standardizedFileURL
            try Self.probe(directory.appendingPathComponent("config.json"))
            if requiresTokenizer { try Self.probe(directory.appendingPathComponent("tokenizer.json")) }
            return directory
        }
        guard let repo = Repo.ID(rawValue: id) else { throw MLXServiceError.invalidRequest }
        let cache = configuration.hubCache
        let cached = cache.cachedFilePath(
            repo: repo, kind: .model, revision: "main", filename: "config.json")
        if let cached {
            try Self.probe(cached)
            let directory = cached.deletingLastPathComponent()
            let files = try FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)
            let hasTokenizer = files.contains { $0.lastPathComponent == "tokenizer.json" }
            if !requiresTokenizer || hasTokenizer,
                files.contains(where: { $0.pathExtension == "safetensors" })
            {
                for file in files where file.pathExtension == "safetensors" { try Self.probe(file) }
                return directory
            }
        }
        guard configuration.allowsDownloads else { throw MLXServiceError.modelUnavailable }
        let hub = HubClient(cache: cache)
        let snapshot: URL
        do {
            snapshot = try await hub.downloadSnapshot(
                of: repo,
                matching: ["*.json", "*.safetensors", "*.npz", "*.txt", "*.model", "*.pt"])
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXServiceError.modelUnavailable
        }
        try Self.probe(snapshot.appendingPathComponent("config.json"))
        if requiresTokenizer { try Self.probe(snapshot.appendingPathComponent("tokenizer.json")) }
        return snapshot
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
