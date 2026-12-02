import Foundation
import MLX
import MLXNN

// MARK: - Internal MLX Whisper Model Graph + Weight Loader

private struct NonParameterMLXArray {
    let value: MLXArray
}

final class WhisperModel: Module {
    let config: WhisperConfig
    let generationConfig: WhisperGenerationConfig?
    let tokenizer: WhisperTokenizer
    private let melFiltersBox: NonParameterMLXArray

    var melFilters: MLXArray { melFiltersBox.value }

    @ModuleInfo(key: "model") var model: WhisperSubmodels

    private init(
        config: WhisperConfig,
        generationConfig: WhisperGenerationConfig?,
        tokenizer: WhisperTokenizer,
        melFilters: MLXArray
    ) {
        self.config = config
        self.generationConfig = generationConfig
        self.tokenizer = tokenizer
        self.melFiltersBox = NonParameterMLXArray(value: melFilters)
        self._model.wrappedValue = WhisperSubmodels(config: config)
    }

    // MARK: - Offline Directory Loader

    static func load(from weightsDirectory: URL) throws -> WhisperModel {
        let configURL = weightsDirectory.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw WhisperError.missingConfig(weightsDirectory)
        }
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(WhisperConfig.self, from: configData)

        var generationConfig: WhisperGenerationConfig? = nil
        let generationConfigURL = weightsDirectory.appendingPathComponent("generation_config.json")
        if FileManager.default.fileExists(atPath: generationConfigURL.path),
            let data = try? Data(contentsOf: generationConfigURL)
        {
            generationConfig = try? JSONDecoder().decode(WhisperGenerationConfig.self, from: data)
        }

        let tokenizer = try WhisperTokenizer(
            modelDirectory: weightsDirectory,
            baseConfig: config,
            generationConfig: generationConfig
        )
        let melFilters = try WhisperMelFilters.loadOrCompute(
            weightsDirectory: weightsDirectory,
            nMels: config.numMelBins
        )

        let instance = WhisperModel(
            config: config,
            generationConfig: generationConfig,
            tokenizer: tokenizer,
            melFilters: melFilters
        )

        // Apply MLX affine quantization (Q8 / Q4, group_size=32) when specified in config.json.
        if let quantization = try? JSONDecoder().decode(
            WhisperQuantizedModelConfig.self,
            from: configData
        ).quantization {
            quantize(
                model: instance,
                groupSize: quantization.groupSize,
                bits: quantization.bits,
                filter: { path, module in
                    module is Linear || path.hasSuffix("decoder.embed_tokens")
                }
            )
        }

        let files = try FileManager.default.contentsOfDirectory(
            at: weightsDirectory,
            includingPropertiesForKeys: nil
        )
        let safetensors =
            files
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !safetensors.isEmpty else {
            throw WhisperError.missingWeights(weightsDirectory)
        }

        var weights: [String: MLXArray] = [:]
        for url in safetensors {
            let shard = try MLX.loadArrays(url: url)
            weights.merge(shard) { _, new in new }
        }
        let sanitized = sanitize(weights: weights, config: config)
        try instance.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        eval(instance, instance.melFilters)
        return instance
    }

    // MARK: - Weight Sanitization & Key Remapping

    enum WeightFormat {
        case huggingFace
        case mlxWhisper
    }

    static func detectFormat(_ weights: [String: MLXArray]) -> WeightFormat {
        for key in weights.keys where key.contains(".blocks.") {
            return .mlxWhisper
        }
        return .huggingFace
    }

    static func sanitize(weights: [String: MLXArray], config: WhisperConfig) -> [String: MLXArray] {
        switch detectFormat(weights) {
        case .huggingFace: return sanitizeHuggingFace(weights)
        case .mlxWhisper:
            return sanitizeMlxWhisper(weights, maxSourcePositions: config.maxSourcePositions)
        }
    }

    private static func sanitizeHuggingFace(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        for (rawKey, value) in weights {
            if rawKey == "proj_out.weight" || rawKey == "model.proj_out.weight" {
                continue
            }
            var key = rawKey
            if !key.hasPrefix("model.") && (key.hasPrefix("encoder.") || key.hasPrefix("decoder.")) {
                key = "model." + key
            }
            var newValue = value
            if (key == "model.encoder.conv1.weight" || key == "model.encoder.conv2.weight"),
                newValue.ndim == 3
            {
                // PyTorch Conv1d [out, in, kernel] -> MLX Conv1d [out, kernel, in]
                newValue = newValue.transposed(0, 2, 1)
            }
            sanitized[key] = newValue
        }
        return sanitized
    }

    private static func sanitizeMlxWhisper(
        _ weights: [String: MLXArray],
        maxSourcePositions: Int
    ) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        for (rawKey, value) in weights {
            if rawKey == "alignment_heads" { continue }
            guard let mapped = remapMlxWhisperKey(rawKey) else { continue }
            sanitized[mapped] = value
        }

        let encPosKey = "model.encoder.embed_positions.weight"
        if sanitized[encPosKey] == nil, let conv2 = sanitized["model.encoder.conv2.weight"] {
            sanitized[encPosKey] = whisperSinusoids(
                length: maxSourcePositions, channels: conv2.shape[0]
            )
            .asType(conv2.dtype)
        }
        return sanitized
    }

    static func whisperSinusoids(length: Int, channels: Int) -> MLXArray {
        precondition(channels % 2 == 0, "Whisper sinusoid channels must be even")
        let half = channels / 2
        let logTimescaleIncrement = log(10000.0) / Double(max(half - 1, 1))
        var values = [Float](repeating: 0, count: length * channels)
        for pos in 0 ..< length {
            for i in 0 ..< half {
                let scaledTime = Double(pos) * exp(-logTimescaleIncrement * Double(i))
                values[pos * channels + i] = Float(sin(scaledTime))
                values[pos * channels + half + i] = Float(cos(scaledTime))
            }
        }
        return MLXArray(values).reshaped([length, channels])
    }

    static func remapMlxWhisperKey(_ rawKey: String) -> String? {
        if rawKey == "encoder.positional_embedding" {
            return "model.encoder.embed_positions.weight"
        }
        if rawKey == "decoder.positional_embedding" {
            return "model.decoder.embed_positions.weight"
        }
        if rawKey.hasPrefix("decoder.token_embedding.") {
            return "model.decoder.embed_tokens."
                + String(rawKey.dropFirst("decoder.token_embedding.".count))
        }
        if rawKey == "encoder.conv1.weight" || rawKey == "encoder.conv1.bias"
            || rawKey == "encoder.conv2.weight" || rawKey == "encoder.conv2.bias"
        {
            return "model." + rawKey
        }
        if rawKey.hasPrefix("encoder.ln_post.") {
            return "model.encoder.layer_norm." + String(rawKey.dropFirst("encoder.ln_post.".count))
        }
        if rawKey.hasPrefix("decoder.ln.") {
            return "model.decoder.layer_norm." + String(rawKey.dropFirst("decoder.ln.".count))
        }

        for stem in ["encoder", "decoder"] {
            let blocksPrefix = "\(stem).blocks."
            guard rawKey.hasPrefix(blocksPrefix) else { continue }
            let rest = rawKey.dropFirst(blocksPrefix.count)
            guard let dot = rest.firstIndex(of: ".") else { return nil }
            let layerIndex = String(rest[..<dot])
            let suffix = String(rest[rest.index(after: dot)...])
            guard let mapped = remapBlockSuffix(suffix, isDecoder: stem == "decoder") else {
                return nil
            }
            return "model.\(stem).layers.\(layerIndex).\(mapped)"
        }
        return nil
    }

    private static func remapBlockSuffix(_ suffix: String, isDecoder: Bool) -> String? {
        let attnNameMap: [String: String] = [
            "query": "q_proj", "key": "k_proj", "value": "v_proj", "out": "out_proj",
        ]

        if let rest = stripPrefix(suffix, "attn_ln.") {
            return "self_attn_layer_norm.\(rest)"
        }
        if isDecoder, let rest = stripPrefix(suffix, "cross_attn_ln.") {
            return "encoder_attn_layer_norm.\(rest)"
        }
        if let rest = stripPrefix(suffix, "mlp_ln.") {
            return "final_layer_norm.\(rest)"
        }
        if let rest = stripPrefix(suffix, "mlp1.") {
            return "fc1.\(rest)"
        }
        if let rest = stripPrefix(suffix, "mlp2.") {
            return "fc2.\(rest)"
        }
        if let rest = stripPrefix(suffix, "attn.") {
            return remapAttnSuffix(rest, container: "self_attn", attnNameMap: attnNameMap)
        }
        if isDecoder, let rest = stripPrefix(suffix, "cross_attn.") {
            return remapAttnSuffix(rest, container: "encoder_attn", attnNameMap: attnNameMap)
        }
        return nil
    }

    private static func remapAttnSuffix(
        _ suffix: String,
        container: String,
        attnNameMap: [String: String]
    ) -> String? {
        guard let dot = suffix.firstIndex(of: ".") else { return nil }
        let projName = String(suffix[..<dot])
        let tail = String(suffix[suffix.index(after: dot)...])
        guard let mappedProj = attnNameMap[projName] else { return nil }
        return "\(container).\(mappedProj).\(tail)"
    }

    private static func stripPrefix(_ string: String, _ prefix: String) -> String? {
        guard string.hasPrefix(prefix) else { return nil }
        return String(string.dropFirst(prefix.count))
    }

    // MARK: - Transcription Execution

    func transcribe(
        pcm16kMono samples: [Float],
        options: WhisperTranscriptionOptions,
        onEvent: ((WhisperStreamEvent) -> Void)? = nil
    ) -> WhisperTranscriptionResult {
        let startTime = Date()
        let sampleRate = WhisperAudioConfig.sampleRate
        let hop = WhisperAudioConfig.hopLength
        let totalSamples = samples.count
        let durationSeconds = Double(totalSamples) / Double(sampleRate)

        guard totalSamples > 0 else {
            let empty = WhisperTranscriptionResult(
                text: "",
                segments: [],
                detectedLanguage: options.language,
                durationSeconds: 0,
                promptTokens: 0,
                generationTokens: 0,
                elapsedSeconds: Date().timeIntervalSince(startTime),
                peakMemoryBytes: Memory.peakMemory
            )
            onEvent?(.completed(empty))
            return empty
        }

        let audio = MLXArray(samples)
        let initialPromptTokens = options.initialPrompt.map { tokenizer.encodePromptText($0) } ?? []
        var resolvedLangId = tokenizer.resolveLanguage(options.language)
        var detectedLanguage: String? =
            resolvedLangId.flatMap { tokenizer.idToLanguage[$0] } ?? options.language

        var allTokens: [Int] = []
        var segments: [WhisperSegment] = []
        var totalPromptTokens = 0
        var totalGenerationTokens = 0

        if !options.withTimestamps && totalSamples <= WhisperAudioConfig.chunkLengthSamples {
            let window = transcribeChunk(
                audio: audio,
                windowSeconds: durationSeconds,
                resolvedLanguageId: &resolvedLangId,
                options: options,
                withTimestamps: false,
                initialPromptTokens: initialPromptTokens,
                onTokenDelta: { delta in onEvent?(.token(delta)) }
            )
            totalPromptTokens += window.promptTokens
            totalGenerationTokens += window.tokens.count
            if detectedLanguage == nil { detectedLanguage = window.language }

            let text = tokenizer.decode(tokens: window.tokens).trimmingCharacters(
                in: .whitespacesAndNewlines)
            if !text.isEmpty {
                allTokens.append(contentsOf: window.tokens)
                let seg = WhisperSegment(start: 0, end: durationSeconds, text: text)
                segments.append(seg)
                onEvent?(.segment(seg))
            }
        } else {
            let contentFrames = max(1, (totalSamples + hop - 1) / hop)
            var seek = 0
            while seek < contentFrames {
                if Task.isCancelled { break }
                let segmentFrames = min(WhisperAudioConfig.nFrames, contentFrames - seek)
                let startSample = seek * hop
                let endSample = min(totalSamples, startSample + segmentFrames * hop)
                guard endSample > startSample else { break }

                let offset = Double(startSample) / Double(sampleRate)
                let windowSeconds = Double(endSample - startSample) / Double(sampleRate)

                if options.verbose {
                    let msg = String(
                        format: "[MLXWhisper] window %.2fs..%.2fs\n", offset, offset + windowSeconds)
                    FileHandle.standardError.write(Data(msg.utf8))
                }

                // Only pass `initialPrompt` on the very first window (or when no prior context exists).
                let windowPromptTokens = (seek == 0) ? initialPromptTokens : []

                let window = transcribeChunk(
                    audio: audio[startSample ..< endSample],
                    windowSeconds: windowSeconds,
                    resolvedLanguageId: &resolvedLangId,
                    options: options,
                    withTimestamps: true,
                    initialPromptTokens: windowPromptTokens,
                    onTokenDelta: { delta in onEvent?(.token(delta)) }
                )
                totalPromptTokens += window.promptTokens
                totalGenerationTokens += window.tokens.count
                if detectedLanguage == nil { detectedLanguage = window.language }

                if !window.tokens.isEmpty {
                    let split = WhisperDecoding.splitWindow(
                        tokens: window.tokens,
                        timestampBegin: tokenizer.timestampBeginId,
                        segmentFrames: segmentFrames
                    )
                    for seg in split.segments {
                        let text = tokenizer.decode(tokens: seg.tokens)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !text.isEmpty else { continue }
                        let absStart = min(durationSeconds, max(0.0, offset + seg.start))
                        let absEnd = min(durationSeconds, max(absStart, offset + seg.end))
                        allTokens.append(contentsOf: seg.tokens)
                        let outSeg = WhisperSegment(start: absStart, end: absEnd, text: text)
                        segments.append(outSeg)
                        onEvent?(.segment(outSeg))
                    }
                    seek += max(1, split.seekFrames)
                } else {
                    seek += segmentFrames
                }
            }
        }

        let fullText = tokenizer.decode(tokens: allTokens).trimmingCharacters(
            in: .whitespacesAndNewlines)
        let result = WhisperTranscriptionResult(
            text: fullText,
            segments: segments,
            detectedLanguage: detectedLanguage,
            durationSeconds: durationSeconds,
            promptTokens: totalPromptTokens,
            generationTokens: totalGenerationTokens,
            elapsedSeconds: Date().timeIntervalSince(startTime),
            peakMemoryBytes: Memory.peakMemory
        )
        onEvent?(.completed(result))
        return result
    }

    // MARK: - Single 30s Window Transcription

    private func transcribeChunk(
        audio: MLXArray,
        windowSeconds: Double,
        resolvedLanguageId: inout Int?,
        options: WhisperTranscriptionOptions,
        withTimestamps: Bool,
        initialPromptTokens: [Int],
        onTokenDelta: ((String) -> Void)?
    ) -> (tokens: [Int], promptTokens: Int, language: String?) {
        let features = WhisperAudio.encoderFeatures(audio: audio, melFilters: melFilters)
        let encoderHidden = model.encoder(features)
        eval(encoderHidden)

        // Auto-detect language on the first window when `language == nil` and model is multilingual.
        if resolvedLanguageId == nil && tokenizer.isMultilingual && !tokenizer.languageToId.isEmpty {
            resolvedLanguageId = detectLanguage(encoderHidden: encoderHidden)
        }

        var caches = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
        let promptIds = tokenizer.buildPromptTokens(
            resolvedLanguageId: resolvedLanguageId,
            task: options.task,
            withTimestamps: withTimestamps,
            initialPromptTokens: initialPromptTokens,
            maxPromptPrefix: config.maxTargetPositions / 2 - 1
        )

        let promptArray = MLXArray(promptIds.map(Int32.init)).expandedDimensions(axis: 0)
        var hidden = model.decoder(
            tokens: promptArray,
            startPosition: 0,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        var logitsArray = model.decoder.projectToVocab(hidden[0, -1])
        eval(logitsArray)

        let timestampBegin = tokenizer.timestampBeginId
        let suppressIds = generationConfig?.suppressTokens ?? tokenizer.defaultSuppressTokens
        let beginSuppressIds =
            generationConfig?.beginSuppressTokens ?? tokenizer.defaultBeginSuppressTokens
        let maxWindowTimestampIndex = min(
            1500,
            Int(ceil(windowSeconds / WhisperAudioConfig.timePrecision))
        )

        let maxTokens = max(
            1,
            min(
                withTimestamps
                    ? min(options.maxTokensPerWindow, config.maxTargetPositions / 2)
                    : options.maxTokensPerWindow,
                config.maxTargetPositions - promptIds.count - 1
            )
        )

        var generated: [Int] = []
        var textTokens: [Int] = []
        var previousText = ""
        var segmentStart = 0

        for step in 0 ..< maxTokens {
            if Task.isCancelled { break }

            var stepLogits = logitsArray.asType(.float32).asArray(Float.self)

            // Check no_speech probability on step 0 BEFORE suppressing `<|nospeech|>`.
            if step == 0,
                let noSpeechThreshold = options.noSpeechThreshold,
                let noSpeechId = tokenizer.noSpeechId
            {
                let noSpeechProb = WhisperDecoding.tokenProbability(
                    logits: stepLogits, tokenId: noSpeechId)
                if noSpeechProb > noSpeechThreshold {
                    let detected = resolvedLanguageId.flatMap { tokenizer.idToLanguage[$0] }
                    return ([], promptIds.count, detected)
                }
            }

            if step == 0 && !beginSuppressIds.isEmpty {
                WhisperDecoding.suppress(&stepLogits, ids: beginSuppressIds)
            }
            if !suppressIds.isEmpty {
                WhisperDecoding.suppress(&stepLogits, ids: suppressIds)
            }

            if withTimestamps {
                WhisperDecoding.applyTimestampRules(
                    &stepLogits,
                    generated: generated,
                    timestampBegin: timestampBegin,
                    endOfText: tokenizer.endOfTextId,
                    noTimestamps: tokenizer.noTimestampsId,
                    maxInitialTimestampIndex: options.maxInitialTimestampIndex,
                    maxWindowTimestampIndex: maxWindowTimestampIndex
                )
            } else {
                WhisperDecoding.suppress(&stepLogits, range: timestampBegin ..< stepLogits.count)
            }

            let nextToken = WhisperDecoding.sampleToken(
                logits: stepLogits, temperature: options.temperature)
            if nextToken == tokenizer.endOfTextId { break }
            generated.append(nextToken)

            if nextToken < timestampBegin && !tokenizer.specialTokenIds.contains(nextToken) {
                textTokens.append(nextToken)
                if let trimCount = WhisperDecoding.detectRepetitionLoop(textTokens: textTokens) {
                    // Trim the runaway repetition suffix from `generated`.
                    var removed = 0
                    while removed < trimCount && !generated.isEmpty {
                        let popped = generated.removeLast()
                        if popped < timestampBegin && !tokenizer.specialTokenIds.contains(popped) {
                            removed += 1
                        }
                    }
                    break
                }
            }

            if let onTokenDelta, withTimestamps {
                if nextToken >= timestampBegin,
                    generated.count >= 2,
                    generated[generated.count - 2] < timestampBegin
                {
                    let segText = tokenizer.decode(tokens: Array(generated[segmentStart...]))
                    if !segText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        onTokenDelta(segText)
                    }
                    segmentStart = generated.count
                }
            } else if let onTokenDelta {
                let textSoFar = tokenizer.decode(tokens: generated)
                if let delta = WhisperDecoding.transcriptDelta(from: previousText, to: textSoFar) {
                    onTokenDelta(delta)
                    previousText = textSoFar
                }
            }

            let position = promptIds.count + step
            let tokenArray = MLXArray([Int32(nextToken)]).expandedDimensions(axis: 0)
            hidden = model.decoder(
                tokens: tokenArray,
                startPosition: position,
                encoderHidden: encoderHidden,
                caches: &caches
            )
            logitsArray = model.decoder.projectToVocab(hidden[0, -1])
            eval(logitsArray)

            if generated.count % 128 == 0 {
                Memory.clearCache()
            }
        }

        if !withTimestamps, let onTokenDelta,
            let delta = WhisperDecoding.transcriptDelta(
                from: previousText,
                to: tokenizer.decode(tokens: generated),
                complete: true
            )
        {
            onTokenDelta(delta)
        }

        let detected = resolvedLanguageId.flatMap { tokenizer.idToLanguage[$0] }
        return (generated, promptIds.count, detected)
    }

    private func detectLanguage(encoderHidden: MLXArray) -> Int? {
        var caches = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
        let sot = MLXArray([Int32(tokenizer.startOfTranscriptId)]).expandedDimensions(axis: 0)
        let hidden = model.decoder(
            tokens: sot,
            startPosition: 0,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        let logitsArray = model.decoder.projectToVocab(hidden[0, -1])
        eval(logitsArray)
        let logits = logitsArray.asType(.float32).asArray(Float.self)

        var bestId: Int? = nil
        var bestScore = -Float.infinity
        for id in tokenizer.languageToId.values where id >= 0 && id < logits.count {
            if logits[id] > bestScore {
                bestScore = logits[id]
                bestId = id
            }
        }
        return bestId
    }
}

// MARK: - Quantization Config Mirror

private struct WhisperQuantizedModelConfig: Decodable {
    let quantization: WhisperQuantizationConfig?
}

private struct WhisperQuantizationConfig: Decodable {
    let groupSize: Int
    let bits: Int

    enum CodingKeys: String, CodingKey {
        case groupSize = "group_size"
        case bits
    }
}

// MARK: - Public Swift 6 Actor Facade

/// Thread-safe, `Sendable` actor owning a loaded MLX Whisper model.
///
/// Call `releaseMetalCache()` or let the actor deallocate between phases to reclaim GPU RAM.
public actor WhisperEngine {
    public nonisolated let weightsDirectory: URL
    public nonisolated let config: WhisperConfig
    private var loadedModel: WhisperModel?

    public init(weightsDirectory: URL) throws {
        self.weightsDirectory = weightsDirectory
        let model = try WhisperModel.load(from: weightsDirectory)
        self.config = model.config
        self.loadedModel = model
    }

    /// Transcribe an audio/video file (WAV, MP3, M4A, MOV, MP4) using `AVAssetReader`.
    public func transcribe(
        audioURL: URL,
        options: WhisperTranscriptionOptions = .init()
    ) async throws -> WhisperTranscriptionResult {
        let pcm = try await WhisperAudio.loadPCM16kMono(from: audioURL)
        return try transcribe(pcm16kMono: pcm, options: options)
    }

    /// Transcribe 16 kHz mono Float32 PCM samples directly.
    public func transcribe(
        pcm16kMono samples: [Float],
        options: WhisperTranscriptionOptions = .init()
    ) throws -> WhisperTranscriptionResult {
        let model = try ensureLoaded()
        return model.transcribe(pcm16kMono: samples, options: options)
    }

    /// Stream segment/token updates and the final `WhisperTranscriptionResult`.
    public func transcribeStream(
        pcm16kMono samples: [Float],
        options: WhisperTranscriptionOptions = .init()
    ) -> AsyncThrowingStream<WhisperStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let model = try self.ensureLoaded()
                    _ = model.transcribe(pcm16kMono: samples, options: options) { event in
                        continuation.yield(event)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    /// Drop cached MLX Metal buffers without unloading model weights.
    public func releaseMetalCache() {
        Memory.clearCache()
    }

    /// Unload model weights and release MLX Metal buffer cache.
    public func unload() {
        loadedModel = nil
        Memory.clearCache()
    }

    private func ensureLoaded() throws -> WhisperModel {
        if let loadedModel { return loadedModel }
        let reloaded = try WhisperModel.load(from: weightsDirectory)
        loadedModel = reloaded
        return reloaded
    }
}
