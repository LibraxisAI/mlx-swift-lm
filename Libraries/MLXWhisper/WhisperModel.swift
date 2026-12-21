import Foundation
import MLX
import MLXNN

#if canImport(CryptoKit)
import CryptoKit
#endif

// MARK: - Internal MLX Whisper Model Graph + Weight Loader

private struct NonParameterMLXArray {
    let value: MLXArray
}

final class WhisperModel: Module {
    let config: WhisperConfig
    let generationConfig: WhisperGenerationConfig?
    let tokenizer: WhisperTokenizer
    let alignmentHeads: [(layer: Int, head: Int)]
    let modelMetadata: WhisperModelMetadata
    private let melFiltersBox: NonParameterMLXArray

    var melFilters: MLXArray { melFiltersBox.value }

    @ModuleInfo(key: "model") var model: WhisperSubmodels

    private init(
        config: WhisperConfig,
        generationConfig: WhisperGenerationConfig?,
        tokenizer: WhisperTokenizer,
        alignmentHeads: [(layer: Int, head: Int)],
        modelMetadata: WhisperModelMetadata,
        melFilters: MLXArray
    ) {
        self.config = config
        self.generationConfig = generationConfig
        self.tokenizer = tokenizer
        self.alignmentHeads = alignmentHeads
        self.modelMetadata = modelMetadata
        self.melFiltersBox = NonParameterMLXArray(value: melFilters)
        self._model.wrappedValue = WhisperSubmodels(config: config)
    }

    /// Extract validated `(layer, head)` cross-attention alignment pairs from
    /// `generation_config.json` (Transformers layout) or the `alignment_heads`
    /// tensor in `weights.safetensors` (OpenAI / MLX layout). Never invents heads.
    static func parseAlignmentHeads(
        generationConfig: WhisperGenerationConfig?,
        weights: [String: MLXArray],
        config: WhisperConfig
    ) -> [(layer: Int, head: Int)] {
        let maxLayer = config.decoderLayers
        let maxHead = config.decoderAttentionHeads

        if let pairs = generationConfig?.alignmentHeads, !pairs.isEmpty {
            var parsed: [(layer: Int, head: Int)] = []
            parsed.reserveCapacity(pairs.count)
            for pair in pairs {
                guard pair.count == 2 else { return [] }
                let layer = pair[0]
                let head = pair[1]
                guard layer >= 0, layer < maxLayer, head >= 0, head < maxHead else { return [] }
                parsed.append((layer: layer, head: head))
            }
            return parsed
        }

        if let tensor = weights["alignment_heads"],
            tensor.ndim == 2,
            tensor.shape[1] == 2,
            tensor.shape[0] > 0
        {
            let flat = tensor.asType(.int32).asArray(Int32.self)
            let count = tensor.shape[0]
            guard flat.count == count * 2 else { return [] }
            var parsed: [(layer: Int, head: Int)] = []
            parsed.reserveCapacity(count)
            for i in 0 ..< count {
                let layer = Int(flat[i * 2])
                let head = Int(flat[i * 2 + 1])
                guard layer >= 0, layer < maxLayer, head >= 0, head < maxHead else { return [] }
                parsed.append((layer: layer, head: head))
            }
            return parsed
        }

        return []
    }

    // MARK: - Offline Directory Loader

    static func load(
        from weightsDirectory: URL,
        weightsFile: String? = nil
    ) throws -> WhisperModel {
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

        let quantization = try? JSONDecoder().decode(
            WhisperQuantizedModelConfig.self,
            from: configData
        ).quantization

        let makeInstance = {
            (alignmentHeads: [(layer: Int, head: Int)], primaryWeightsURL: URL?) -> WhisperModel in
            let metadata = buildModelMetadata(
                weightsDirectory: weightsDirectory,
                primaryWeightsURL: primaryWeightsURL,
                quantization: quantization
            )
            let instance = WhisperModel(
                config: config,
                generationConfig: generationConfig,
                tokenizer: tokenizer,
                alignmentHeads: alignmentHeads,
                modelMetadata: metadata,
                melFilters: melFilters
            )
            if let quantization {
                quantize(
                    model: instance,
                    groupSize: quantization.groupSize,
                    bits: quantization.bits,
                    filter: { path, module in
                        module is Linear || path.hasSuffix("decoder.embed_tokens")
                    }
                )
            }
            return instance
        }

        if let weightsFile {
            let fileURL = weightsDirectory.appendingPathComponent(weightsFile)
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                throw WhisperError.missingWeights(weightsDirectory)
            }
            let weights = try MLX.loadArrays(url: fileURL)
            let alignmentHeads = parseAlignmentHeads(
                generationConfig: generationConfig,
                weights: weights,
                config: config
            )
            let instance = makeInstance(alignmentHeads, fileURL)
            let sanitized = sanitize(weights: weights, config: config)
            try instance.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
            eval(instance, instance.melFilters)
            return instance
        }

        let preferredSingleFiles = ["weights.safetensors", "model.safetensors"]
            .map { weightsDirectory.appendingPathComponent($0) }
            .filter { FileManager.default.fileExists(atPath: $0.path) }
        if !preferredSingleFiles.isEmpty {
            var lastError: Error?
            for candidate in preferredSingleFiles {
                do {
                    let weights = try MLX.loadArrays(url: candidate)
                    let alignmentHeads = parseAlignmentHeads(
                        generationConfig: generationConfig,
                        weights: weights,
                        config: config
                    )
                    let instance = makeInstance(alignmentHeads, candidate)
                    let sanitized = sanitize(weights: weights, config: config)
                    try instance.update(
                        parameters: ModuleParameters.unflattened(sanitized), verify: .all)
                    eval(instance, instance.melFilters)
                    return instance
                } catch {
                    lastError = error
                }
            }
            throw lastError ?? WhisperError.missingWeights(weightsDirectory)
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
        let alignmentHeads = parseAlignmentHeads(
            generationConfig: generationConfig,
            weights: weights,
            config: config
        )
        let instance = makeInstance(
            alignmentHeads, safetensors.count == 1 ? safetensors.first : nil)
        let sanitized = sanitize(weights: weights, config: config)
        try instance.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        eval(instance, instance.melFilters)
        return instance
    }

    private static func buildModelMetadata(
        weightsDirectory: URL,
        primaryWeightsURL: URL?,
        quantization: WhisperQuantizationConfig?
    ) -> WhisperModelMetadata {
        let modelId = sanitizedModelIdentifier(for: weightsDirectory)
        let lowered = modelId.lowercased() + " " + weightsDirectory.path.lowercased()
        let precision: String
        if let quantization {
            switch quantization.bits {
            case 8: precision = "q8"
            case 4: precision = lowered.contains("gptq") ? "q4_gptq" : "q4"
            default: precision = "q\(quantization.bits)"
            }
        } else if lowered.contains("q4") {
            precision = lowered.contains("gptq") ? "q4_gptq" : "q4"
        } else if lowered.contains("q8") {
            precision = "q8"
        } else if lowered.contains("bf16") {
            precision = "bf16"
        } else {
            precision = "fp16"
        }
        let sha256 = primaryWeightsURL.flatMap(streamSHA256Hex(of:))
        return WhisperModelMetadata(
            modelId: modelId,
            format: "safetensors",
            precision: precision,
            weightsSha256: sha256,
            adapterId: nil
        )
    }

    private static func sanitizedModelIdentifier(for directory: URL) -> String {
        let components = directory.standardized.pathComponents
        if let modelsComponent = components.last(where: { $0.hasPrefix("models--") }) {
            let repoPart = String(modelsComponent.dropFirst("models--".count))
            let segments = repoPart.components(separatedBy: "--").filter { !$0.isEmpty }
            if segments.count >= 2 {
                return segments.joined(separator: "/")
            }
            if let only = segments.first {
                return only
            }
        }
        let last = directory.standardized.lastPathComponent
        return last.isEmpty ? "whisper" : last
    }

    private static func streamSHA256Hex(of url: URL) -> String? {
        #if canImport(CryptoKit)
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        var hasher = SHA256()
        let chunkSize = 1024 * 1024
        while let data = try? handle.read(upToCount: chunkSize), !data.isEmpty {
            hasher.update(data: data)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
        #else
        return nil
        #endif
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
            if !key.hasPrefix("model.") && (key.hasPrefix("encoder.") || key.hasPrefix("decoder."))
            {
                key = "model." + key
            }
            var newValue = value
            if key == "model.encoder.conv1.weight" || key == "model.encoder.conv2.weight",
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

    // MARK: - Language Detection

    func detectLanguage(pcm16kMono samples: [Float]) throws -> (
        language: String, elapsedSeconds: Double
    ) {
        let startTime = Date()
        guard !samples.isEmpty else {
            throw WhisperError.audioLoadFailed("Audio buffer is empty")
        }
        let window =
            samples.count > WhisperAudioConfig.chunkLengthSamples
            ? Array(samples.prefix(WhisperAudioConfig.chunkLengthSamples))
            : samples
        let features = WhisperAudio.encoderFeatures(audio: MLXArray(window), melFilters: melFilters)
        let encoderHidden = model.encoder(features)
        eval(encoderHidden)

        let language: String
        if tokenizer.isMultilingual && !tokenizer.languageToId.isEmpty {
            guard let langId = detectLanguage(encoderHidden: encoderHidden),
                let code = tokenizer.idToLanguage[langId]
            else {
                throw WhisperError.audioLoadFailed("Unable to detect language from audio")
            }
            language = code
        } else {
            language = "en"
        }
        return (language, Date().timeIntervalSince(startTime))
    }

    // MARK: - Transcription Execution

    private struct PendingSegment {
        let start: Double
        let end: Double
        let text: String
        let rawTokens: [Int]
        let noSpeechProb: Double?
        let avgLogprob: Double?
        let compressionRatio: Double?
        let temperature: Double?
        let filteredTokenRange: Range<Int>?
        let discardedInWindow: Bool
    }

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
        let hotwordProcessor = WhisperHotwordLogitProcessor(
            tokenizer: tokenizer,
            hotwords: options.hotwords
        )
        let canComputeAlignment = options.alignWords && !alignmentHeads.isEmpty
        var resolvedLangId = tokenizer.resolveLanguage(options.language)
        var detectedLanguage: String? =
            resolvedLangId.flatMap { tokenizer.idToLanguage[$0] } ?? options.language

        var allTokens: [Int] = []
        var segments: [WhisperSegment] = []
        var totalPromptTokens = 0
        var totalGenerationTokens = 0
        var totalDiscardedSegments = 0
        var capturedSingleWindowAlignment: WhisperAlignmentData? = nil
        var windowMetrics: [WhisperDecoding.WindowMetrics] = []

        if totalSamples <= WhisperAudioConfig.chunkLengthSamples
            && (!options.withTimestamps || options.alignWords)
        {
            let window = transcribeChunk(
                audio: audio,
                windowSeconds: durationSeconds,
                resolvedLanguageId: &resolvedLangId,
                options: options,
                withTimestamps: options.withTimestamps,
                initialPromptTokens: initialPromptTokens,
                hotwordProcessor: hotwordProcessor,
                retainEncoderHidden: canComputeAlignment
            )
            totalPromptTokens += window.promptTokens
            totalGenerationTokens += window.tokens.count
            totalDiscardedSegments += window.discardedCount
            if detectedLanguage == nil { detectedLanguage = window.language }

            let eot = tokenizer.endOfTextId
            let timestampBegin = tokenizer.timestampBeginId
            var windowRetainedTokens: [Int] = []
            var windowRetainedLogprobs: [Float] = []
            var windowFilteredTokens: [Int] = []
            var pendingSegments: [PendingSegment] = []
            var discardedInWindow = window.discardedCount > 0

            if !window.tokens.isEmpty {
                let hasParallelLogprobs = window.tokenLogprobs.count == window.tokens.count
                let windowNoSpeech = window.noSpeechProb.map(Double.init)

                if options.withTimestamps {
                    let segmentFrames = max(1, (totalSamples + hop - 1) / hop)
                    let split = WhisperDecoding.splitWindow(
                        tokens: window.tokens,
                        timestampBegin: timestampBegin,
                        segmentFrames: segmentFrames,
                        includeUnfinishedTrailing: true
                    )
                    for seg in split.segments {
                        let text = tokenizer.decode(tokens: seg.tokens)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !text.isEmpty else { continue }
                        let absStart = min(durationSeconds, max(0.0, seg.start))
                        let absEnd = min(durationSeconds, max(absStart, seg.end))
                        let segLogprobs =
                            hasParallelLogprobs ? Array(window.tokenLogprobs[seg.tokenRange]) : []
                        let segAvgLogprob = segmentMeanLogprob(
                            tokens: seg.tokens,
                            logprobs: segLogprobs,
                            fallback: window.avgLogprob
                        )
                        let segCompressionRatio = Double(
                            WhisperDecoding.compressionRatio(text: text))
                        if WhisperDecoding.shouldDiscardSegment(
                            noSpeechProb: windowNoSpeech,
                            avgLogprob: segAvgLogprob,
                            compressionRatio: segCompressionRatio,
                            noSpeechThreshold: options.noSpeechThreshold,
                            logprobThreshold: options.logprobThreshold,
                            compressionRatioThreshold: options.compressionRatioThreshold,
                            disableNoSpeechSuppression: options.disableNoSpeechSuppression
                        ) {
                            totalDiscardedSegments += 1
                            discardedInWindow = true
                            continue
                        }

                        let segFiltered = seg.tokens.filter { $0 >= 0 && $0 < eot }
                        let filteredRange: Range<Int>?
                        if !segFiltered.isEmpty {
                            let startIdx = windowFilteredTokens.count
                            windowFilteredTokens.append(contentsOf: segFiltered)
                            filteredRange = startIdx ..< windowFilteredTokens.count
                        } else {
                            filteredRange = nil
                        }

                        windowRetainedTokens.append(contentsOf: seg.tokens)
                        if hasParallelLogprobs {
                            windowRetainedLogprobs.append(contentsOf: segLogprobs)
                        }
                        pendingSegments.append(
                            PendingSegment(
                                start: absStart,
                                end: absEnd,
                                text: text,
                                rawTokens: seg.tokens,
                                noSpeechProb: windowNoSpeech,
                                avgLogprob: segAvgLogprob,
                                compressionRatio: segCompressionRatio,
                                temperature: Double(window.temperature),
                                filteredTokenRange: filteredRange,
                                discardedInWindow: false
                            )
                        )
                        onEvent?(.token(text))
                    }
                } else {
                    let text = tokenizer.decode(tokens: window.tokens)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty {
                        let segAvgLogprob = segmentMeanLogprob(
                            tokens: window.tokens,
                            logprobs: window.tokenLogprobs,
                            fallback: window.avgLogprob
                        )
                        let segCompressionRatio = Double(
                            WhisperDecoding.compressionRatio(text: text))
                        if WhisperDecoding.shouldDiscardSegment(
                            noSpeechProb: windowNoSpeech,
                            avgLogprob: segAvgLogprob,
                            compressionRatio: segCompressionRatio,
                            noSpeechThreshold: options.noSpeechThreshold,
                            logprobThreshold: options.logprobThreshold,
                            compressionRatioThreshold: options.compressionRatioThreshold,
                            disableNoSpeechSuppression: options.disableNoSpeechSuppression
                        ) {
                            totalDiscardedSegments += 1
                            discardedInWindow = true
                        } else {
                            let segFiltered = window.tokens.filter { $0 >= 0 && $0 < eot }
                            let filteredRange: Range<Int>?
                            if !segFiltered.isEmpty {
                                windowFilteredTokens.append(contentsOf: segFiltered)
                                filteredRange = 0 ..< windowFilteredTokens.count
                            } else {
                                filteredRange = nil
                            }
                            windowRetainedTokens.append(contentsOf: window.tokens)
                            if hasParallelLogprobs {
                                windowRetainedLogprobs.append(contentsOf: window.tokenLogprobs)
                            }
                            pendingSegments.append(
                                PendingSegment(
                                    start: 0,
                                    end: durationSeconds,
                                    text: text,
                                    rawTokens: window.tokens,
                                    noSpeechProb: windowNoSpeech,
                                    avgLogprob: segAvgLogprob,
                                    compressionRatio: segCompressionRatio,
                                    temperature: Double(window.temperature),
                                    filteredTokenRange: filteredRange,
                                    discardedInWindow: false
                                )
                            )
                            onEvent?(.token(text))
                        }
                    }
                }

                if !windowRetainedTokens.isEmpty {
                    allTokens.append(contentsOf: windowRetainedTokens)
                    windowMetrics.append(
                        WhisperDecoding.WindowMetrics(
                            noSpeechProb: window.noSpeechProb,
                            avgLogprob: window.avgLogprob,
                            compressionRatio: window.compressionRatio,
                            tokenCount: window.tokens.count
                        )
                    )
                }

                var alignedWords: [WhisperAlignment.AlignedWord]? = nil
                if canComputeAlignment,
                    !windowRetainedTokens.isEmpty,
                    let encoderHidden = window.encoderHidden
                {
                    let alignment = computeWindowAlignment(
                        generated: windowRetainedTokens,
                        generatedLogprobs: windowRetainedLogprobs,
                        resolvedLanguageId: resolvedLangId,
                        task: options.task,
                        encoderHidden: encoderHidden,
                        sampleCount: totalSamples
                    )
                    capturedSingleWindowAlignment = alignment
                    if let alignment {
                        alignedWords = WhisperAlignment.alignWordsWithTokenSpans(
                            alignment: alignment,
                            tokenizer: tokenizer,
                            windowOffsetSeconds: 0.0,
                            windowDurationSeconds: durationSeconds
                        )
                    }
                }

                for pending in pendingSegments {
                    let finalized = finalizeSegment(
                        pending: pending,
                        alignWordsRequested: options.alignWords,
                        windowAlignedWords: alignedWords,
                        discardedInWindow: discardedInWindow
                    )
                    segments.append(finalized)
                    onEvent?(.segment(finalized))
                }
            }
        } else {
            let contentFrames = max(1, (totalSamples + hop - 1) / hop)
            let eot = tokenizer.endOfTextId
            let timestampBegin = tokenizer.timestampBeginId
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
                        format: "[MLXWhisper] window %.2fs..%.2fs\n", offset, offset + windowSeconds
                    )
                    FileHandle.standardError.write(Data(msg.utf8))
                }

                let windowPromptTokens = (seek == 0) ? initialPromptTokens : []

                let window = transcribeChunk(
                    audio: audio[startSample ..< endSample],
                    windowSeconds: windowSeconds,
                    resolvedLanguageId: &resolvedLangId,
                    options: options,
                    withTimestamps: true,
                    initialPromptTokens: windowPromptTokens,
                    hotwordProcessor: hotwordProcessor,
                    retainEncoderHidden: canComputeAlignment
                )
                totalPromptTokens += window.promptTokens
                totalGenerationTokens += window.tokens.count
                totalDiscardedSegments += window.discardedCount
                if detectedLanguage == nil { detectedLanguage = window.language }

                if !window.tokens.isEmpty {
                    let isFinalWindow =
                        (seek + segmentFrames >= contentFrames) && window.finishedWithEot
                    let split = WhisperDecoding.splitWindow(
                        tokens: window.tokens,
                        timestampBegin: timestampBegin,
                        segmentFrames: segmentFrames,
                        includeUnfinishedTrailing: isFinalWindow
                    )
                    let hasParallelLogprobs = window.tokenLogprobs.count == window.tokens.count
                    let windowNoSpeech = window.noSpeechProb.map(Double.init)
                    var windowRetainedTokens: [Int] = []
                    var windowRetainedLogprobs: [Float] = []
                    var windowFilteredTokens: [Int] = []
                    var pendingSegments: [PendingSegment] = []
                    var discardedInWindow = window.discardedCount > 0

                    for seg in split.segments {
                        let text = tokenizer.decode(tokens: seg.tokens)
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !text.isEmpty else { continue }
                        let absStart = min(durationSeconds, max(0.0, offset + seg.start))
                        let absEnd = min(durationSeconds, max(absStart, offset + seg.end))
                        let segLogprobs =
                            hasParallelLogprobs ? Array(window.tokenLogprobs[seg.tokenRange]) : []
                        let segAvgLogprob = segmentMeanLogprob(
                            tokens: seg.tokens,
                            logprobs: segLogprobs,
                            fallback: window.avgLogprob
                        )
                        let segCompressionRatio = Double(
                            WhisperDecoding.compressionRatio(text: text))
                        if WhisperDecoding.shouldDiscardSegment(
                            noSpeechProb: windowNoSpeech,
                            avgLogprob: segAvgLogprob,
                            compressionRatio: segCompressionRatio,
                            noSpeechThreshold: options.noSpeechThreshold,
                            logprobThreshold: options.logprobThreshold,
                            compressionRatioThreshold: options.compressionRatioThreshold,
                            disableNoSpeechSuppression: options.disableNoSpeechSuppression
                        ) {
                            totalDiscardedSegments += 1
                            discardedInWindow = true
                            continue
                        }

                        let segFiltered = seg.tokens.filter { $0 >= 0 && $0 < eot }
                        let filteredRange: Range<Int>?
                        if !segFiltered.isEmpty {
                            let startIdx = windowFilteredTokens.count
                            windowFilteredTokens.append(contentsOf: segFiltered)
                            filteredRange = startIdx ..< windowFilteredTokens.count
                        } else {
                            filteredRange = nil
                        }

                        windowRetainedTokens.append(contentsOf: seg.tokens)
                        if hasParallelLogprobs {
                            windowRetainedLogprobs.append(contentsOf: segLogprobs)
                        }
                        pendingSegments.append(
                            PendingSegment(
                                start: absStart,
                                end: absEnd,
                                text: text,
                                rawTokens: seg.tokens,
                                noSpeechProb: windowNoSpeech,
                                avgLogprob: segAvgLogprob,
                                compressionRatio: segCompressionRatio,
                                temperature: Double(window.temperature),
                                filteredTokenRange: filteredRange,
                                discardedInWindow: false
                            )
                        )
                        onEvent?(.token(text))
                    }

                    if !windowRetainedTokens.isEmpty {
                        allTokens.append(contentsOf: windowRetainedTokens)
                        windowMetrics.append(
                            WhisperDecoding.WindowMetrics(
                                noSpeechProb: window.noSpeechProb,
                                avgLogprob: window.avgLogprob,
                                compressionRatio: window.compressionRatio,
                                tokenCount: window.tokens.count
                            )
                        )
                    }

                    var alignedWords: [WhisperAlignment.AlignedWord]? = nil
                    if canComputeAlignment,
                        !windowRetainedTokens.isEmpty,
                        let encoderHidden = window.encoderHidden
                    {
                        if let alignment = computeWindowAlignment(
                            generated: windowRetainedTokens,
                            generatedLogprobs: windowRetainedLogprobs,
                            resolvedLanguageId: resolvedLangId,
                            task: options.task,
                            encoderHidden: encoderHidden,
                            sampleCount: endSample - startSample
                        ) {
                            alignedWords = WhisperAlignment.alignWordsWithTokenSpans(
                                alignment: alignment,
                                tokenizer: tokenizer,
                                windowOffsetSeconds: offset,
                                windowDurationSeconds: windowSeconds
                            )
                        }
                    }

                    for pending in pendingSegments {
                        let finalized = finalizeSegment(
                            pending: pending,
                            alignWordsRequested: options.alignWords,
                            windowAlignedWords: alignedWords,
                            discardedInWindow: discardedInWindow
                        )
                        segments.append(finalized)
                        onEvent?(.segment(finalized))
                    }

                    seek += max(1, split.seekFrames)
                } else {
                    seek += segmentFrames
                }
            }
        }

        let fullText = tokenizer.decode(tokens: allTokens)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if fullText.isEmpty {
            capturedSingleWindowAlignment = nil
        }
        let metrics = WhisperDecoding.aggregateDecodeMetrics(
            windows: windowMetrics,
            fullText: fullText
        )
        let result = WhisperTranscriptionResult(
            text: fullText,
            segments: segments,
            detectedLanguage: detectedLanguage,
            durationSeconds: durationSeconds,
            promptTokens: totalPromptTokens,
            generationTokens: totalGenerationTokens,
            elapsedSeconds: Date().timeIntervalSince(startTime),
            peakMemoryBytes: Memory.peakMemory,
            alignment: capturedSingleWindowAlignment,
            noSpeechProb: metrics.noSpeechProb.map(Double.init),
            avgLogprob: metrics.avgLogprob.map(Double.init),
            compressionRatio: metrics.compressionRatio.map(Double.init),
            discardedHallucinationSegments: totalDiscardedSegments,
            speechGroups: segments.isEmpty ? 0 : 1
        )
        onEvent?(.completed(result))
        return result
    }

    private func segmentMeanLogprob(
        tokens: [Int],
        logprobs: [Float],
        fallback: Float
    ) -> Double {
        guard tokens.count == logprobs.count, !tokens.isEmpty else {
            return Double(fallback)
        }
        let timestampBegin = tokenizer.timestampBeginId
        var sum = 0.0
        var count = 0
        for (tok, lp) in zip(tokens, logprobs) {
            if tok < timestampBegin && !tokenizer.specialTokenIds.contains(tok) && lp.isFinite {
                sum += Double(lp)
                count += 1
            }
        }
        if count > 0 {
            return sum / Double(count)
        }
        return Double(fallback)
    }

    private func finalizeSegment(
        pending: PendingSegment,
        alignWordsRequested: Bool,
        windowAlignedWords: [WhisperAlignment.AlignedWord]?,
        discardedInWindow: Bool
    ) -> WhisperSegment {
        var words: [WhisperWord]? = nil
        var unalignedPhraseGrain = false
        if alignWordsRequested {
            if let windowAlignedWords, let range = pending.filteredTokenRange {
                let matched = windowAlignedWords.compactMap { entry -> WhisperWord? in
                    let idx = entry.tokenRange.lowerBound
                    return range.contains(idx) ? entry.word : nil
                }
                if !matched.isEmpty {
                    words = matched
                }
            }
            if words == nil {
                let fallback = WhisperAlignment.proportionalWords(
                    text: pending.text,
                    start: pending.start,
                    end: pending.end
                )
                if !fallback.isEmpty {
                    words = fallback
                    unalignedPhraseGrain = true
                }
            }
        }

        let segStart: Double
        let segEnd: Double
        if !unalignedPhraseGrain, let firstWord = words?.first, let lastWord = words?.last {
            segStart = firstWord.start
            segEnd = max(firstWord.start, lastWord.end)
        } else {
            segStart = pending.start
            segEnd = pending.end
        }

        let flags = WhisperDecoding.qualityFlags(
            noSpeechProb: pending.noSpeechProb,
            avgLogprob: pending.avgLogprob,
            compressionRatio: pending.compressionRatio,
            discardedInWindow: discardedInWindow || pending.discardedInWindow,
            unalignedPhraseGrain: unalignedPhraseGrain
        )
        return WhisperSegment(
            start: segStart,
            end: segEnd,
            text: pending.text,
            vadGroupId: 0,
            noSpeechProb: pending.noSpeechProb,
            avgLogprob: pending.avgLogprob,
            compressionRatio: pending.compressionRatio,
            temperature: pending.temperature,
            qualityFlags: flags,
            words: words
        )
    }

    // MARK: - Single 30s Window Transcription

    private struct WindowDecodeAttempt {
        let tokens: [Int]
        let tokenLogprobs: [Float]
        let temperature: Float
        let avgLogprob: Float
        let compressionRatio: Float
        let hasTextTokens: Bool
        let hitRepetitionLoop: Bool
        let highCompression: Bool
        let lowLogprob: Bool
        let finishedWithEot: Bool

        var needsRetry: Bool {
            hitRepetitionLoop || highCompression || lowLogprob
        }

        func isBetter(than other: WindowDecodeAttempt) -> Bool {
            if hitRepetitionLoop != other.hitRepetitionLoop {
                return !hitRepetitionLoop
            }
            if highCompression != other.highCompression {
                return !highCompression
            }
            if hasTextTokens != other.hasTextTokens {
                return hasTextTokens
            }
            return avgLogprob > other.avgLogprob
        }
    }

    private func transcribeChunk(
        audio: MLXArray,
        windowSeconds: Double,
        resolvedLanguageId: inout Int?,
        options: WhisperTranscriptionOptions,
        withTimestamps: Bool,
        initialPromptTokens: [Int],
        hotwordProcessor: WhisperHotwordLogitProcessor?,
        retainEncoderHidden: Bool
    ) -> (
        tokens: [Int],
        tokenLogprobs: [Float],
        promptTokens: Int,
        language: String?,
        encoderHidden: MLXArray?,
        finishedWithEot: Bool,
        noSpeechProb: Float?,
        avgLogprob: Float,
        compressionRatio: Float,
        temperature: Float,
        discardedCount: Int
    ) {
        let features = WhisperAudio.encoderFeatures(audio: audio, melFilters: melFilters)
        let encoderHidden = model.encoder(features)
        eval(encoderHidden)

        if resolvedLanguageId == nil && tokenizer.isMultilingual && !tokenizer.languageToId.isEmpty
        {
            resolvedLanguageId = detectLanguage(encoderHidden: encoderHidden)
        }

        let promptIds = tokenizer.buildPromptTokens(
            resolvedLanguageId: resolvedLanguageId,
            task: options.task,
            withTimestamps: withTimestamps,
            initialPromptTokens: initialPromptTokens,
            maxPromptPrefix: config.maxTargetPositions / 2 - 1
        )

        let suppressIds = generationConfig?.suppressTokens ?? tokenizer.defaultSuppressTokens
        let beginSuppressIds =
            generationConfig?.beginSuppressTokens ?? tokenizer.defaultBeginSuppressTokens
        let maxWindowTimestampIndex = min(
            1500,
            Int(ceil(windowSeconds / WhisperAudioConfig.timePrecision))
        )
        let runawayCap = WhisperDecoding.runawayTokenBudget(windowSeconds: windowSeconds)
        let maxTokens = max(
            1,
            min(
                min(
                    withTimestamps
                        ? min(options.maxTokensPerWindow, config.maxTargetPositions / 2)
                        : options.maxTokensPerWindow,
                    runawayCap
                ),
                config.maxTargetPositions - promptIds.count - 1
            )
        )

        let temperatures: [Float]
        if options.temperature > 0 {
            temperatures = [options.temperature]
        } else if !options.temperatureSchedule.isEmpty {
            temperatures = options.temperatureSchedule
        } else {
            temperatures = [0.0]
        }

        let promptArray = MLXArray(promptIds.map(Int32.init)).expandedDimensions(axis: 0)
        let detected = resolvedLanguageId.flatMap { tokenizer.idToLanguage[$0] }
        var measuredNoSpeechProb: Float? = nil
        var bestAttempt: WindowDecodeAttempt? = nil
        var settledAttempt: WindowDecodeAttempt? = nil

        for (attemptIndex, temperature) in temperatures.enumerated() {
            if Task.isCancelled { break }
            let attempt = decodeWindowAttempt(
                promptIds: promptIds,
                promptArray: promptArray,
                encoderHidden: encoderHidden,
                temperature: temperature,
                maxTokens: maxTokens,
                withTimestamps: withTimestamps,
                suppressIds: suppressIds,
                beginSuppressIds: beginSuppressIds,
                maxInitialTimestampIndex: options.maxInitialTimestampIndex,
                maxWindowTimestampIndex: maxWindowTimestampIndex,
                hotwordProcessor: hotwordProcessor,
                logprobThreshold: options.logprobThreshold,
                compressionRatioThreshold: options.compressionRatioThreshold,
                captureNoSpeechProb: attemptIndex == 0 && !options.disableNoSpeechSuppression
                    && options.noSpeechThreshold != nil,
                noSpeechProbOut: &measuredNoSpeechProb
            )

            if !attempt.hitRepetitionLoop,
                !attempt.highCompression,
                WhisperDecoding.shouldSuppressSilentWindow(
                    noSpeechProb: measuredNoSpeechProb,
                    noSpeechThreshold: options.noSpeechThreshold,
                    avgLogprob: attempt.avgLogprob,
                    logprobThreshold: options.logprobThreshold,
                    hasTextTokens: attempt.hasTextTokens,
                    degraded: false,
                    disableNoSpeechSuppression: options.disableNoSpeechSuppression
                )
            {
                return (
                    [], [], promptIds.count, detected, nil, true,
                    measuredNoSpeechProb, 0.0, 1.0, attempt.temperature, 0
                )
            }

            if !attempt.needsRetry {
                settledAttempt = attempt
                break
            }

            if let currentBest = bestAttempt {
                if attempt.isBetter(than: currentBest) {
                    bestAttempt = attempt
                }
            } else {
                bestAttempt = attempt
            }
        }

        guard let chosen = settledAttempt ?? bestAttempt else {
            return (
                [], [], promptIds.count, detected, nil, true,
                measuredNoSpeechProb, 0.0, 1.0, temperatures[0], 0
            )
        }

        if WhisperDecoding.shouldSuppressSilentWindow(
            noSpeechProb: measuredNoSpeechProb,
            noSpeechThreshold: options.noSpeechThreshold,
            avgLogprob: chosen.avgLogprob,
            logprobThreshold: options.logprobThreshold,
            hasTextTokens: chosen.hasTextTokens,
            degraded: chosen.needsRetry,
            disableNoSpeechSuppression: options.disableNoSpeechSuppression
        ) {
            return (
                [], [], promptIds.count, detected, nil, true,
                measuredNoSpeechProb, 0.0, 1.0, chosen.temperature, chosen.hasTextTokens ? 1 : 0
            )
        }

        if chosen.highCompression {
            return (
                [], [], promptIds.count, detected, nil, true,
                measuredNoSpeechProb, chosen.avgLogprob, chosen.compressionRatio,
                chosen.temperature, chosen.hasTextTokens ? 1 : 0
            )
        }

        let retainedEncoderHidden: MLXArray? =
            (retainEncoderHidden && !alignmentHeads.isEmpty && !chosen.tokens.isEmpty)
            ? encoderHidden
            : nil
        return (
            chosen.tokens,
            chosen.tokenLogprobs,
            promptIds.count,
            detected,
            retainedEncoderHidden,
            chosen.finishedWithEot,
            measuredNoSpeechProb,
            chosen.avgLogprob,
            chosen.compressionRatio,
            chosen.temperature,
            0
        )
    }

    private func decodeWindowAttempt(
        promptIds: [Int],
        promptArray: MLXArray,
        encoderHidden: MLXArray,
        temperature: Float,
        maxTokens: Int,
        withTimestamps: Bool,
        suppressIds: [Int],
        beginSuppressIds: [Int],
        maxInitialTimestampIndex: Int?,
        maxWindowTimestampIndex: Int,
        hotwordProcessor: WhisperHotwordLogitProcessor?,
        logprobThreshold: Float?,
        compressionRatioThreshold: Float?,
        captureNoSpeechProb: Bool,
        noSpeechProbOut: inout Float?
    ) -> WindowDecodeAttempt {
        var caches = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
        var hidden = model.decoder(
            tokens: promptArray,
            startPosition: 0,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        var logitsArray = model.decoder.projectToVocab(hidden[0, -1]).asType(.float32)

        if captureNoSpeechProb,
            let noSpeechId = tokenizer.noSpeechId,
            let sotIndex = promptIds.lastIndex(of: tokenizer.startOfTranscriptId)
        {
            let sotLogitsArray =
                sotIndex == promptIds.count - 1
                ? logitsArray
                : model.decoder.projectToVocab(hidden[0, sotIndex]).asType(.float32)
            if sotIndex != promptIds.count - 1 {
                eval(sotLogitsArray, logitsArray)
            }
            let sotLogits = sotLogitsArray.asArray(Float.self)
            noSpeechProbOut = WhisperDecoding.tokenProbability(
                logits: sotLogits, tokenId: noSpeechId)
        }

        let timestampBegin = tokenizer.timestampBeginId
        var generated: [Int] = []
        var generatedLogprobs: [Float] = []
        var segmentTextTokens: [Int] = []
        var windowTextTokens: [Int] = []
        var hitRepetitionLoop = false
        var finishedWithEot = false

        for step in 0 ..< maxTokens {
            if Task.isCancelled { break }

            var stepLogits = logitsArray.asArray(Float.self)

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
                    maxInitialTimestampIndex: maxInitialTimestampIndex,
                    maxWindowTimestampIndex: maxWindowTimestampIndex
                )
            } else {
                WhisperDecoding.suppress(&stepLogits, range: timestampBegin ..< stepLogits.count)
            }

            let unbiasedLogits: [Float]? = (hotwordProcessor != nil) ? stepLogits : nil
            if let hotwordProcessor {
                hotwordProcessor.apply(generated: generated, logits: &stepLogits)
            }

            let nextToken = WhisperDecoding.sampleToken(
                logits: stepLogits, temperature: temperature)
            if nextToken == tokenizer.endOfTextId {
                finishedWithEot = true
                break
            }

            let logprob = WhisperDecoding.tokenLogProbability(
                logits: unbiasedLogits ?? stepLogits,
                tokenId: nextToken
            )
            generatedLogprobs.append(logprob)
            generated.append(nextToken)

            if nextToken < timestampBegin && !tokenizer.specialTokenIds.contains(nextToken) {
                segmentTextTokens.append(nextToken)
                windowTextTokens.append(nextToken)
                let trimCount =
                    WhisperDecoding.detectRepetitionLoop(textTokens: segmentTextTokens)
                    ?? WhisperDecoding.detectCrossSegmentRepetition(textTokens: windowTextTokens)
                if let trimCount {
                    WhisperDecoding.trimTrailingTextTokens(
                        generated: &generated,
                        logprobs: &generatedLogprobs,
                        textTokenCount: trimCount,
                        timestampBegin: timestampBegin,
                        specialTokenIds: tokenizer.specialTokenIds
                    )
                    hitRepetitionLoop = true
                    break
                }
            } else {
                segmentTextTokens.removeAll(keepingCapacity: true)
            }

            let position = promptIds.count + step
            let tokenArray = MLXArray([Int32(nextToken)]).expandedDimensions(axis: 0)
            hidden = model.decoder(
                tokens: tokenArray,
                startPosition: position,
                encoderHidden: encoderHidden,
                caches: &caches
            )
            logitsArray = model.decoder.projectToVocab(hidden[0, -1]).asType(.float32)
        }

        var retainedSumLogprob: Double = 0
        var retainedLogprobCount = 0
        for (tok, lp) in zip(generated, generatedLogprobs)
        where tok < timestampBegin && !tokenizer.specialTokenIds.contains(tok) && lp.isFinite {
            retainedSumLogprob += Double(lp)
            retainedLogprobCount += 1
        }
        let avgLogprob: Float =
            retainedLogprobCount > 0
            ? Float(retainedSumLogprob / Double(retainedLogprobCount))
            : 0.0
        let hasRawTextTokens = generated.contains {
            $0 < timestampBegin && !tokenizer.specialTokenIds.contains($0)
        }
        let decodedText =
            hasRawTextTokens
            ? tokenizer.decode(tokens: generated).trimmingCharacters(in: .whitespacesAndNewlines)
            : ""
        let hasLexicalText = decodedText.unicodeScalars.contains {
            CharacterSet.alphanumerics.contains($0)
        }
        let hasTextTokens = hasRawTextTokens && hasLexicalText
        let compressionRatio = WhisperDecoding.compressionRatio(text: decodedText)
        let highCompression = compressionRatioThreshold.map { compressionRatio > $0 } ?? false
        let lowLogprob = logprobThreshold.map { avgLogprob < $0 } ?? false

        return WindowDecodeAttempt(
            tokens: generated,
            tokenLogprobs: generatedLogprobs,
            temperature: temperature,
            avgLogprob: avgLogprob,
            compressionRatio: compressionRatio,
            hasTextTokens: hasTextTokens,
            hitRepetitionLoop: hitRepetitionLoop,
            highCompression: highCompression,
            lowLogprob: lowLogprob,
            finishedWithEot: finishedWithEot
        )
    }

    /// Compute pre-softmax cross-attention QK matrices on `alignmentHeads` for the
    /// forced sequence (`<|startoftranscript|>`, language, task, `<|notimestamps|>`,
    /// text tokens, `<|endoftext|>`), reusing `encoderHidden` already on GPU.
    private func computeWindowAlignment(
        generated: [Int],
        generatedLogprobs: [Float],
        resolvedLanguageId: Int?,
        task: WhisperTask,
        encoderHidden: MLXArray,
        sampleCount: Int
    ) -> WhisperAlignmentData? {
        let eot = tokenizer.endOfTextId
        let encoderContentFrames =
            (sampleCount / WhisperAudioConfig.hopLength) / WhisperAudioConfig.inputStride
        guard encoderContentFrames > 0 else { return nil }

        let hasParallelLogprobs = generatedLogprobs.count == generated.count
        var filteredTokens: [Int] = []
        var filteredLogprobs: [Float] = []
        filteredTokens.reserveCapacity(generated.count)
        if hasParallelLogprobs {
            filteredLogprobs.reserveCapacity(generated.count)
        }
        var allLogprobsFinite = hasParallelLogprobs
        for (idx, tok) in generated.enumerated() where tok >= 0 && tok < eot {
            filteredTokens.append(tok)
            if allLogprobsFinite {
                let lp = generatedLogprobs[idx]
                if lp.isFinite {
                    filteredLogprobs.append(lp)
                } else {
                    allLogprobsFinite = false
                    filteredLogprobs.removeAll(keepingCapacity: false)
                }
            }
        }
        guard !filteredTokens.isEmpty else { return nil }

        var prefix: [Int] = [tokenizer.startOfTranscriptId]
        if tokenizer.isMultilingual {
            if let langId = resolvedLanguageId, langId >= 0, langId < config.vocabSize {
                prefix.append(langId)
            }
            let taskId = (task == .translate) ? tokenizer.translateId : tokenizer.transcribeId
            if let taskId, taskId >= 0, taskId < config.vocabSize {
                prefix.append(taskId)
            }
        }
        let sotPrefixLen = prefix.count
        prefix.append(tokenizer.noTimestampsId)
        prefix.append(contentsOf: filteredTokens)
        prefix.append(eot)
        guard prefix.count <= config.maxTargetPositions else { return nil }

        let tokenArray = MLXArray(prefix.map(Int32.init)).expandedDimensions(axis: 0)
        guard
            let qkArray = model.decoder.alignmentQK(
                tokens: tokenArray,
                encoderHidden: encoderHidden,
                alignmentHeads: alignmentHeads,
                contentFrames: encoderContentFrames
            )
        else {
            return nil
        }
        eval(qkArray)

        let headCount = qkArray.shape[0]
        let rowCount = qkArray.shape[1]
        let frameCount = qkArray.shape[2]
        let flat = qkArray.asArray(Float.self)
        guard flat.count == headCount * rowCount * frameCount,
            flat.allSatisfy(\.isFinite)
        else {
            return nil
        }

        return WhisperAlignmentData(
            headCount: headCount,
            rowCount: rowCount,
            frameCount: frameCount,
            sotPrefixLen: sotPrefixLen,
            contentFrames: encoderContentFrames,
            textTokens: filteredTokens,
            tokenLogprobs: allLogprobsFinite ? filteredLogprobs : [],
            qkValues: flat
        )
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
/// Call `releaseMetalCache()` or `unload()` to reclaim GPU memory cleanly.
public actor WhisperEngine {
    public nonisolated let weightsDirectory: URL
    public nonisolated let weightsFile: String?
    public nonisolated let config: WhisperConfig
    public nonisolated let modelMetadata: WhisperModelMetadata
    private var loadedModel: WhisperModel?

    public init(weightsDirectory: URL, weightsFile: String? = nil) throws {
        self.weightsDirectory = weightsDirectory
        self.weightsFile = weightsFile
        let model = try WhisperModel.load(from: weightsDirectory, weightsFile: weightsFile)
        self.config = model.config
        self.modelMetadata = model.modelMetadata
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
        if options.useDedicatedGPUStream {
            return MLX.Stream.withNewDefaultStream(device: .gpu) {
                let result = model.transcribe(pcm16kMono: samples, options: options)
                Stream.defaultStream.synchronize()
                return result
            }
        }
        return model.transcribe(pcm16kMono: samples, options: options)
    }

    /// Detect language on up to the first 30 s of 16 kHz mono Float32 PCM samples.
    public func detectLanguage(pcm16kMono samples: [Float]) throws -> String {
        try detectLanguageTimed(pcm16kMono: samples, useDedicatedGPUStream: false).language
    }

    /// Detect language and return wall-clock elapsed seconds.
    public func detectLanguageTimed(
        pcm16kMono samples: [Float],
        useDedicatedGPUStream: Bool = false
    ) throws -> (language: String, elapsedSeconds: TimeInterval) {
        let model = try ensureLoaded()
        if useDedicatedGPUStream {
            return try MLX.Stream.withNewDefaultStream(device: .gpu) {
                let detected = try model.detectLanguage(pcm16kMono: samples)
                Stream.defaultStream.synchronize()
                return detected
            }
        }
        return try model.detectLanguage(pcm16kMono: samples)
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
        let reloaded = try WhisperModel.load(from: weightsDirectory, weightsFile: weightsFile)
        loadedModel = reloaded
        return reloaded
    }
}
