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
    private let hannWindowBox: NonParameterMLXArray

    var melFilters: MLXArray { melFiltersBox.value }
    var hannWindow: MLXArray { hannWindowBox.value }

    @ModuleInfo(key: "model") var model: WhisperSubmodels

    init(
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
        self.hannWindowBox = NonParameterMLXArray(value: WhisperAudio.makeHannWindow())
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
                retainEncoderHidden: canComputeAlignment,
                onTokenDelta: { delta in onEvent?(.token(delta)) }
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
                            compressionRatioThreshold: options.compressionRatioThreshold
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
                            compressionRatioThreshold: options.compressionRatioThreshold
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
                    retainEncoderHidden: canComputeAlignment,
                    onTokenDelta: { delta in onEvent?(.token(delta)) }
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
                            compressionRatioThreshold: options.compressionRatioThreshold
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
        retainEncoderHidden: Bool,
        onTokenDelta: ((String) -> Void)?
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
                captureNoSpeechProb: attemptIndex == 0 && options.noSpeechThreshold != nil,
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
                    degraded: false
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
            degraded: chosen.needsRetry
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

        if let onTokenDelta, !chosen.tokens.isEmpty {
            let decoded = tokenizer.decode(tokens: chosen.tokens)
            if !decoded.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                onTokenDelta(decoded)
            }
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
        var sumLogprob: Double = 0
        var logprobCount = 0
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
            if nextToken < timestampBegin && !tokenizer.specialTokenIds.contains(nextToken),
                logprob.isFinite
            {
                sumLogprob += Double(logprob)
                logprobCount += 1
            }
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

        let avgLogprob: Float = logprobCount > 0 ? Float(sumLogprob / Double(logprobCount)) : 0.0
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
        detectLanguageBatch(encoderHidden: encoderHidden).first ?? nil
    }

    func detectLanguageBatch(encoderHidden: MLXArray) -> [Int?] {
        let batch = encoderHidden.shape[0]
        guard batch > 0 else { return [] }
        var caches = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
        let sot = MLXArray(
            Array(repeating: Int32(tokenizer.startOfTranscriptId), count: batch)
        ).reshaped([batch, 1])
        let hidden = model.decoder(
            tokens: sot,
            startPosition: 0,
            encoderHidden: encoderHidden,
            caches: &caches
        )
        let logitsArray = model.decoder.projectToVocab(hidden[0..., -1, 0...]).asType(.float32)
        eval(logitsArray)
        let vocabSize = logitsArray.shape[1]
        let allLogits = logitsArray.asArray(Float.self)
        let candidateIds = Array(tokenizer.languageToId.values).filter { $0 >= 0 && $0 < vocabSize }

        var results = [Int?](repeating: nil, count: batch)
        for b in 0 ..< batch {
            let base = b * vocabSize
            var bestId: Int? = nil
            var bestScore = -Float.infinity
            for id in candidateIds {
                let score = allLogits[base + id]
                if score > bestScore {
                    bestScore = score
                    bestId = id
                }
            }
            results[b] = bestId
        }
        return results
    }

    // MARK: - Batched Multi-Window Execution

    private struct BatchSlotState {
        let origSlot: Int
        let input: WhisperBatchInput
        let promptIds: [Int]
        let temperatures: [Float]
        let suppressIds: [Int]
        let beginSuppressIds: [Int]
        let maxWindowTimestampIndex: Int
        let maxTokens: Int
        var resolvedLanguageId: Int?
        var measuredNoSpeechProb: Float?
        var bestAttempt: WindowDecodeAttempt?
        var chosenAttempt: WindowDecodeAttempt?
        var suppressedSilent: Bool = false
        var finalized: Bool = false
    }

    private struct ActiveDecodeSlot {
        let origSlot: Int
        let requestId: UUID
        let promptIds: [Int]
        let padLength: Int
        let temperature: Float
        let maxTokens: Int
        let withTimestamps: Bool
        let suppressIds: [Int]
        let beginSuppressIds: [Int]
        let maxInitialTimestampIndex: Int?
        let maxWindowTimestampIndex: Int
        let hotwordProcessor: WhisperHotwordLogitProcessor?
        let logprobThreshold: Float?
        let compressionRatioThreshold: Float?
        let captureNoSpeechProb: Bool
        var generated: [Int] = []
        var generatedLogprobs: [Float] = []
        var segmentTextTokens: [Int] = []
        var windowTextTokens: [Int] = []
        var sumLogprob: Double = 0
        var logprobCount: Int = 0
        var hitRepetitionLoop: Bool = false
        var finishedWithEot: Bool = false
        var nextToken: Int = 0
    }

    /// Transcribe a batch of `<= 30 s` window inputs with per-sample mel floors,
    /// left-padded heterogeneous prompt alignment, active-slot compaction, and
    /// immediate per-slot completion delivery.
    func transcribeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void,
        yieldControl: WhisperBatchYieldControl? = nil
    ) {
        guard !items.isEmpty else { return }

        var finalizedSlots = [Bool](repeating: false, count: items.count)
        func emitOutcome(_ origIdx: Int, _ outcome: WhisperWindowOutcome) {
            guard !finalizedSlots[origIdx] else { return }
            finalizedSlots[origIdx] = true
            onWindowComplete(origIdx, outcome)
        }
        func emitCancelled(_ origIdx: Int) {
            let item = items[origIdx]
            emitOutcome(
                origIdx,
                .cancelled(
                    index: item.windowIndex,
                    startSeconds: item.windowStartSeconds,
                    durationSeconds: item.windowSeconds
                )
            )
        }

        let encoderHidden: MLXArray
        let encRowByOrigSlot: [Int?]
        if let yieldControl {
            let microBatchSize = max(1, min(yieldControl.encoderMicroBatchSize, items.count))
            var encodedParts: [(origSlots: [Int], hidden: MLXArray)] = []
            var cursor = 0
            while cursor < items.count {
                let end = min(items.count, cursor + microBatchSize)
                var chunkIndices: [Int] = []
                chunkIndices.reserveCapacity(end - cursor)
                for origIdx in cursor ..< end {
                    if isCancelled(items[origIdx].requestId) {
                        emitCancelled(origIdx)
                    } else {
                        chunkIndices.append(origIdx)
                    }
                }
                if !chunkIndices.isEmpty {
                    let chunkAudios = chunkIndices.map { MLXArray(items[$0].samples) }
                    let chunkFeatures = WhisperAudio.encoderFeaturesBatch(
                        audios: chunkAudios,
                        melFilters: melFilters,
                        window: hannWindow
                    )
                    let chunkHidden = model.encoder(chunkFeatures)
                    eval(chunkHidden)
                    encodedParts.append((origSlots: chunkIndices, hidden: chunkHidden))
                }
                cursor = end

                if !chunkIndices.isEmpty, yieldControl.shouldYield() {
                    let hasUnfinalized = finalizedSlots.contains(false)
                    if hasUnfinalized {
                        yieldControl.yieldNow()
                        var survivingWork = false
                        for origIdx in items.indices where !finalizedSlots[origIdx] {
                            if isCancelled(items[origIdx].requestId) {
                                emitCancelled(origIdx)
                            } else {
                                survivingWork = true
                            }
                        }
                        if !survivingWork {
                            return
                        }
                    }
                }
            }

            var keptParts: [MLXArray] = []
            var resolvedRows = [Int?](repeating: nil, count: items.count)
            var nextRow = 0
            var didSlicePart = false
            for part in encodedParts {
                let keepLocal = part.origSlots.indices.filter {
                    !finalizedSlots[part.origSlots[$0]]
                }
                guard !keepLocal.isEmpty else { continue }
                let partHidden: MLXArray
                if keepLocal.count == part.origSlots.count {
                    partHidden = part.hidden
                } else {
                    let keepIdx = MLXArray(keepLocal.map(Int32.init))
                    partHidden = part.hidden[keepIdx]
                    didSlicePart = true
                }
                keptParts.append(partHidden)
                for localIdx in keepLocal {
                    resolvedRows[part.origSlots[localIdx]] = nextRow
                    nextRow += 1
                }
            }

            guard !keptParts.isEmpty else {
                for origIdx in items.indices where !finalizedSlots[origIdx] {
                    emitCancelled(origIdx)
                }
                return
            }

            if keptParts.count == 1 {
                encoderHidden = keptParts[0]
                if didSlicePart {
                    eval(encoderHidden)
                }
            } else {
                encoderHidden = MLX.concatenated(keptParts, axis: 0)
                eval(encoderHidden)
            }
            encRowByOrigSlot = resolvedRows
        } else {
            let audios = items.map { MLXArray($0.samples) }
            let features = WhisperAudio.encoderFeaturesBatch(
                audios: audios,
                melFilters: melFilters,
                window: hannWindow
            )
            let fullHidden = model.encoder(features)
            eval(fullHidden)
            encoderHidden = fullHidden
            encRowByOrigSlot = (0 ..< items.count).map { Optional($0) }
        }

        var resolvedLangIds = items.map(\.resolvedLanguageId)
        if tokenizer.isMultilingual && !tokenizer.languageToId.isEmpty {
            let needDetect = items.indices.filter {
                !finalizedSlots[$0]
                    && encRowByOrigSlot[$0] != nil
                    && resolvedLangIds[$0] == nil
                    && !isCancelled(items[$0].requestId)
            }
            if !needDetect.isEmpty {
                let detectRows = needDetect.compactMap { encRowByOrigSlot[$0] }
                let detectIdx = MLXArray(detectRows.map(Int32.init))
                let detectedIds = detectLanguageBatch(encoderHidden: encoderHidden[detectIdx])
                var requestLangFromBatch: [UUID: Int] = [:]
                // Prefer window 0 when multiple windows of the same request share a batch.
                for (localIdx, origIdx) in needDetect.enumerated() {
                    guard let langId = detectedIds[localIdx] else { continue }
                    let item = items[origIdx]
                    resolvedLangIds[origIdx] = langId
                    if item.windowIndex == 0 || requestLangFromBatch[item.requestId] == nil {
                        requestLangFromBatch[item.requestId] = langId
                    }
                }
                for origIdx in needDetect {
                    let reqId = items[origIdx].requestId
                    if let shared = requestLangFromBatch[reqId] {
                        resolvedLangIds[origIdx] = shared
                    }
                }
                for (reqId, langId) in requestLangFromBatch {
                    onLanguageDetected(reqId, langId)
                }
            }
        }

        let suppressIds = generationConfig?.suppressTokens ?? tokenizer.defaultSuppressTokens
        let beginSuppressIds =
            generationConfig?.beginSuppressTokens ?? tokenizer.defaultBeginSuppressTokens
        let maxPromptPrefix = config.maxTargetPositions / 2 - 1

        var slotStates: [BatchSlotState] = []
        slotStates.reserveCapacity(items.count)
        for (idx, item) in items.enumerated() {
            let langId = resolvedLangIds[idx]
            let promptIds = tokenizer.buildPromptTokens(
                resolvedLanguageId: langId,
                task: item.options.task,
                withTimestamps: item.withTimestamps,
                initialPromptTokens: item.initialPromptTokens,
                maxPromptPrefix: maxPromptPrefix
            )
            let maxWindowTimestampIndex = min(
                1500,
                Int(ceil(item.windowSeconds / WhisperAudioConfig.timePrecision))
            )
            let runawayCap = WhisperDecoding.runawayTokenBudget(windowSeconds: item.windowSeconds)
            let maxTokens = max(
                1,
                min(
                    min(
                        item.withTimestamps
                            ? min(item.options.maxTokensPerWindow, config.maxTargetPositions / 2)
                            : item.options.maxTokensPerWindow,
                        runawayCap
                    ),
                    config.maxTargetPositions - promptIds.count - 1
                )
            )
            let temperatures: [Float]
            if item.options.temperature > 0 {
                temperatures = [item.options.temperature]
            } else if !item.options.temperatureSchedule.isEmpty {
                temperatures = item.options.temperatureSchedule
            } else {
                temperatures = [0.0]
            }
            var state = BatchSlotState(
                origSlot: idx,
                input: item,
                promptIds: promptIds,
                temperatures: temperatures,
                suppressIds: suppressIds,
                beginSuppressIds: beginSuppressIds,
                maxWindowTimestampIndex: maxWindowTimestampIndex,
                maxTokens: maxTokens,
                resolvedLanguageId: langId
            )
            state.finalized = finalizedSlots[idx]
            slotStates.append(state)
        }

        var pendingRetryIndices = slotStates.indices.filter { idx in
            if slotStates[idx].finalized || encRowByOrigSlot[idx] == nil {
                return false
            }
            if isCancelled(slotStates[idx].input.requestId) {
                emitCancelled(idx)
                slotStates[idx].finalized = true
                return false
            }
            return true
        }

        var attemptRound = 0
        var deferredAlignIndices: [Int] = []
        var yieldedAfterRetries = false

        while !pendingRetryIndices.isEmpty {
            yieldedAfterRetries = false
            let roundIndices = pendingRetryIndices
            pendingRetryIndices = []

            let activeSlots = roundIndices.map { origIdx -> ActiveDecodeSlot in
                let st = slotStates[origIdx]
                let temp = st.temperatures[min(attemptRound, st.temperatures.count - 1)]
                return ActiveDecodeSlot(
                    origSlot: origIdx,
                    requestId: st.input.requestId,
                    promptIds: st.promptIds,
                    padLength: 0,
                    temperature: temp,
                    maxTokens: st.maxTokens,
                    withTimestamps: st.input.withTimestamps,
                    suppressIds: st.suppressIds,
                    beginSuppressIds: st.beginSuppressIds,
                    maxInitialTimestampIndex: st.input.options.maxInitialTimestampIndex,
                    maxWindowTimestampIndex: st.maxWindowTimestampIndex,
                    hotwordProcessor: st.input.hotwordProcessor,
                    logprobThreshold: st.input.options.logprobThreshold,
                    compressionRatioThreshold: st.input.options.compressionRatioThreshold,
                    captureNoSpeechProb: attemptRound == 0
                        && st.input.options.noSpeechThreshold != nil
                )
            }

            let roundRows = roundIndices.compactMap { encRowByOrigSlot[$0] }
            let encSlice: MLXArray
            if roundRows.count == encoderHidden.shape[0]
                && roundRows.enumerated().allSatisfy({ $0 == $1 })
            {
                encSlice = encoderHidden
            } else {
                let idxArr = MLXArray(roundRows.map(Int32.init))
                encSlice = encoderHidden[idxArr]
            }

            let roundResult = decodeBatchAttempt(
                slots: activeSlots,
                encoderHidden: encSlice,
                isCancelled: isCancelled,
                yieldControl: yieldControl
            )

            for origIdx in roundIndices where !slotStates[origIdx].finalized {
                if roundResult.cancelledSlots.contains(origIdx)
                    || isCancelled(slotStates[origIdx].input.requestId)
                {
                    emitCancelled(origIdx)
                    slotStates[origIdx].finalized = true
                    continue
                }
                if let noSpeech = roundResult.noSpeechProbs[origIdx] {
                    slotStates[origIdx].measuredNoSpeechProb = noSpeech
                }
                guard let attempt = roundResult.attempts[origIdx] else { continue }
                let options = slotStates[origIdx].input.options

                if !attempt.hitRepetitionLoop,
                    !attempt.highCompression,
                    WhisperDecoding.shouldSuppressSilentWindow(
                        noSpeechProb: slotStates[origIdx].measuredNoSpeechProb,
                        noSpeechThreshold: options.noSpeechThreshold,
                        avgLogprob: attempt.avgLogprob,
                        logprobThreshold: options.logprobThreshold,
                        hasTextTokens: attempt.hasTextTokens,
                        degraded: false
                    )
                {
                    slotStates[origIdx].suppressedSilent = true
                    slotStates[origIdx].chosenAttempt = attempt
                    let outcome = buildWindowOutcome(
                        state: slotStates[origIdx],
                        encoderHidden: nil
                    )
                    slotStates[origIdx].finalized = true
                    emitOutcome(origIdx, outcome)
                    continue
                }

                if !attempt.needsRetry {
                    slotStates[origIdx].chosenAttempt = attempt
                } else {
                    if let currentBest = slotStates[origIdx].bestAttempt {
                        if attempt.isBetter(than: currentBest) {
                            slotStates[origIdx].bestAttempt = attempt
                        }
                    } else {
                        slotStates[origIdx].bestAttempt = attempt
                    }

                    if attemptRound + 1 < slotStates[origIdx].temperatures.count {
                        pendingRetryIndices.append(origIdx)
                        continue
                    }
                    slotStates[origIdx].chosenAttempt = slotStates[origIdx].bestAttempt
                }

                let needsAlignment =
                    options.alignWords && !alignmentHeads.isEmpty
                    && !(slotStates[origIdx].chosenAttempt?.tokens.isEmpty ?? true)
                if needsAlignment {
                    deferredAlignIndices.append(origIdx)
                } else {
                    let outcome = buildWindowOutcome(
                        state: slotStates[origIdx],
                        encoderHidden: nil
                    )
                    slotStates[origIdx].finalized = true
                    emitOutcome(origIdx, outcome)
                }
            }
            attemptRound += 1

            if !pendingRetryIndices.isEmpty, let yieldControl, yieldControl.shouldYield() {
                eval(encoderHidden)
                yieldControl.yieldNow()
                yieldedAfterRetries = true
                pendingRetryIndices = pendingRetryIndices.filter { origIdx in
                    if isCancelled(slotStates[origIdx].input.requestId) {
                        emitCancelled(origIdx)
                        slotStates[origIdx].finalized = true
                        return false
                    }
                    return true
                }
            }
        }

        if !yieldedAfterRetries,
            !deferredAlignIndices.isEmpty,
            let yieldControl,
            yieldControl.shouldYield()
        {
            eval(encoderHidden)
            yieldControl.yieldNow()
            for idx in deferredAlignIndices where !slotStates[idx].finalized {
                if isCancelled(slotStates[idx].input.requestId) {
                    emitCancelled(idx)
                    slotStates[idx].finalized = true
                }
            }
        }

        var alignIter = 0
        while alignIter < deferredAlignIndices.count {
            let origIdx = deferredAlignIndices[alignIter]
            alignIter += 1
            guard !slotStates[origIdx].finalized else { continue }
            if isCancelled(slotStates[origIdx].input.requestId) {
                emitCancelled(origIdx)
                slotStates[origIdx].finalized = true
                continue
            }
            guard let encRow = encRowByOrigSlot[origIdx] else {
                emitCancelled(origIdx)
                slotStates[origIdx].finalized = true
                continue
            }
            let singleEnc = encoderHidden[encRow ..< (encRow + 1)]
            let outcome = buildWindowOutcome(
                state: slotStates[origIdx],
                encoderHidden: singleEnc
            )
            slotStates[origIdx].finalized = true
            emitOutcome(origIdx, outcome)

            if alignIter < deferredAlignIndices.count, let yieldControl, yieldControl.shouldYield()
            {
                eval(encoderHidden)
                yieldControl.yieldNow()
                for idx in deferredAlignIndices[alignIter...] where !slotStates[idx].finalized {
                    if isCancelled(slotStates[idx].input.requestId) {
                        emitCancelled(idx)
                        slotStates[idx].finalized = true
                    }
                }
            }
        }
    }

    private struct BatchDecodeRoundResult {
        var attempts: [Int: WindowDecodeAttempt] = [:]
        var noSpeechProbs: [Int: Float] = [:]
        var cancelledSlots: Set<Int> = []
    }

    private func decodeBatchAttempt(
        slots rawSlots: [ActiveDecodeSlot],
        encoderHidden: MLXArray,
        isCancelled: (UUID) -> Bool,
        yieldControl: WhisperBatchYieldControl? = nil
    ) -> BatchDecodeRoundResult {
        var result = BatchDecodeRoundResult()
        guard !rawSlots.isEmpty else { return result }

        let maxPromptLen = rawSlots.map { $0.promptIds.count }.max() ?? 1
        var active: [ActiveDecodeSlot] = rawSlots.map { slot in
            ActiveDecodeSlot(
                origSlot: slot.origSlot,
                requestId: slot.requestId,
                promptIds: slot.promptIds,
                padLength: maxPromptLen - slot.promptIds.count,
                temperature: slot.temperature,
                maxTokens: slot.maxTokens,
                withTimestamps: slot.withTimestamps,
                suppressIds: slot.suppressIds,
                beginSuppressIds: slot.beginSuppressIds,
                maxInitialTimestampIndex: slot.maxInitialTimestampIndex,
                maxWindowTimestampIndex: slot.maxWindowTimestampIndex,
                hotwordProcessor: slot.hotwordProcessor,
                logprobThreshold: slot.logprobThreshold,
                compressionRatioThreshold: slot.compressionRatioThreshold,
                captureNoSpeechProb: slot.captureNoSpeechProb
            )
        }
        let maxSteps = active.map(\.maxTokens).max() ?? 1
        let maxCacheLen = max(config.maxTargetPositions, maxPromptLen + maxSteps + 1)
        let batchCount = active.count
        let padToken = Int32(tokenizer.endOfTextId)

        var paddedPromptFlat = [Int32](repeating: padToken, count: batchCount * maxPromptLen)
        var posFlat = [Int32](repeating: 0, count: batchCount * maxPromptLen)
        for b in 0 ..< batchCount {
            let pad = active[b].padLength
            let prompt = active[b].promptIds
            let base = b * maxPromptLen
            for j in 0 ..< prompt.count {
                paddedPromptFlat[base + pad + j] = Int32(prompt[j])
                posFlat[base + pad + j] = Int32(j)
            }
        }
        let promptArray = MLXArray(paddedPromptFlat).reshaped([batchCount, maxPromptLen])
        let posArray = MLXArray(posFlat).reshaped([batchCount, maxPromptLen])

        var hasPadding = active.contains { $0.padLength > 0 }
        let prefillMask: MLXFast.ScaledDotProductAttentionMaskMode
        if hasPadding {
            prefillMask = .array(
                WhisperDecoder.leftPaddedPrefillMask(
                    padLengths: active.map(\.padLength),
                    maxLen: maxPromptLen,
                    dtype: encoderHidden.dtype
                )
            )
        } else if maxPromptLen > 1 {
            prefillMask = .array(
                model.decoder.causalMask(
                    Tnew: maxPromptLen,
                    Ttotal: maxPromptLen,
                    dtype: encoderHidden.dtype
                )
            )
        } else {
            prefillMask = .none
        }

        var caches = (0 ..< config.decoderLayers).map { _ in WhisperLayerCache() }
        var stepEncoderHidden = encoderHidden
        let hidden = model.decoder(
            tokens: promptArray,
            positions: posArray,
            encoderHidden: stepEncoderHidden,
            selfMask: prefillMask,
            maxCacheLength: maxCacheLen,
            caches: &caches
        )
        var logitsArray = model.decoder.projectToVocab(hidden[0..., maxPromptLen - 1, 0...])
            .asType(.float32)

        var sotAtLastSlots: [(localIdx: Int, origSlot: Int)] = []
        if let noSpeechId = tokenizer.noSpeechId {
            var sotNonLast: [(origSlot: Int, row: MLXArray)] = []
            for b in 0 ..< batchCount where active[b].captureNoSpeechProb {
                guard
                    let sotLocal = active[b].promptIds.lastIndex(of: tokenizer.startOfTranscriptId)
                else { continue }
                let sotCol = active[b].padLength + sotLocal
                if sotCol == maxPromptLen - 1 {
                    sotAtLastSlots.append((b, active[b].origSlot))
                } else {
                    sotNonLast.append((active[b].origSlot, hidden[b, sotCol, 0...]))
                }
            }
            if !sotNonLast.isEmpty {
                let sotLogitsBatch = model.decoder.projectToVocab(
                    MLX.stacked(sotNonLast.map(\.row), axis: 0)
                ).asType(.float32)
                eval(sotLogitsBatch, logitsArray)
                let sotVocab = sotLogitsBatch.shape[1]
                let sotFlat = sotLogitsBatch.asArray(Float.self)
                var rowBuf = [Float](repeating: 0, count: sotVocab)
                for (k, entry) in sotNonLast.enumerated() {
                    sotFlat.withUnsafeBufferPointer { src in
                        rowBuf.withUnsafeMutableBufferPointer { dst in
                            dst.baseAddress!.update(
                                from: src.baseAddress!.advanced(by: k * sotVocab),
                                count: sotVocab
                            )
                        }
                    }
                    result.noSpeechProbs[entry.origSlot] = WhisperDecoding.tokenProbability(
                        logits: rowBuf, tokenId: noSpeechId
                    )
                }
            }
        }

        let timestampBegin = tokenizer.timestampBeginId
        let eotId = tokenizer.endOfTextId
        var decodePadMask: MLXArray? = nil
        var stepLogits: [Float] = []

        func compactActiveSlots(keepIndices: [Int]) {
            guard keepIndices.count < active.count else { return }
            let keep = MLXArray(keepIndices.map(Int32.init))
            active = keepIndices.map { active[$0] }
            stepEncoderHidden = stepEncoderHidden[keep]
            for layerIdx in caches.indices {
                if let sk = caches[layerIdx].selfKeys { caches[layerIdx].selfKeys = sk[keep] }
                if let sv = caches[layerIdx].selfValues {
                    caches[layerIdx].selfValues = sv[keep]
                }
                if let ck = caches[layerIdx].crossKeys {
                    caches[layerIdx].crossKeys = ck[keep]
                }
                if let cv = caches[layerIdx].crossValues {
                    caches[layerIdx].crossValues = cv[keep]
                }
            }
            if let mask = decodePadMask {
                decodePadMask = mask[keep]
            }
            hasPadding = active.contains { $0.padLength > 0 }
            if !hasPadding {
                decodePadMask = nil
            }
        }

        for step in 0 ..< maxSteps {
            if active.isEmpty { break }

            let vocabSize = logitsArray.shape[1]
            if stepLogits.count != vocabSize {
                stepLogits = [Float](repeating: 0, count: vocabSize)
            }
            let allLogits = logitsArray.asArray(Float.self)

            if step == 0, let noSpeechId = tokenizer.noSpeechId, !sotAtLastSlots.isEmpty {
                for entry in sotAtLastSlots {
                    let base = entry.localIdx * vocabSize
                    allLogits.withUnsafeBufferPointer { src in
                        stepLogits.withUnsafeMutableBufferPointer { dst in
                            dst.baseAddress!.update(
                                from: src.baseAddress!.advanced(by: base),
                                count: vocabSize
                            )
                        }
                    }
                    result.noSpeechProbs[entry.origSlot] = WhisperDecoding.tokenProbability(
                        logits: stepLogits, tokenId: noSpeechId
                    )
                }
            }

            var keepIndices: [Int] = []
            keepIndices.reserveCapacity(active.count)

            for i in 0 ..< active.count {
                if isCancelled(active[i].requestId) {
                    result.cancelledSlots.insert(active[i].origSlot)
                    continue
                }

                let base = i * vocabSize
                allLogits.withUnsafeBufferPointer { src in
                    stepLogits.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress!.update(
                            from: src.baseAddress!.advanced(by: base),
                            count: vocabSize
                        )
                    }
                }

                if step == 0 && !active[i].beginSuppressIds.isEmpty {
                    WhisperDecoding.suppress(&stepLogits, ids: active[i].beginSuppressIds)
                }
                if !active[i].suppressIds.isEmpty {
                    WhisperDecoding.suppress(&stepLogits, ids: active[i].suppressIds)
                }

                if active[i].withTimestamps {
                    WhisperDecoding.applyTimestampRules(
                        &stepLogits,
                        generated: active[i].generated,
                        timestampBegin: timestampBegin,
                        endOfText: eotId,
                        noTimestamps: tokenizer.noTimestampsId,
                        maxInitialTimestampIndex: active[i].maxInitialTimestampIndex,
                        maxWindowTimestampIndex: active[i].maxWindowTimestampIndex
                    )
                } else {
                    WhisperDecoding.suppress(&stepLogits, range: timestampBegin ..< vocabSize)
                }

                let unbiasedLogits: [Float]? =
                    (active[i].hotwordProcessor != nil) ? stepLogits : nil
                if let hotwordProcessor = active[i].hotwordProcessor {
                    hotwordProcessor.apply(generated: active[i].generated, logits: &stepLogits)
                }

                let nextToken = WhisperDecoding.sampleToken(
                    logits: stepLogits,
                    temperature: active[i].temperature
                )
                if nextToken == eotId {
                    active[i].finishedWithEot = true
                    result.attempts[active[i].origSlot] = buildAttempt(
                        from: active[i],
                        logprobThreshold: active[i].logprobThreshold,
                        compressionRatioThreshold: active[i].compressionRatioThreshold
                    )
                    continue
                }

                let logprob = WhisperDecoding.tokenLogProbability(
                    logits: unbiasedLogits ?? stepLogits,
                    tokenId: nextToken
                )
                if nextToken < timestampBegin && !tokenizer.specialTokenIds.contains(nextToken),
                    logprob.isFinite
                {
                    active[i].sumLogprob += Double(logprob)
                    active[i].logprobCount += 1
                }
                active[i].generatedLogprobs.append(logprob)
                active[i].generated.append(nextToken)

                if nextToken < timestampBegin && !tokenizer.specialTokenIds.contains(nextToken) {
                    active[i].segmentTextTokens.append(nextToken)
                    active[i].windowTextTokens.append(nextToken)
                    let trimCount =
                        WhisperDecoding.detectRepetitionLoop(
                            textTokens: active[i].segmentTextTokens
                        )
                        ?? WhisperDecoding.detectCrossSegmentRepetition(
                            textTokens: active[i].windowTextTokens
                        )
                    if let trimCount {
                        var gen = active[i].generated
                        var lps = active[i].generatedLogprobs
                        WhisperDecoding.trimTrailingTextTokens(
                            generated: &gen,
                            logprobs: &lps,
                            textTokenCount: trimCount,
                            timestampBegin: timestampBegin,
                            specialTokenIds: tokenizer.specialTokenIds
                        )
                        active[i].generated = gen
                        active[i].generatedLogprobs = lps
                        active[i].hitRepetitionLoop = true
                        result.attempts[active[i].origSlot] = buildAttempt(
                            from: active[i],
                            logprobThreshold: active[i].logprobThreshold,
                            compressionRatioThreshold: active[i].compressionRatioThreshold
                        )
                        continue
                    }
                } else {
                    active[i].segmentTextTokens.removeAll(keepingCapacity: true)
                }

                if step + 1 >= active[i].maxTokens {
                    result.attempts[active[i].origSlot] = buildAttempt(
                        from: active[i],
                        logprobThreshold: active[i].logprobThreshold,
                        compressionRatioThreshold: active[i].compressionRatioThreshold
                    )
                    continue
                }

                active[i].nextToken = nextToken
                keepIndices.append(i)
            }

            if keepIndices.isEmpty { break }

            if keepIndices.count < active.count {
                compactActiveSlots(keepIndices: keepIndices)
            }

            if let yieldControl,
                (step + 1) % max(1, yieldControl.yieldStride) == 0,
                yieldControl.shouldYield()
            {
                // Materialize retained tensors so no lazy slice graph stalls the live batch.
                var toEval: [MLXArray] = [stepEncoderHidden]
                if let mask = decodePadMask {
                    toEval.append(mask)
                }
                // Deep decoders recompute cross-KV on resume to shed ~938 MiB while paused.
                let clearCrossKV = config.decoderLayers >= yieldControl.releaseCrossKVMinLayers
                for layerIdx in caches.indices {
                    if let sk = caches[layerIdx].selfKeys {
                        toEval.append(sk)
                    }
                    if let sv = caches[layerIdx].selfValues {
                        toEval.append(sv)
                    }
                    if clearCrossKV {
                        caches[layerIdx].crossKeys = nil
                        caches[layerIdx].crossValues = nil
                    } else {
                        if let ck = caches[layerIdx].crossKeys {
                            toEval.append(ck)
                        }
                        if let cv = caches[layerIdx].crossValues {
                            toEval.append(cv)
                        }
                    }
                }
                eval(toEval)

                yieldControl.yieldNow()

                var postYieldKeep: [Int] = []
                postYieldKeep.reserveCapacity(active.count)
                for i in 0 ..< active.count {
                    if isCancelled(active[i].requestId) {
                        result.cancelledSlots.insert(active[i].origSlot)
                    } else {
                        postYieldKeep.append(i)
                    }
                }
                if postYieldKeep.isEmpty {
                    return result
                }
                if postYieldKeep.count < active.count {
                    compactActiveSlots(keepIndices: postYieldKeep)
                }
            }

            let nextCount = active.count
            let nextTokens = MLXArray(active.map { Int32($0.nextToken) }).reshaped([nextCount, 1])
            let nextPositions = MLXArray(active.map { Int32($0.promptIds.count + step) })
                .reshaped([nextCount, 1])
            let totalLen = maxPromptLen + step + 1
            let stepMask: MLXFast.ScaledDotProductAttentionMaskMode
            if hasPadding {
                if decodePadMask == nil {
                    decodePadMask = WhisperDecoder.leftPaddedDecodeMask(
                        padLengths: active.map(\.padLength),
                        maxTotalLen: maxCacheLen,
                        dtype: stepEncoderHidden.dtype
                    )
                }
                stepMask = .array(decodePadMask![0..., 0..., 0..., 0 ..< totalLen])
            } else {
                stepMask = .none
            }
            let nextHidden = model.decoder(
                tokens: nextTokens,
                positions: nextPositions,
                encoderHidden: stepEncoderHidden,
                selfMask: stepMask,
                maxCacheLength: maxCacheLen,
                caches: &caches
            )
            logitsArray = model.decoder.projectToVocab(nextHidden[0..., -1, 0...])
                .asType(.float32)
        }

        return result
    }

    private func buildAttempt(
        from slot: ActiveDecodeSlot,
        logprobThreshold: Float?,
        compressionRatioThreshold: Float?
    ) -> WindowDecodeAttempt {
        let timestampBegin = tokenizer.timestampBeginId
        let avgLogprob: Float =
            slot.logprobCount > 0 ? Float(slot.sumLogprob / Double(slot.logprobCount)) : 0.0
        let hasRawTextTokens = slot.generated.contains {
            $0 < timestampBegin && !tokenizer.specialTokenIds.contains($0)
        }
        let decodedText =
            hasRawTextTokens
            ? tokenizer.decode(tokens: slot.generated).trimmingCharacters(
                in: .whitespacesAndNewlines)
            : ""
        let hasLexicalText = decodedText.unicodeScalars.contains {
            CharacterSet.alphanumerics.contains($0)
        }
        let hasTextTokens = hasRawTextTokens && hasLexicalText
        let compressionRatio = WhisperDecoding.compressionRatio(text: decodedText)
        let highCompression = compressionRatioThreshold.map { compressionRatio > $0 } ?? false
        let lowLogprob = logprobThreshold.map { avgLogprob < $0 } ?? false

        return WindowDecodeAttempt(
            tokens: slot.generated,
            tokenLogprobs: slot.generatedLogprobs,
            temperature: slot.temperature,
            avgLogprob: avgLogprob,
            compressionRatio: compressionRatio,
            hasTextTokens: hasTextTokens,
            hitRepetitionLoop: slot.hitRepetitionLoop,
            highCompression: highCompression,
            lowLogprob: lowLogprob,
            finishedWithEot: slot.finishedWithEot
        )
    }

    private func buildWindowOutcome(
        state: BatchSlotState,
        encoderHidden: MLXArray?
    ) -> WhisperWindowOutcome {
        let item = state.input
        let options = item.options
        let detected =
            state.resolvedLanguageId.flatMap { tokenizer.idToLanguage[$0] }
            ?? options.language

        if state.suppressedSilent {
            return WhisperWindowOutcome(
                windowIndex: item.windowIndex,
                windowStartSeconds: item.windowStartSeconds,
                windowSeconds: item.windowSeconds,
                retainedTokens: [],
                segments: [],
                promptTokens: state.promptIds.count,
                generationTokens: 0,
                detectedLanguage: detected,
                resolvedLanguageId: state.resolvedLanguageId,
                alignment: nil,
                windowMetrics: nil,
                discardedCount: 0,
                tokenDelta: nil,
                cancelled: false
            )
        }

        guard let chosen = state.chosenAttempt else {
            return WhisperWindowOutcome(
                windowIndex: item.windowIndex,
                windowStartSeconds: item.windowStartSeconds,
                windowSeconds: item.windowSeconds,
                retainedTokens: [],
                segments: [],
                promptTokens: state.promptIds.count,
                generationTokens: 0,
                detectedLanguage: detected,
                resolvedLanguageId: state.resolvedLanguageId,
                alignment: nil,
                windowMetrics: nil,
                discardedCount: 0,
                tokenDelta: nil,
                cancelled: false
            )
        }

        if WhisperDecoding.shouldSuppressSilentWindow(
            noSpeechProb: state.measuredNoSpeechProb,
            noSpeechThreshold: options.noSpeechThreshold,
            avgLogprob: chosen.avgLogprob,
            logprobThreshold: options.logprobThreshold,
            hasTextTokens: chosen.hasTextTokens,
            degraded: chosen.needsRetry
        ) {
            return WhisperWindowOutcome(
                windowIndex: item.windowIndex,
                windowStartSeconds: item.windowStartSeconds,
                windowSeconds: item.windowSeconds,
                retainedTokens: [],
                segments: [],
                promptTokens: state.promptIds.count,
                generationTokens: 0,
                detectedLanguage: detected,
                resolvedLanguageId: state.resolvedLanguageId,
                alignment: nil,
                windowMetrics: nil,
                discardedCount: chosen.hasTextTokens ? 1 : 0,
                tokenDelta: nil,
                cancelled: false
            )
        }

        if chosen.highCompression {
            return WhisperWindowOutcome(
                windowIndex: item.windowIndex,
                windowStartSeconds: item.windowStartSeconds,
                windowSeconds: item.windowSeconds,
                retainedTokens: [],
                segments: [],
                promptTokens: state.promptIds.count,
                generationTokens: 0,
                detectedLanguage: detected,
                resolvedLanguageId: state.resolvedLanguageId,
                alignment: nil,
                windowMetrics: nil,
                discardedCount: chosen.hasTextTokens ? 1 : 0,
                tokenDelta: nil,
                cancelled: false
            )
        }

        let offset = item.windowStartSeconds
        let windowSeconds = item.windowSeconds
        let maxAbsEnd = offset + windowSeconds
        let eot = tokenizer.endOfTextId
        let timestampBegin = tokenizer.timestampBeginId
        let hop = WhisperAudioConfig.hopLength
        let hasParallelLogprobs = chosen.tokenLogprobs.count == chosen.tokens.count
        let windowNoSpeech = state.measuredNoSpeechProb.map(Double.init)

        var discardedCount = 0
        var discardedInWindow = false
        var windowRetainedTokens: [Int] = []
        var windowRetainedLogprobs: [Float] = []
        var windowFilteredTokens: [Int] = []
        var pendingSegments: [PendingSegment] = []

        if !chosen.tokens.isEmpty {
            if item.withTimestamps {
                let segmentFrames = max(1, (item.samples.count + hop - 1) / hop)
                // Contiguous energy-valley windows never overlap, so always retain trailing text.
                let split = WhisperDecoding.splitWindow(
                    tokens: chosen.tokens,
                    timestampBegin: timestampBegin,
                    segmentFrames: segmentFrames,
                    includeUnfinishedTrailing: true
                )
                for seg in split.segments {
                    let text = tokenizer.decode(tokens: seg.tokens)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !text.isEmpty else { continue }
                    let absStart = min(maxAbsEnd, max(offset, offset + seg.start))
                    let absEnd = min(maxAbsEnd, max(absStart, offset + seg.end))
                    let segLogprobs =
                        hasParallelLogprobs ? Array(chosen.tokenLogprobs[seg.tokenRange]) : []
                    let segAvgLogprob = segmentMeanLogprob(
                        tokens: seg.tokens,
                        logprobs: segLogprobs,
                        fallback: chosen.avgLogprob
                    )
                    let segCompressionRatio = Double(WhisperDecoding.compressionRatio(text: text))
                    if WhisperDecoding.shouldDiscardSegment(
                        noSpeechProb: windowNoSpeech,
                        avgLogprob: segAvgLogprob,
                        compressionRatio: segCompressionRatio,
                        noSpeechThreshold: options.noSpeechThreshold,
                        logprobThreshold: options.logprobThreshold,
                        compressionRatioThreshold: options.compressionRatioThreshold
                    ) {
                        discardedCount += 1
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
                            temperature: Double(chosen.temperature),
                            filteredTokenRange: filteredRange,
                            discardedInWindow: false
                        )
                    )
                }
            } else {
                let text = tokenizer.decode(tokens: chosen.tokens)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty {
                    let segAvgLogprob = segmentMeanLogprob(
                        tokens: chosen.tokens,
                        logprobs: chosen.tokenLogprobs,
                        fallback: chosen.avgLogprob
                    )
                    let segCompressionRatio = Double(WhisperDecoding.compressionRatio(text: text))
                    if WhisperDecoding.shouldDiscardSegment(
                        noSpeechProb: windowNoSpeech,
                        avgLogprob: segAvgLogprob,
                        compressionRatio: segCompressionRatio,
                        noSpeechThreshold: options.noSpeechThreshold,
                        logprobThreshold: options.logprobThreshold,
                        compressionRatioThreshold: options.compressionRatioThreshold
                    ) {
                        discardedCount += 1
                        discardedInWindow = true
                    } else {
                        let segFiltered = chosen.tokens.filter { $0 >= 0 && $0 < eot }
                        let filteredRange: Range<Int>?
                        if !segFiltered.isEmpty {
                            windowFilteredTokens.append(contentsOf: segFiltered)
                            filteredRange = 0 ..< windowFilteredTokens.count
                        } else {
                            filteredRange = nil
                        }
                        windowRetainedTokens.append(contentsOf: chosen.tokens)
                        if hasParallelLogprobs {
                            windowRetainedLogprobs.append(contentsOf: chosen.tokenLogprobs)
                        }
                        pendingSegments.append(
                            PendingSegment(
                                start: offset,
                                end: maxAbsEnd,
                                text: text,
                                rawTokens: chosen.tokens,
                                noSpeechProb: windowNoSpeech,
                                avgLogprob: segAvgLogprob,
                                compressionRatio: segCompressionRatio,
                                temperature: Double(chosen.temperature),
                                filteredTokenRange: filteredRange,
                                discardedInWindow: false
                            )
                        )
                    }
                }
            }
        }

        let canComputeAlignment = options.alignWords && !alignmentHeads.isEmpty
        var alignmentData: WhisperAlignmentData? = nil
        var alignedWords: [WhisperAlignment.AlignedWord]? = nil
        if canComputeAlignment, !windowRetainedTokens.isEmpty, let encoderHidden {
            alignmentData = computeWindowAlignment(
                generated: windowRetainedTokens,
                generatedLogprobs: windowRetainedLogprobs,
                resolvedLanguageId: state.resolvedLanguageId,
                task: options.task,
                encoderHidden: encoderHidden,
                sampleCount: item.samples.count
            )
            if let alignmentData {
                alignedWords = WhisperAlignment.alignWordsWithTokenSpans(
                    alignment: alignmentData,
                    tokenizer: tokenizer,
                    windowOffsetSeconds: offset,
                    windowDurationSeconds: windowSeconds
                )
            }
        }

        let finalizedSegments = pendingSegments.map { pending in
            finalizeSegment(
                pending: pending,
                alignWordsRequested: options.alignWords,
                windowAlignedWords: alignedWords,
                discardedInWindow: discardedInWindow
            )
        }
        let metrics: WhisperDecoding.WindowMetrics? =
            windowRetainedTokens.isEmpty
            ? nil
            : WhisperDecoding.WindowMetrics(
                noSpeechProb: state.measuredNoSpeechProb,
                avgLogprob: chosen.avgLogprob,
                compressionRatio: chosen.compressionRatio,
                tokenCount: chosen.tokens.count
            )
        let tokenDelta: String?
        if !chosen.tokens.isEmpty {
            let decoded = tokenizer.decode(tokens: chosen.tokens)
            tokenDelta =
                decoded.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? nil : decoded
        } else {
            tokenDelta = nil
        }

        return WhisperWindowOutcome(
            windowIndex: item.windowIndex,
            windowStartSeconds: offset,
            windowSeconds: windowSeconds,
            retainedTokens: windowRetainedTokens,
            segments: finalizedSegments,
            promptTokens: state.promptIds.count,
            generationTokens: chosen.tokens.count,
            detectedLanguage: detected,
            resolvedLanguageId: state.resolvedLanguageId,
            alignment: item.windowCount == 1 ? alignmentData : nil,
            windowMetrics: metrics,
            discardedCount: discardedCount,
            tokenDelta: tokenDelta,
            cancelled: false
        )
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

// MARK: - Model-Backed Batch Executor

private final class WhisperModelBatchExecutor: WhisperBatchExecuting, @unchecked Sendable {
    let weightsDirectory: URL
    let weightsFile: String?
    let config: WhisperConfig
    let tokenizer: WhisperTokenizer
    let hasAlignmentHeads: Bool
    private var loadedModel: WhisperModel?

    init(weightsDirectory: URL, weightsFile: String?, model: WhisperModel) {
        self.weightsDirectory = weightsDirectory
        self.weightsFile = weightsFile
        self.config = model.config
        self.tokenizer = model.tokenizer
        self.hasAlignmentHeads = !model.alignmentHeads.isEmpty
        self.loadedModel = model
    }

    func executeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void
    ) throws {
        try executeBatch(
            items,
            isCancelled: isCancelled,
            onLanguageDetected: onLanguageDetected,
            onWindowComplete: onWindowComplete,
            yieldControl: nil
        )
    }

    func executeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void,
        yieldControl: WhisperBatchYieldControl?
    ) throws {
        let model = try ensureLoaded()
        model.transcribeBatch(
            items,
            isCancelled: isCancelled,
            onLanguageDetected: onLanguageDetected,
            onWindowComplete: onWindowComplete,
            yieldControl: yieldControl
        )
    }

    func detectLanguage(pcm16kMono samples: [Float]) throws -> String {
        let model = try ensureLoaded()
        return try model.detectLanguage(pcm16kMono: samples).language
    }

    func assembleTokens(_ tokens: [Int]) -> String {
        tokenizer.decode(tokens: tokens)
    }

    func currentPeakMemoryBytes() -> Int {
        Memory.peakMemory
    }

    func currentCacheMemoryBytes() -> Int {
        Memory.cacheMemory
    }

    func releaseMetalCache() {
        Memory.clearCache()
    }

    func unload() {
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

// MARK: - Public Swift 6 Actor Facade

/// Thread-safe, `Sendable` actor owning a loaded MLX Whisper model.
/// Concurrent `transcribe` calls are coalesced and scheduled shortest-job-first
/// on a single serial GPU worker queue.
public actor WhisperEngine {
    public nonisolated let weightsDirectory: URL
    public nonisolated let config: WhisperConfig
    public nonisolated let modelMetadata: WhisperModelMetadata
    private nonisolated let scheduler: WhisperBatchScheduler

    public init(weightsDirectory: URL, weightsFile: String? = nil) throws {
        self.init(
            weightsDirectory: weightsDirectory,
            weightsFile: weightsFile,
            batchConfig: .fromEnvironment(),
            loadedModel: try WhisperModel.load(from: weightsDirectory, weightsFile: weightsFile)
        )
    }

    public init(
        weightsDirectory: URL,
        weightsFile: String? = nil,
        batchConfig: WhisperBatchConfig
    ) throws {
        self.init(
            weightsDirectory: weightsDirectory,
            weightsFile: weightsFile,
            batchConfig: batchConfig,
            loadedModel: try WhisperModel.load(from: weightsDirectory, weightsFile: weightsFile)
        )
    }

    private init(
        weightsDirectory: URL,
        weightsFile: String?,
        batchConfig: WhisperBatchConfig,
        loadedModel model: WhisperModel
    ) {
        self.weightsDirectory = weightsDirectory
        self.config = model.config
        self.modelMetadata = model.modelMetadata
        let executor = WhisperModelBatchExecutor(
            weightsDirectory: weightsDirectory,
            weightsFile: weightsFile,
            model: model
        )
        self.scheduler = WhisperBatchScheduler(executor: executor, config: batchConfig)
    }

    /// Transcribe an audio/video file (WAV, MP3, M4A, MOV, MP4) using `AVAssetReader`.
    public nonisolated func transcribe(
        audioURL: URL,
        options: WhisperTranscriptionOptions = .init()
    ) async throws -> WhisperTranscriptionResult {
        let pcm = try await WhisperAudio.loadPCM16kMono(from: audioURL)
        return try await transcribe(pcm16kMono: pcm, options: options)
    }

    /// Transcribe 16 kHz mono Float32 PCM samples directly (concurrent & batched).
    public nonisolated func transcribe(
        pcm16kMono samples: [Float],
        options: WhisperTranscriptionOptions = .init()
    ) async throws -> WhisperTranscriptionResult {
        try await scheduler.transcribe(pcm16kMono: samples, options: options)
    }

    /// Detect language on up to the first 30 s of 16 kHz mono Float32 PCM samples.
    public nonisolated func detectLanguage(pcm16kMono samples: [Float]) async throws -> String {
        try await scheduler.detectLanguage(pcm16kMono: samples)
    }

    /// Stream segment/token updates and the final `WhisperTranscriptionResult`.
    public nonisolated func transcribeStream(
        pcm16kMono samples: [Float],
        options: WhisperTranscriptionOptions = .init()
    ) -> AsyncThrowingStream<WhisperStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    _ = try await self.scheduler.transcribe(
                        pcm16kMono: samples,
                        options: options,
                        onEvent: { event in
                            continuation.yield(event)
                        }
                    )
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
    public nonisolated func releaseMetalCache() async {
        await scheduler.releaseMetalCache()
    }

    /// Unload model weights and release MLX Metal buffer cache.
    public nonisolated func unload() async {
        await scheduler.unload()
    }
}
