import Foundation

// MARK: - Public Result & Option Contracts

public enum WhisperTask: String, Sendable, Codable, Equatable {
    case transcribe
    case translate
}

public struct WhisperWord: Sendable, Codable, Equatable {
    public let word: String
    public let start: Double
    public let end: Double
    public let probability: Double?
    public let timingSource: String

    private enum CodingKeys: String, CodingKey {
        case word
        case start
        case end
        case probability
        case timingSource = "timing_source"
    }

    public init(
        word: String,
        start: Double,
        end: Double,
        probability: Double? = nil,
        timingSource: String
    ) {
        self.word = word
        self.start = start.isFinite ? max(0, start) : 0
        self.end = end.isFinite ? max(self.start, end) : self.start
        self.probability = probability.flatMap { $0.isFinite ? $0 : nil }
        self.timingSource = timingSource
    }
}

public struct WhisperSegment: Sendable, Codable, Equatable {
    public let start: Double
    public let end: Double
    public let text: String
    public let vadGroupId: Int
    public let noSpeechProb: Double?
    public let avgLogprob: Double?
    public let compressionRatio: Double?
    public let temperature: Double?
    public let qualityFlags: [String]
    public let words: [WhisperWord]?

    private enum CodingKeys: String, CodingKey {
        case start
        case end
        case text
        case vadGroupId = "vad_group_id"
        case noSpeechProb = "no_speech_prob"
        case avgLogprob = "avg_logprob"
        case compressionRatio = "compression_ratio"
        case temperature
        case qualityFlags = "quality_flags"
        case words
    }

    public init(
        start: Double,
        end: Double,
        text: String,
        vadGroupId: Int = 0,
        noSpeechProb: Double? = nil,
        avgLogprob: Double? = nil,
        compressionRatio: Double? = nil,
        temperature: Double? = nil,
        qualityFlags: [String] = [],
        words: [WhisperWord]? = nil
    ) {
        self.start = start.isFinite ? max(0, start) : 0
        self.end = end.isFinite ? max(self.start, end) : self.start
        self.text = text
        self.vadGroupId = max(0, vadGroupId)
        self.noSpeechProb = noSpeechProb.flatMap { $0.isFinite ? $0 : nil }
        self.avgLogprob = avgLogprob.flatMap { $0.isFinite ? $0 : nil }
        self.compressionRatio = compressionRatio.flatMap { $0.isFinite ? $0 : nil }
        self.temperature = temperature.flatMap { $0.isFinite ? $0 : nil }
        self.qualityFlags = qualityFlags
        self.words = words
    }
}

public struct WhisperHotword: Sendable, Codable, Equatable {
    public let term: String
    public let boost: Float

    public init(term: String, boost: Float) {
        self.term = term
        self.boost = boost
    }
}

public struct WhisperAlignmentData: Sendable, Codable, Equatable {
    public let headCount: Int
    public let rowCount: Int
    public let frameCount: Int
    public let sotPrefixLen: Int
    public let contentFrames: Int
    public let textTokens: [Int]
    public let tokenLogprobs: [Float]
    public let qkValues: [Float]

    public init(
        headCount: Int,
        rowCount: Int,
        frameCount: Int,
        sotPrefixLen: Int,
        contentFrames: Int,
        textTokens: [Int],
        tokenLogprobs: [Float],
        qkValues: [Float]
    ) {
        self.headCount = headCount
        self.rowCount = rowCount
        self.frameCount = frameCount
        self.sotPrefixLen = sotPrefixLen
        self.contentFrames = contentFrames
        self.textTokens = textTokens
        self.tokenLogprobs = tokenLogprobs
        self.qkValues = qkValues
    }
}

public struct WhisperModelMetadata: Sendable, Codable, Equatable {
    public let modelId: String
    public let format: String
    public let precision: String
    public let weightsSha256: String?
    public let adapterId: String?

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case format
        case precision
        case weightsSha256 = "weights_sha256"
        case adapterId = "adapter_id"
    }

    public init(
        modelId: String,
        format: String = "safetensors",
        precision: String = "fp16",
        weightsSha256: String? = nil,
        adapterId: String? = nil
    ) {
        self.modelId = modelId
        self.format = format
        self.precision = precision
        self.weightsSha256 = weightsSha256
        self.adapterId = adapterId
    }
}

public struct WhisperTranscriptionResult: Sendable, Codable, Equatable {
    public let text: String
    public let segments: [WhisperSegment]
    public let detectedLanguage: String?
    public let durationSeconds: Double
    public let promptTokens: Int
    public let generationTokens: Int
    public let elapsedSeconds: Double
    public let peakMemoryBytes: Int
    public let alignment: WhisperAlignmentData?
    /// `P(<|nospeech|>)` of the settled decode (lowest finite across speech windows).
    public let noSpeechProb: Double?
    /// Mean token log-probability of the settled decode across speech windows.
    public let avgLogprob: Double?
    /// zlib compression ratio of the settled full text.
    public let compressionRatio: Double?
    public let discardedHallucinationSegments: Int
    public let speechGroups: Int

    public init(
        text: String,
        segments: [WhisperSegment],
        detectedLanguage: String?,
        durationSeconds: Double,
        promptTokens: Int,
        generationTokens: Int,
        elapsedSeconds: Double,
        peakMemoryBytes: Int,
        alignment: WhisperAlignmentData? = nil,
        noSpeechProb: Double? = nil,
        avgLogprob: Double? = nil,
        compressionRatio: Double? = nil,
        discardedHallucinationSegments: Int = 0,
        speechGroups: Int = 0
    ) {
        self.text = text
        self.segments = segments
        self.detectedLanguage = detectedLanguage
        self.durationSeconds = durationSeconds
        self.promptTokens = promptTokens
        self.generationTokens = generationTokens
        self.elapsedSeconds = elapsedSeconds
        self.peakMemoryBytes = peakMemoryBytes
        self.alignment = alignment
        self.noSpeechProb = noSpeechProb.flatMap { $0.isFinite ? $0 : nil }
        self.avgLogprob = avgLogprob.flatMap { $0.isFinite ? $0 : nil }
        self.compressionRatio = compressionRatio.flatMap { $0.isFinite ? $0 : nil }
        self.discardedHallucinationSegments = max(0, discardedHallucinationSegments)
        self.speechGroups = max(0, speechGroups)
    }
}

public enum WhisperStreamEvent: Sendable {
    case token(String)
    case segment(WhisperSegment)
    case completed(WhisperTranscriptionResult)
}

public struct WhisperTranscriptionOptions: Sendable, Equatable {
    /// ISO 639-1 code (e.g. "pl", "en") or full name (e.g. "Polish"). `nil` auto-detects.
    public var language: String?
    public var task: WhisperTask
    /// Emit segment timestamps for both short (<= 30s) and long-form audio.
    public var withTimestamps: Bool
    /// Greedy decoding at 0.0; categorical sampling above 0.0.
    public var temperature: Float
    /// Maximum tokens sampled per 30s window (clamped to model text context).
    public var maxTokensPerWindow: Int
    /// Optional domain vocabulary / context prompt prepended via `<|startofprev|>`.
    public var initialPrompt: String?
    /// Suppress silent windows when `P(<|nospeech|>)` exceeds this threshold and confidence
    /// falls below `logprobThreshold` (`nil` disables, or set `disableNoSpeechSuppression = true`).
    public var noSpeechThreshold: Float?
    /// Explicitly disable no-speech window suppression and no-speech segment discard
    /// regardless of `noSpeechThreshold`. Defaults to `false`.
    public var disableNoSpeechSuppression: Bool
    /// Optional cap on the opening timestamp index (0.02s steps; e.g. 50 = 1.0s).
    public var maxInitialTimestampIndex: Int?
    /// Emit window progress logs to stderr.
    public var verbose: Bool
    /// Minimum average token log-probability accepted before escalating temperature (default `-1.0`).
    public var logprobThreshold: Float?
    /// Maximum zlib compression ratio accepted before escalating / discarding (default `2.4`).
    public var compressionRatioThreshold: Float?
    /// Escalating decoding temperatures tried on cached encoder features when `temperature <= 0`.
    public var temperatureSchedule: [Float]
    /// Compute word-level timestamps via cross-attention DTW (falling back honestly if unavailable).
    public var alignWords: Bool
    /// Optional shallow-fusion hotword vocabulary boosts applied to decoder text logits.
    public var hotwords: [WhisperHotword]
    /// Execute synchronous MLX Whisper kernels inside an isolated GPU `MLX.Stream`
    /// so background audio passes do not contend on the default stream.
    public var useDedicatedGPUStream: Bool

    public init(
        language: String? = nil,
        task: WhisperTask = .transcribe,
        withTimestamps: Bool = true,
        temperature: Float = 0.0,
        maxTokensPerWindow: Int = 224,
        initialPrompt: String? = nil,
        noSpeechThreshold: Float? = 0.6,
        disableNoSpeechSuppression: Bool = false,
        maxInitialTimestampIndex: Int? = nil,
        verbose: Bool = false,
        logprobThreshold: Float? = -1.0,
        compressionRatioThreshold: Float? = 2.4,
        temperatureSchedule: [Float] = [0.0, 0.2, 0.4, 0.6],
        alignWords: Bool = false,
        hotwords: [WhisperHotword] = [],
        useDedicatedGPUStream: Bool = false
    ) {
        self.language = language
        self.task = task
        self.withTimestamps = withTimestamps
        self.temperature = temperature
        self.maxTokensPerWindow = maxTokensPerWindow
        self.initialPrompt = initialPrompt
        self.noSpeechThreshold = noSpeechThreshold
        self.disableNoSpeechSuppression = disableNoSpeechSuppression
        self.maxInitialTimestampIndex = maxInitialTimestampIndex
        self.verbose = verbose
        self.logprobThreshold = logprobThreshold
        self.compressionRatioThreshold = compressionRatioThreshold
        self.temperatureSchedule = temperatureSchedule
        self.alignWords = alignWords
        self.hotwords = hotwords
        self.useDedicatedGPUStream = useDedicatedGPUStream
    }
}

public enum WhisperError: Error, LocalizedError, Sendable {
    case missingConfig(URL)
    case missingWeights(URL)
    case missingTokenizer(URL)
    case invalidWeights(String)
    case invalidMelFilters(String)
    case audioLoadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingConfig(let url):
            return "Missing config.json in \(url.path)"
        case .missingWeights(let url):
            return "No .safetensors weight files found in \(url.path)"
        case .missingTokenizer(let url):
            return "Missing tokenizer.json in \(url.path)"
        case .invalidWeights(let detail):
            return "Invalid Whisper weights: \(detail)"
        case .invalidMelFilters(let detail):
            return "Invalid mel_filters.npz: \(detail)"
        case .audioLoadFailed(let detail):
            return "Failed to decode audio to 16 kHz mono PCM: \(detail)"
        }
    }
}

// MARK: - Model & Audio Configuration

public struct WhisperConfig: Codable, Sendable, Equatable {
    public var modelType: String
    public var vocabSize: Int
    public var numMelBins: Int

    public var dModel: Int
    public var encoderLayers: Int
    public var encoderAttentionHeads: Int
    public var encoderFfnDim: Int
    public var maxSourcePositions: Int

    public var decoderLayers: Int
    public var decoderAttentionHeads: Int
    public var decoderFfnDim: Int
    public var maxTargetPositions: Int

    public var bosTokenId: Int
    public var eosTokenId: Int
    public var padTokenId: Int
    public var decoderStartTokenId: Int

    public var scaleEmbedding: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case numMelBins = "num_mel_bins"
        case dModel = "d_model"
        case encoderLayers = "encoder_layers"
        case encoderAttentionHeads = "encoder_attention_heads"
        case encoderFfnDim = "encoder_ffn_dim"
        case maxSourcePositions = "max_source_positions"
        case decoderLayers = "decoder_layers"
        case decoderAttentionHeads = "decoder_attention_heads"
        case decoderFfnDim = "decoder_ffn_dim"
        case maxTargetPositions = "max_target_positions"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
        case padTokenId = "pad_token_id"
        case decoderStartTokenId = "decoder_start_token_id"
        case scaleEmbedding = "scale_embedding"

        // OpenAI / mlx-whisper / LibraxisAI quantized layout
        case nMels = "n_mels"
        case nVocab = "n_vocab"
        case nAudioState = "n_audio_state"
        case nAudioHead = "n_audio_head"
        case nAudioLayer = "n_audio_layer"
        case nAudioCtx = "n_audio_ctx"
        case nTextState = "n_text_state"
        case nTextHead = "n_text_head"
        case nTextLayer = "n_text_layer"
        case nTextCtx = "n_text_ctx"
    }

    public init(
        modelType: String = "whisper",
        vocabSize: Int = 51866,
        numMelBins: Int = 128,
        dModel: Int = 1280,
        encoderLayers: Int = 32,
        encoderAttentionHeads: Int = 20,
        encoderFfnDim: Int = 5120,
        maxSourcePositions: Int = 1500,
        decoderLayers: Int = 4,
        decoderAttentionHeads: Int = 20,
        decoderFfnDim: Int = 5120,
        maxTargetPositions: Int = 448,
        bosTokenId: Int = 50257,
        eosTokenId: Int = 50257,
        padTokenId: Int = 50257,
        decoderStartTokenId: Int = 50258,
        scaleEmbedding: Bool = false
    ) {
        self.modelType = modelType
        self.vocabSize = vocabSize
        self.numMelBins = numMelBins
        self.dModel = dModel
        self.encoderLayers = encoderLayers
        self.encoderAttentionHeads = encoderAttentionHeads
        self.encoderFfnDim = encoderFfnDim
        self.maxSourcePositions = maxSourcePositions
        self.decoderLayers = decoderLayers
        self.decoderAttentionHeads = decoderAttentionHeads
        self.decoderFfnDim = decoderFfnDim
        self.maxTargetPositions = maxTargetPositions
        self.bosTokenId = bosTokenId
        self.eosTokenId = eosTokenId
        self.padTokenId = padTokenId
        self.decoderStartTokenId = decoderStartTokenId
        self.scaleEmbedding = scaleEmbedding
    }

    public init(from decoder: Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "whisper"

        vocabSize =
            try c.decodeIfPresent(Int.self, forKey: .vocabSize)
            ?? c.decodeIfPresent(Int.self, forKey: .nVocab) ?? 51865
        numMelBins =
            try c.decodeIfPresent(Int.self, forKey: .numMelBins)
            ?? c.decodeIfPresent(Int.self, forKey: .nMels) ?? 80

        let audioState = try c.decodeIfPresent(Int.self, forKey: .nAudioState)
        let textState = try c.decodeIfPresent(Int.self, forKey: .nTextState)
        dModel =
            try c.decodeIfPresent(Int.self, forKey: .dModel)
            ?? audioState ?? textState ?? 384

        encoderLayers =
            try c.decodeIfPresent(Int.self, forKey: .encoderLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .nAudioLayer) ?? 4
        encoderAttentionHeads =
            try c.decodeIfPresent(Int.self, forKey: .encoderAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .nAudioHead) ?? 6
        encoderFfnDim = try c.decodeIfPresent(Int.self, forKey: .encoderFfnDim) ?? (4 * dModel)
        maxSourcePositions =
            try c.decodeIfPresent(Int.self, forKey: .maxSourcePositions)
            ?? c.decodeIfPresent(Int.self, forKey: .nAudioCtx) ?? 1500

        decoderLayers =
            try c.decodeIfPresent(Int.self, forKey: .decoderLayers)
            ?? c.decodeIfPresent(Int.self, forKey: .nTextLayer) ?? 4
        decoderAttentionHeads =
            try c.decodeIfPresent(Int.self, forKey: .decoderAttentionHeads)
            ?? c.decodeIfPresent(Int.self, forKey: .nTextHead) ?? 6
        decoderFfnDim = try c.decodeIfPresent(Int.self, forKey: .decoderFfnDim) ?? (4 * dModel)
        maxTargetPositions =
            try c.decodeIfPresent(Int.self, forKey: .maxTargetPositions)
            ?? c.decodeIfPresent(Int.self, forKey: .nTextCtx) ?? 448

        bosTokenId = try c.decodeIfPresent(Int.self, forKey: .bosTokenId) ?? 50257
        eosTokenId = try c.decodeIfPresent(Int.self, forKey: .eosTokenId) ?? 50257
        padTokenId = try c.decodeIfPresent(Int.self, forKey: .padTokenId) ?? 50257
        decoderStartTokenId = try c.decodeIfPresent(Int.self, forKey: .decoderStartTokenId) ?? 50258
        scaleEmbedding = try c.decodeIfPresent(Bool.self, forKey: .scaleEmbedding) ?? false
    }

    public func encode(to encoder: Swift.Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(numMelBins, forKey: .numMelBins)
        try c.encode(dModel, forKey: .dModel)
        try c.encode(encoderLayers, forKey: .encoderLayers)
        try c.encode(encoderAttentionHeads, forKey: .encoderAttentionHeads)
        try c.encode(encoderFfnDim, forKey: .encoderFfnDim)
        try c.encode(maxSourcePositions, forKey: .maxSourcePositions)
        try c.encode(decoderLayers, forKey: .decoderLayers)
        try c.encode(decoderAttentionHeads, forKey: .decoderAttentionHeads)
        try c.encode(decoderFfnDim, forKey: .decoderFfnDim)
        try c.encode(maxTargetPositions, forKey: .maxTargetPositions)
        try c.encode(bosTokenId, forKey: .bosTokenId)
        try c.encode(eosTokenId, forKey: .eosTokenId)
        try c.encode(padTokenId, forKey: .padTokenId)
        try c.encode(decoderStartTokenId, forKey: .decoderStartTokenId)
        try c.encode(scaleEmbedding, forKey: .scaleEmbedding)
    }
}

public struct WhisperGenerationConfig: Codable, Sendable, Equatable {
    public var isMultilingual: Bool?
    public var decoderStartTokenId: Int?
    public var bosTokenId: Int?
    public var eosTokenId: Int?
    public var padTokenId: Int?
    public var noTimestampsTokenId: Int?
    public var prevSotTokenId: Int?
    public var maxInitialTimestampIndex: Int?
    public var maxLength: Int?
    public var suppressTokens: [Int]?
    public var beginSuppressTokens: [Int]?
    public var langToId: [String: Int]?
    public var taskToId: [String: Int]?
    public var alignmentHeads: [[Int]]?

    enum CodingKeys: String, CodingKey {
        case isMultilingual = "is_multilingual"
        case decoderStartTokenId = "decoder_start_token_id"
        case bosTokenId = "bos_token_id"
        case eosTokenId = "eos_token_id"
        case padTokenId = "pad_token_id"
        case noTimestampsTokenId = "no_timestamps_token_id"
        case prevSotTokenId = "prev_sot_token_id"
        case maxInitialTimestampIndex = "max_initial_timestamp_index"
        case maxLength = "max_length"
        case suppressTokens = "suppress_tokens"
        case beginSuppressTokens = "begin_suppress_tokens"
        case langToId = "lang_to_id"
        case taskToId = "task_to_id"
        case alignmentHeads = "alignment_heads"
    }
}

public enum WhisperAudioConfig {
    public static let sampleRate: Int = 16_000
    public static let nFft: Int = 400
    public static let hopLength: Int = 160
    public static let chunkLengthSeconds: Int = 30
    public static let nFrames: Int = 3_000
    public static let inputStride: Int = 2
    public static var chunkLengthSamples: Int { chunkLengthSeconds * sampleRate }
    public static var timePrecision: Double {
        Double(inputStride * hopLength) / Double(sampleRate)
    }
}
