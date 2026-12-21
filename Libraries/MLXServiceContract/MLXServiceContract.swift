// MLXServiceContract: the transport-neutral wire contract shared by every
// desktop host of the MLX service runtime (Pensieve, ClipDo, x9bus).
//
// Foundation only, so a host process can encode requests and decode events
// without linking MLX. The transport (XPC, Unix socket, stdio) belongs to the
// host; this module never names one.

import Foundation

/// Version of this contract. Bump on any change that an older peer would decode
/// differently. Additive optional fields do not require a bump.
/// Named apart from the module, so `MLXServiceContract.MLXRequest` still resolves.
public enum MLXServiceContractVersion {
    public static let current = 1
}

/// Input limits the runtime enforces. Hosts may reject earlier with the same values.
public enum MLXServiceLimits {
    public static let sampleRate = 16_000
    /// Longest single-window transcription request, in seconds (one full 30 s Whisper chunk).
    public static let maxAudioSeconds = 30
    /// Longest inline PCM for speech detection and diarization, in seconds.
    public static let maxAnalysisPCMSeconds = 600
    /// Longest audio file for speech detection and diarization, in seconds.
    public static let maxAnalysisFileSeconds = 4 * 3600
    public static let maxAudioPathBytes = 4096
    /// Longest synthesized output, in seconds.
    public static let maxSpeechOutputSeconds = 300
    public static let maxHotwords = 64
    public static let maxHotwordBytes = 256
    public static let maxPromptBytes = 512_000
    public static let maxGenerationTokens = 4096
    public static let maxImages = 8
    public static let maxImageSide: Double = 8192
    public static let maxJSONSchemaBytes = 32_000
    public static let maxEmbedBytes = 32_000
    public static let maxEmbedTokens = 512
    public static let maxSpeechTextBytes = 8192
    public static let maxVoiceBytes = 256
    public static let maxLanguageBytes = 16
    public static let maxModelBytes = 1024
    public static let maxWeightsFileBytes = 256
    public static let maxInitialPromptBytes = 8192
    public static let maxImageLabelBytes = 256
}

public enum MLXResidency: String, Codable, Sendable {
    /// Keep model weights loaded; release temporary Metal buffers after this turn.
    case keepWarm = "keep-warm"
    /// Unload model weights and release Metal buffers after this request.
    case evictAfter = "evict-after"
    /// Continuous multi-window session (e.g. 3-5 min live dictation): keep weights
    /// warm AND preserve the bounded Metal buffer pool across windows to avoid
    /// per-window IOMMU page churn, with automatic idle buffer/model eviction.
    case streamingSession = "streaming-session"
}

/// Scheduling class. Audio work is latency-critical and preempts text work.
public enum MLXPriority: String, Codable, Sendable {
    case audio, text
}

/// A spoken-language tag. `auto` asks the engine to detect the language.
///
/// Encodes as a single string, so `"auto"`, `"pl-PL"` and `"en-US"` stay
/// wire-compatible with the first Pensieve contract.
public struct MLXLanguage: RawRepresentable, Codable, Sendable, Hashable {
    public let rawValue: String

    public init(rawValue: String) { self.rawValue = rawValue }

    public static let auto = MLXLanguage(rawValue: "auto")
    public static let polish = MLXLanguage(rawValue: "pl-PL")
    public static let english = MLXLanguage(rawValue: "en-US")

    public init(from decoder: any Decoder) throws {
        rawValue = try decoder.singleValueContainer().decode(String.self)
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    /// ISO 639-1 code for Whisper. `nil` asks the engine to detect the language.
    public var whisperCode: String? {
        guard self != .auto else { return nil }
        let primary = rawValue.split(separator: "-").first.map(String.init) ?? rawValue
        let code = primary.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return code.isEmpty ? nil : code
    }

    /// Tag carried on a transcription event. An explicit selection stays put.
    /// `auto` reports the detected code, with Polish and English kept in their
    /// region-qualified form for the first Pensieve contract.
    public func tag(detected code: String?) -> MLXLanguage {
        guard self == .auto else { return self }
        switch code?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "pl", "polish": return .polish
        case "en", "english": return .english
        case let code? where !code.isEmpty && code.utf8.count <= MLXServiceLimits.maxLanguageBytes:
            return MLXLanguage(rawValue: code)
        default: return .auto
        }
    }
}

/// Audio for analysis operations: inline 16 kHz mono PCM, or a file the
/// service process can read (decoded, downmixed and resampled to 16 kHz).
/// A sandboxed service can only read files its sandbox grants.
public enum MLXAudioSource: Codable, Sendable {
    case pcm16kMono([Float])
    case file(path: String)
}

/// Sortformer streaming parameters. `nil` keeps the model defaults.
public struct MLXDiarizationOptions: Codable, Sendable, Equatable {
    public var chunkSeconds: Float?
    public var threshold: Float?

    public init(chunkSeconds: Float? = nil, threshold: Float? = nil) {
        self.chunkSeconds = chunkSeconds
        self.threshold = threshold
    }
}

/// Weighted shallow-fusion hotword term for Whisper decoding.
public struct MLXHotword: Codable, Sendable, Equatable {
    public var term: String
    public var boost: Float

    public init(term: String, boost: Float = 2.0) {
        self.term = term
        self.boost = boost
    }
}

/// Type-safe JSON value for `MLXGenerateOptions.additionalContext`.
public enum MLXJSONValue: Hashable, Codable, Sendable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([MLXJSONValue])
    case object([String: MLXJSONValue])

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()

        if container.decodeNil() {
            self = .null
        } else if let bool = try? container.decode(Bool.self) {
            self = .bool(bool)
        } else if let int = try? container.decode(Int.self) {
            self = .int(int)
        } else if let double = try? container.decode(Double.self) {
            self = .double(double)
        } else if let string = try? container.decode(String.self) {
            self = .string(string)
        } else if let array = try? container.decode([MLXJSONValue].self) {
            self = .array(array)
        } else if let object = try? container.decode([String: MLXJSONValue].self) {
            self = .object(object)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "Cannot decode MLXJSONValue")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()

        switch self {
        case .null:
            try container.encodeNil()
        case .bool(let value):
            try container.encode(value)
        case .int(let value):
            try container.encode(value)
        case .double(let value):
            try container.encode(value)
        case .string(let value):
            try container.encode(value)
        case .array(let value):
            try container.encode(value)
        case .object(let value):
            try container.encode(value)
        }
    }

    /// Converts this value into a `Sendable` Foundation/Swift representation suitable
    /// for `UserInput.additionalContext`.
    public var sendableValue: any Sendable {
        switch self {
        case .null:
            return NSNull()
        case .bool(let value):
            return value
        case .int(let value):
            return value
        case .double(let value):
            return value
        case .string(let value):
            return value
        case .array(let value):
            return value.map(\.sendableValue)
        case .object(let value):
            return value.mapValues(\.sendableValue)
        }
    }
}

/// Optional generation parameters for `.generate` (additive v1.1 fields).
/// Omitted on the wire when `nil` so v1 peers stay wire-compatible.
public struct MLXGenerateOptions: Codable, Sendable, Equatable {
    /// Optional system instruction prepended as a `.system` message before the user prompt.
    public var systemPrompt: String?
    /// Multiplicative repetition penalty factor applied to recent tokens (`> 0`).
    public var repetitionPenalty: Float?
    /// Number of recent tokens considered when applying `repetitionPenalty`.
    public var repetitionContextSize: Int?
    /// Model-specific chat-template context merged into `UserInput.additionalContext`
    /// (for example `["enable_thinking": .bool(false)]`).
    public var additionalContext: [String: MLXJSONValue]?
    /// Optional per-image labels applied to multimodal inputs in order (for example
    /// `["image 1", "image 2"]`), rendered before each image as `[label]`.
    public var imageLabels: [String]?
    /// Enable xgrammar jump-forward token emission when `jsonSchema` is set.
    /// Defaults to `false` when `nil`.
    public var fastForward: Bool?
    /// Optional maximum number of fast-forward tokens accepted per grammar commit
    /// when `fastForward == true`. `nil` leaves xgrammar's boundary-safe prefix uncapped.
    public var maxFastForwardTokens: Int?

    public init(
        systemPrompt: String? = nil,
        repetitionPenalty: Float? = nil,
        repetitionContextSize: Int? = nil,
        additionalContext: [String: MLXJSONValue]? = nil,
        imageLabels: [String]? = nil,
        fastForward: Bool? = nil,
        maxFastForwardTokens: Int? = nil
    ) {
        self.systemPrompt = systemPrompt
        self.repetitionPenalty = repetitionPenalty
        self.repetitionContextSize = repetitionContextSize
        self.additionalContext = additionalContext
        self.imageLabels = imageLabels
        self.fastForward = fastForward
        self.maxFastForwardTokens = maxFastForwardTokens
    }
}

/// Extended optional Whisper decoding parameters for streaming helpers (`x9bus`)
/// and precision terminal passes. Omitted on the wire when `nil`.
public struct MLXTranscribeOptions: Codable, Sendable, Equatable {
    /// Specific `.safetensors` filename inside the resolved model directory (e.g. Q8 payload).
    public var weightsFile: String?
    /// Emit timestamp tokens during decoding (`true` by default).
    public var withTimestamps: Bool?
    /// Run cross-attention DTW word-level alignment (`true` by default unless disabled for speed/heat).
    public var alignWords: Bool?
    /// Optional lexical / right-context prompt prepended via `<|startofprev|>`.
    public var initialPrompt: String?
    /// Silent-window suppression threshold on `P(<|nospeech|>)` in `0.0 ... 1.0`.
    /// When `nil`, defaults to `0.6`. Setting `disableNoSpeechSuppression = true`
    /// disables Whisper no-speech suppression regardless of this threshold.
    public var noSpeechThreshold: Double?
    /// Explicitly disable Whisper no-speech window suppression and no-speech segment
    /// discard regardless of `noSpeechThreshold`. When `nil` or `false`, standard
    /// threshold-based suppression applies (`0.6` by default).
    public var disableNoSpeechSuppression: Bool?
    /// Per-term hotword logit boosts; overrides the flat `boost = 2.0` on `hotwords` when set.
    public var hotwordBoosts: [MLXHotword]?
    /// Force single-pass greedy decoding (`temperatureSchedule = [0.0]`) without fallback retries.
    /// When `nil`, defaults to `true` under `.sustainedStreaming` and `false` under `.interactive`.
    public var singlePassGreedy: Bool?
    /// Include segment-level spans (`MLXTranscriptionSegment`) on `.transcription`.
    public var includeSegments: Bool
    /// Include raw pre-softmax cross-attention alignment QK matrix (`MLXTranscriptionAlignment`).
    public var includeAlignment: Bool

    public init(
        weightsFile: String? = nil,
        withTimestamps: Bool? = nil,
        alignWords: Bool? = nil,
        initialPrompt: String? = nil,
        noSpeechThreshold: Double? = nil,
        disableNoSpeechSuppression: Bool? = nil,
        hotwordBoosts: [MLXHotword]? = nil,
        singlePassGreedy: Bool? = nil,
        includeSegments: Bool = false,
        includeAlignment: Bool = false
    ) {
        self.weightsFile = weightsFile
        self.withTimestamps = withTimestamps
        self.alignWords = alignWords
        self.initialPrompt = initialPrompt
        self.noSpeechThreshold = noSpeechThreshold
        self.disableNoSpeechSuppression = disableNoSpeechSuppression
        self.hotwordBoosts = hotwordBoosts
        self.singlePassGreedy = singlePassGreedy
        self.includeSegments = includeSegments
        self.includeAlignment = includeAlignment
    }
}

public enum MLXOperation: Codable, Sendable {
    case transcribe(
        pcm16kMono: [Float],
        language: MLXLanguage,
        hotwords: [String],
        options: MLXTranscribeOptions? = nil
    )
    case detectLanguage(pcm16kMono: [Float], weightsFile: String? = nil)
    case warmup(weightsFile: String? = nil)
    case generate(
        prompt: String,
        images: [Data],
        maxTokens: Int,
        jsonSchema: String? = nil,
        options: MLXGenerateOptions? = nil
    )
    case embed(text: String)
    case detectSpeech(audio: MLXAudioSource)
    case diarize(audio: MLXAudioSource, options: MLXDiarizationOptions = .init())
    case synthesize(text: String, voice: String?, language: String?)
    case thermalStatus
    case capabilities
    case ping

    public var priority: MLXPriority {
        switch self {
        case .transcribe, .detectLanguage, .warmup, .detectSpeech, .diarize: .audio
        case .generate, .embed, .synthesize, .thermalStatus, .capabilities, .ping: .text
        }
    }

    /// Operations that load no model.
    public var isModelFree: Bool {
        switch self {
        case .thermalStatus, .capabilities, .ping: true
        default: false
        }
    }
}

public struct MLXRequest: Codable, Sendable {
    public let contractVersion: Int
    public let operation: MLXOperation
    /// A Hugging Face repository id (`org/name`) or an absolute local directory.
    public let model: String
    public let residencyHint: MLXResidency
    public let executionProfile: MLXExecutionProfile

    enum CodingKeys: String, CodingKey {
        case contractVersion = "contract_version"
        case operation, model
        case residencyHint = "residency_hint"
        case executionProfile = "execution_profile"
    }

    public init(
        operation: MLXOperation,
        model: String,
        residencyHint: MLXResidency = .keepWarm,
        executionProfile: MLXExecutionProfile = .interactive,
        contractVersion: Int = MLXServiceContractVersion.current
    ) {
        self.contractVersion = contractVersion
        self.operation = operation
        self.model = model
        self.residencyHint = residencyHint
        self.executionProfile = executionProfile
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        // A request without a version predates versioning: version 1.
        contractVersion = try container.decodeIfPresent(Int.self, forKey: .contractVersion) ?? 1
        operation = try container.decode(MLXOperation.self, forKey: .operation)
        model = try container.decode(String.self, forKey: .model)
        residencyHint =
            try container.decodeIfPresent(MLXResidency.self, forKey: .residencyHint) ?? .keepWarm
        executionProfile =
            try container.decodeIfPresent(MLXExecutionProfile.self, forKey: .executionProfile)
            ?? .interactive
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(contractVersion, forKey: .contractVersion)
        try container.encode(operation, forKey: .operation)
        try container.encode(model, forKey: .model)
        try container.encode(residencyHint, forKey: .residencyHint)
        if executionProfile != .interactive {
            try container.encode(executionProfile, forKey: .executionProfile)
        }
    }

    /// True when this request belongs to a continuous background streaming pipeline.
    public var isSustainedStreaming: Bool {
        executionProfile == .sustainedStreaming || residencyHint == .streamingSession
    }
}

public struct MLXWord: Codable, Sendable, Equatable {
    public let text: String
    public let start: Double
    public let end: Double
    public let probability: Double?

    public init(text: String, start: Double, end: Double, probability: Double? = nil) {
        self.text = text
        self.start = start
        self.end = end
        self.probability = probability
    }
}

/// Segment-level Whisper output span.
public struct MLXTranscriptionSegment: Codable, Sendable, Equatable {
    public let start: Double
    public let end: Double
    public let text: String

    public init(start: Double, end: Double, text: String) {
        self.start = start.isFinite ? start : 0
        self.end = end.isFinite ? max(self.start, end) : self.start
        self.text = text
    }
}

/// Raw cross-attention QK alignment matrix for hosts running custom DTW / ledger word pinning.
public struct MLXTranscriptionAlignment: Codable, Sendable, Equatable {
    public let heads: Int
    public let rows: Int
    public let frames: Int
    public let sotPrefixLength: Int
    public let contentFrames: Int
    public let textTokens: [Int]
    public let tokenLogprobs: [Float]?
    public let qkValues: [Float]

    public init(
        heads: Int,
        rows: Int,
        frames: Int,
        sotPrefixLength: Int,
        contentFrames: Int,
        textTokens: [Int],
        tokenLogprobs: [Float]?,
        qkValues: [Float]
    ) {
        self.heads = heads
        self.rows = rows
        self.frames = frames
        self.sotPrefixLength = sotPrefixLength
        self.contentFrames = contentFrames
        self.textTokens = textTokens
        self.tokenLogprobs = tokenLogprobs
        self.qkValues = qkValues
    }
}

/// Warmup receipt emitted by `.warmup`.
public struct MLXModelReadyInfo: Codable, Sendable, Equatable {
    public let vocabSize: Int?
    public let numMelBins: Int?
    public let decoderLayers: Int?
    public let loadSeconds: Double

    public init(
        vocabSize: Int? = nil,
        numMelBins: Int? = nil,
        decoderLayers: Int? = nil,
        loadSeconds: Double
    ) {
        self.vocabSize = vocabSize
        self.numMelBins = numMelBins
        self.decoderLayers = decoderLayers
        self.loadSeconds = loadSeconds
    }
}

/// Decode quality, cost, and live thermal cadence budget of one transcription.
public struct MLXTranscriptionMetrics: Codable, Sendable, Equatable {
    public let audioSeconds: Double
    public let elapsedSeconds: Double
    public let generatedTokens: Int
    public let noSpeechProbability: Double?
    public let averageLogProbability: Double?
    public let compressionRatio: Double?
    public let discardedHallucinationSegments: Int
    public let peakMemoryBytes: Int?
    public let thermalBudget: MLXStreamingThermalBudget?

    public init(
        audioSeconds: Double,
        elapsedSeconds: Double,
        generatedTokens: Int,
        noSpeechProbability: Double?,
        averageLogProbability: Double?,
        compressionRatio: Double?,
        discardedHallucinationSegments: Int,
        peakMemoryBytes: Int? = nil,
        thermalBudget: MLXStreamingThermalBudget? = nil
    ) {
        self.audioSeconds = audioSeconds
        self.elapsedSeconds = elapsedSeconds
        self.generatedTokens = generatedTokens
        self.noSpeechProbability = noSpeechProbability
        self.averageLogProbability = averageLogProbability
        self.compressionRatio = compressionRatio
        self.discardedHallucinationSegments = discardedHallucinationSegments
        self.peakMemoryBytes = peakMemoryBytes
        self.thermalBudget = thermalBudget
    }
}

/// One speaker turn. Speakers are numbered from 0 in order of first appearance.
public struct MLXSpeakerTurn: Codable, Sendable, Equatable {
    public let speaker: Int
    public let start: Double
    public let end: Double

    public init(speaker: Int, start: Double, end: Double) {
        self.speaker = speaker
        self.start = start
        self.end = end
    }
}

public struct MLXCapabilities: Codable, Sendable, Equatable {
    public let contractVersion: Int
    public let operations: [String]

    public init(contractVersion: Int, operations: [String]) {
        self.contractVersion = contractVersion
        self.operations = operations
    }
}

public enum MLXEvent: Codable, Sendable {
    case pid(Int32)
    case text(String)
    case transcription(
        text: String,
        language: MLXLanguage,
        words: [MLXWord],
        metrics: MLXTranscriptionMetrics? = nil,
        segments: [MLXTranscriptionSegment]? = nil,
        alignment: MLXTranscriptionAlignment? = nil
    )
    case detectedLanguage(language: MLXLanguage, elapsedSeconds: Double)
    case modelReady(MLXModelReadyInfo)
    case thermalStatus(MLXThermalSnapshot)
    case embedding([Float])
    case speechRanges([Range<Double>])
    case speakerTurns([MLXSpeakerTurn])
    case pcm(samples: [Float], sampleRate: Int)
    case capabilities(MLXCapabilities)
    case finished
    case failed(MLXServiceError)
}

/// Whether a failure happened before inference started (the host may fall back
/// to another engine) or during it.
public enum MLXFailurePhase: String, Codable, Sendable {
    case launch, runtime
}

public enum MLXServiceError: String, Codable, LocalizedError, Sendable {
    case invalidRequest, unsupportedContract, interrupted, modelUnavailable, inferenceFailed,
        preempted, memoryPressure

    public var phase: MLXFailurePhase {
        switch self {
        case .invalidRequest, .unsupportedContract, .modelUnavailable, .memoryPressure: .launch
        case .interrupted, .inferenceFailed, .preempted: .runtime
        }
    }

    public var errorDescription: String? {
        switch self {
        case .invalidRequest: "Invalid request to the on-device AI service."
        case .unsupportedContract: "The on-device AI service does not support this request version."
        case .interrupted: "The on-device AI service disconnected. Retry to reconnect."
        case .modelUnavailable: "The on-device model could not be opened."
        case .inferenceFailed: "The on-device model could not complete the request."
        case .preempted: "Local text generation stopped to give dictation priority."
        case .memoryPressure: "The on-device AI service could not continue under memory pressure."
        }
    }
}
