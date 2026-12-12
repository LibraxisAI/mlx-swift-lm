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
    /// Longest transcription request, in seconds: one Whisper window.
    public static let maxAudioSeconds = 28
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
}

public enum MLXResidency: String, Codable, Sendable {
    case keepWarm = "keep-warm"
    case evictAfter = "evict-after"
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

public enum MLXOperation: Codable, Sendable {
    case transcribe(pcm16kMono: [Float], language: MLXLanguage, hotwords: [String])
    case generate(prompt: String, images: [Data], maxTokens: Int, jsonSchema: String? = nil)
    case embed(text: String)
    case detectSpeech(audio: MLXAudioSource)
    case diarize(audio: MLXAudioSource, options: MLXDiarizationOptions = .init())
    case synthesize(text: String, voice: String?, language: String?)
    case capabilities
    case ping

    public var priority: MLXPriority {
        switch self {
        case .transcribe, .detectSpeech, .diarize: .audio
        case .generate, .embed, .synthesize, .capabilities, .ping: .text
        }
    }

    /// Operations that load no model.
    public var isModelFree: Bool {
        switch self {
        case .capabilities, .ping: true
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

    enum CodingKeys: String, CodingKey {
        case contractVersion = "contract_version"
        case operation, model
        case residencyHint = "residency_hint"
    }

    public init(
        operation: MLXOperation, model: String, residencyHint: MLXResidency = .keepWarm,
        contractVersion: Int = MLXServiceContractVersion.current
    ) {
        self.contractVersion = contractVersion
        self.operation = operation
        self.model = model
        self.residencyHint = residencyHint
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        // A request without a version predates versioning: version 1.
        contractVersion = try container.decodeIfPresent(Int.self, forKey: .contractVersion) ?? 1
        operation = try container.decode(MLXOperation.self, forKey: .operation)
        model = try container.decode(String.self, forKey: .model)
        residencyHint =
            try container.decodeIfPresent(MLXResidency.self, forKey: .residencyHint) ?? .keepWarm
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

/// Decode quality and cost of one transcription, for host-side gating and telemetry.
public struct MLXTranscriptionMetrics: Codable, Sendable, Equatable {
    public let audioSeconds: Double
    public let elapsedSeconds: Double
    public let generatedTokens: Int
    public let noSpeechProbability: Double?
    public let averageLogProbability: Double?
    public let compressionRatio: Double?
    public let discardedHallucinationSegments: Int

    public init(
        audioSeconds: Double, elapsedSeconds: Double, generatedTokens: Int,
        noSpeechProbability: Double?, averageLogProbability: Double?, compressionRatio: Double?,
        discardedHallucinationSegments: Int
    ) {
        self.audioSeconds = audioSeconds
        self.elapsedSeconds = elapsedSeconds
        self.generatedTokens = generatedTokens
        self.noSpeechProbability = noSpeechProbability
        self.averageLogProbability = averageLogProbability
        self.compressionRatio = compressionRatio
        self.discardedHallucinationSegments = discardedHallucinationSegments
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
        text: String, language: MLXLanguage, words: [MLXWord],
        metrics: MLXTranscriptionMetrics? = nil)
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
