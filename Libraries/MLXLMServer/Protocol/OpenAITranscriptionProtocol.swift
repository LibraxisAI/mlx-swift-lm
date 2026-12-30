import Foundation

/// The `response_format` values `POST /v1/audio/transcriptions` serves.
public enum OpenAITranscriptionResponseFormat: String, Codable, Sendable, Equatable {
    case json = "json"
    case verboseJSON = "verbose_json"
    case diarizedJSON = "diarized_json"
    case text = "text"
}

/// A decoded `multipart/form-data` transcription request.
public struct OpenAITranscriptionRequest: Sendable, Equatable {
    public static let defaultFilename = "audio.wav"

    /// Raw bytes of the uploaded audio file.
    public var fileData: Data
    /// Upload filename. Its extension tells the audio decoder the container format.
    public var filename: String
    /// Requested model id. `nil` selects the configured Whisper model.
    public var model: String?
    /// ISO 639-1 language code. `nil` detects the language.
    public var language: String?
    /// Context text passed to Whisper as the initial prompt.
    public var prompt: String?
    public var responseFormat: OpenAITranscriptionResponseFormat
    public var temperature: Float
    /// Requested timestamp granularities (`segment`, `word`).
    public var timestampGranularities: [String]
    /// Optional hotword boost terms parsed from `hotwords`.
    public var hotwords: [String]
    public var diarize: Bool

    var wantsDiarization: Bool { diarize || responseFormat == .diarizedJSON }

    public init(
        fileData: Data,
        filename: String = OpenAITranscriptionRequest.defaultFilename,
        model: String? = nil,
        language: String? = nil,
        prompt: String? = nil,
        responseFormat: OpenAITranscriptionResponseFormat = .json,
        temperature: Float = 0.0,
        timestampGranularities: [String] = [],
        hotwords: [String] = [],
        diarize: Bool = false
    ) {
        self.fileData = fileData
        self.filename = filename
        self.model = model
        self.language = language
        self.prompt = prompt
        self.responseFormat = responseFormat
        self.temperature = temperature
        self.timestampGranularities = timestampGranularities
        self.hotwords = hotwords
        self.diarize = diarize
    }
}

public struct OpenAITranscriptionWord: Codable, Sendable, Equatable {
    public var word: String
    public var start: Double
    public var end: Double
    public var startMs: Int
    public var endMs: Int
    public var probability: Double?
    public var timingSource: String
    public var speaker: String?

    private enum CodingKeys: String, CodingKey {
        case word
        case start
        case end
        case startMs = "start_ms"
        case endMs = "end_ms"
        case probability
        case timingSource = "timing_source"
        case speaker
    }

    public init(
        word: String,
        start: Double,
        end: Double,
        startMs: Int? = nil,
        endMs: Int? = nil,
        probability: Double? = nil,
        timingSource: String,
        speaker: String? = nil
    ) {
        self.word = word
        self.start = start
        self.end = end
        self.startMs = startMs ?? max(0, Int((start * 1000.0).rounded()))
        self.endMs = endMs ?? max(self.startMs, Int((end * 1000.0).rounded()))
        self.probability = probability.flatMap { $0.isFinite ? $0 : nil }
        self.timingSource = timingSource
        self.speaker = speaker
    }
}

public struct OpenAITranscriptionSegment: Codable, Sendable, Equatable {
    public var id: Int
    public var start: Double
    public var end: Double
    public var startMs: Int?
    public var endMs: Int?
    public var vadGroupId: Int?
    public var text: String
    public var noSpeechProb: Double?
    public var avgLogprob: Double?
    public var compressionRatio: Double?
    public var temperature: Double?
    public var qualityFlags: [String]?
    public var words: [OpenAITranscriptionWord]?
    public var speaker: String?

    private enum CodingKeys: String, CodingKey {
        case id
        case start
        case end
        case startMs = "start_ms"
        case endMs = "end_ms"
        case vadGroupId = "vad_group_id"
        case text
        case noSpeechProb = "no_speech_prob"
        case avgLogprob = "avg_logprob"
        case compressionRatio = "compression_ratio"
        case temperature
        case qualityFlags = "quality_flags"
        case words
        case speaker
    }

    public init(
        id: Int,
        start: Double,
        end: Double,
        text: String,
        startMs: Int? = nil,
        endMs: Int? = nil,
        vadGroupId: Int? = nil,
        noSpeechProb: Double? = nil,
        avgLogprob: Double? = nil,
        compressionRatio: Double? = nil,
        temperature: Double? = nil,
        qualityFlags: [String]? = nil,
        words: [OpenAITranscriptionWord]? = nil,
        speaker: String? = nil
    ) {
        self.id = id
        self.start = start
        self.end = end
        self.text = text
        self.startMs = startMs
        self.endMs = endMs
        self.vadGroupId = vadGroupId
        self.noSpeechProb = noSpeechProb.flatMap { $0.isFinite ? $0 : nil }
        self.avgLogprob = avgLogprob.flatMap { $0.isFinite ? $0 : nil }
        self.compressionRatio = compressionRatio.flatMap { $0.isFinite ? $0 : nil }
        self.temperature = temperature.flatMap { $0.isFinite ? $0 : nil }
        self.qualityFlags = qualityFlags
        self.words = words
        self.speaker = speaker
    }

    public func encode(to encoder: Swift.Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(start, forKey: .start)
        try c.encode(end, forKey: .end)
        try c.encode(startMs ?? max(0, Int((start * 1000.0).rounded())), forKey: .startMs)
        try c.encode(endMs ?? max(0, Int((end * 1000.0).rounded())), forKey: .endMs)
        try c.encode(vadGroupId ?? 0, forKey: .vadGroupId)
        try c.encode(text, forKey: .text)
        try c.encode(noSpeechProb, forKey: .noSpeechProb)
        try c.encode(avgLogprob, forKey: .avgLogprob)
        try c.encode(compressionRatio, forKey: .compressionRatio)
        try c.encodeIfPresent(temperature, forKey: .temperature)
        if let qualityFlags, !qualityFlags.isEmpty {
            try c.encode(qualityFlags, forKey: .qualityFlags)
        }
        try c.encodeIfPresent(words, forKey: .words)
        try c.encodeIfPresent(speaker, forKey: .speaker)
    }
}

public struct OpenAITranscriptionMeta: Codable, Sendable, Equatable {
    public struct VAD: Codable, Sendable, Equatable {
        public var engine: String
        public var threshold: Double
        public var minSilenceMs: Int
        public var speechPadMs: Int
        public var maxGroupSec: Double
        public var speechGroups: Int
        public var speechRatio: Double?
        public var discardedHallucinationSegments: Int

        private enum CodingKeys: String, CodingKey {
            case engine
            case threshold
            case minSilenceMs = "min_silence_ms"
            case speechPadMs = "speech_pad_ms"
            case maxGroupSec = "max_group_sec"
            case speechGroups = "speech_groups"
            case speechRatio = "speech_ratio"
            case discardedHallucinationSegments = "discarded_hallucination_segments"
        }

        public init(
            engine: String = "none",
            threshold: Double = 0.0,
            minSilenceMs: Int = 0,
            speechPadMs: Int = 0,
            maxGroupSec: Double = 30.0,
            speechGroups: Int = 0,
            speechRatio: Double? = nil,
            discardedHallucinationSegments: Int = 0
        ) {
            self.engine = engine
            self.threshold = threshold
            self.minSilenceMs = minSilenceMs
            self.speechPadMs = speechPadMs
            self.maxGroupSec = maxGroupSec
            self.speechGroups = speechGroups
            self.speechRatio = speechRatio.flatMap { $0.isFinite ? $0 : nil }
            self.discardedHallucinationSegments = discardedHallucinationSegments
        }

        public func encode(to encoder: Swift.Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(engine, forKey: .engine)
            try c.encode(threshold, forKey: .threshold)
            try c.encode(minSilenceMs, forKey: .minSilenceMs)
            try c.encode(speechPadMs, forKey: .speechPadMs)
            try c.encode(maxGroupSec, forKey: .maxGroupSec)
            try c.encode(speechGroups, forKey: .speechGroups)
            try c.encode(speechRatio, forKey: .speechRatio)
            try c.encode(
                discardedHallucinationSegments, forKey: .discardedHallucinationSegments)
        }
    }

    public struct Model: Codable, Sendable, Equatable {
        public var modelId: String
        public var format: String
        public var precision: String
        public var weightsSha256: String?
        public var adapterId: String?
        public var sttBackend: String

        private enum CodingKeys: String, CodingKey {
            case modelId = "model_id"
            case format
            case precision
            case weightsSha256 = "weights_sha256"
            case adapterId = "adapter_id"
            case sttBackend = "stt_backend"
        }

        public init(
            modelId: String,
            format: String = "safetensors",
            precision: String = "fp16",
            weightsSha256: String? = nil,
            adapterId: String? = nil,
            sttBackend: String = "mlx_whisper_swift_server"
        ) {
            self.modelId = modelId
            self.format = format
            self.precision = precision
            self.weightsSha256 = weightsSha256
            self.adapterId = adapterId
            self.sttBackend = sttBackend
        }

        public func encode(to encoder: Swift.Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(modelId, forKey: .modelId)
            try c.encode(format, forKey: .format)
            try c.encode(precision, forKey: .precision)
            try c.encode(weightsSha256, forKey: .weightsSha256)
            try c.encode(adapterId, forKey: .adapterId)
            try c.encode(sttBackend, forKey: .sttBackend)
        }
    }

    public struct Formatting: Codable, Sendable, Equatable {
        public var lightPlusApplied: Bool
        public var lexiconDomain: String?
        public var lexiconRulesVersion: String?
        public var policy: String
        public var formatterBackend: String?
        public var deliveredRevision: String

        private enum CodingKeys: String, CodingKey {
            case lightPlusApplied = "light_plus_applied"
            case lexiconDomain = "lexicon_domain"
            case lexiconRulesVersion = "lexicon_rules_version"
            case policy
            case formatterBackend = "formatter_backend"
            case deliveredRevision = "delivered_revision"
        }

        public init(
            lightPlusApplied: Bool = false,
            lexiconDomain: String? = nil,
            lexiconRulesVersion: String? = nil,
            policy: String = "off",
            formatterBackend: String? = nil,
            deliveredRevision: String = "committed"
        ) {
            self.lightPlusApplied = lightPlusApplied
            self.lexiconDomain = lexiconDomain
            self.lexiconRulesVersion = lexiconRulesVersion
            self.policy = policy
            self.formatterBackend = formatterBackend
            self.deliveredRevision = deliveredRevision
        }

        public func encode(to encoder: Swift.Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(lightPlusApplied, forKey: .lightPlusApplied)
            try c.encode(lexiconDomain, forKey: .lexiconDomain)
            try c.encode(lexiconRulesVersion, forKey: .lexiconRulesVersion)
            try c.encode(policy, forKey: .policy)
            try c.encode(formatterBackend, forKey: .formatterBackend)
            try c.encode(deliveredRevision, forKey: .deliveredRevision)
        }
    }

    public struct TimingMs: Codable, Sendable, Equatable {
        public var decode: Int
        public var vad: Int
        public var infer: Int
        public var lightPlus: Int
        public var format: Int
        public var total: Int

        private enum CodingKeys: String, CodingKey {
            case decode
            case vad
            case infer
            case lightPlus = "light_plus"
            case format
            case total
        }

        public init(
            decode: Int,
            vad: Int = 0,
            infer: Int,
            lightPlus: Int = 0,
            format: Int = 0,
            total: Int
        ) {
            self.decode = decode
            self.vad = vad
            self.infer = infer
            self.lightPlus = lightPlus
            self.format = format
            self.total = total
        }
    }

    public var schema: String
    public var sessionId: String
    public var sampleRateHz: Int
    public var durationSec: Double
    public var language: String
    public var vad: VAD
    public var model: Model
    public var formatting: Formatting
    public var timingMs: TimingMs
    public var sealStatus: String

    private enum CodingKeys: String, CodingKey {
        case schema
        case sessionId = "session_id"
        case sampleRateHz = "sample_rate_hz"
        case durationSec = "duration_sec"
        case language
        case vad
        case model
        case formatting
        case timingMs = "timing_ms"
        case sealStatus = "seal_status"
    }

    public init(
        schema: String = "libraxis.stt-segment-seal.v1",
        sessionId: String,
        sampleRateHz: Int = 16_000,
        durationSec: Double,
        language: String,
        vad: VAD,
        model: Model,
        formatting: Formatting = .init(),
        timingMs: TimingMs,
        sealStatus: String
    ) {
        self.schema = schema
        self.sessionId = sessionId
        self.sampleRateHz = sampleRateHz
        self.durationSec = durationSec.isFinite ? durationSec : 0.0
        self.language = language
        self.vad = vad
        self.model = model
        self.formatting = formatting
        self.timingMs = timingMs
        self.sealStatus = sealStatus
    }
}

public struct OpenAITranscriptionUsage: Codable, Sendable, Equatable {
    public var elapsedSeconds: Double
    public var promptTokens: Int
    public var generationTokens: Int
    public var peakMemoryBytes: Int

    private enum CodingKeys: String, CodingKey {
        case elapsedSeconds = "elapsed_seconds"
        case promptTokens = "prompt_tokens"
        case generationTokens = "generation_tokens"
        case peakMemoryBytes = "peak_memory_bytes"
    }

    public init(
        elapsedSeconds: Double,
        promptTokens: Int,
        generationTokens: Int,
        peakMemoryBytes: Int
    ) {
        self.elapsedSeconds = elapsedSeconds
        self.promptTokens = promptTokens
        self.generationTokens = generationTokens
        self.peakMemoryBytes = peakMemoryBytes
    }
}

public struct OpenAITranscriptionDiarization: Codable, Sendable, Equatable {
    public struct Turn: Codable, Sendable, Equatable {
        public var speaker: String
        public var start: Double
        public var end: Double
    }

    public var engine: String
    public var turns: [Turn]
}

/// Body of a `response_format=json` transcription.
public struct OpenAITranscriptionJSONResponse: Codable, Sendable, Equatable {
    public var text: String
    public var speakers: [String]?
    public var diarization: OpenAITranscriptionDiarization?

    public init(
        text: String,
        speakers: [String]? = nil,
        diarization: OpenAITranscriptionDiarization? = nil
    ) {
        self.text = text
        self.speakers = speakers
        self.diarization = diarization
    }
}

/// Body of a `response_format=verbose_json` transcription.
public struct OpenAITranscriptionVerboseResponse: Codable, Sendable, Equatable {
    public var task: String
    public var language: String
    public var duration: Double
    public var text: String
    public var segments: [OpenAITranscriptionSegment]
    public var words: [OpenAITranscriptionWord]?
    public var usage: OpenAITranscriptionUsage
    public var meta: OpenAITranscriptionMeta?
    public var speakers: [String]?
    public var diarization: OpenAITranscriptionDiarization?

    public init(
        task: String = "transcribe",
        language: String,
        duration: Double,
        text: String,
        segments: [OpenAITranscriptionSegment],
        words: [OpenAITranscriptionWord]? = nil,
        usage: OpenAITranscriptionUsage,
        meta: OpenAITranscriptionMeta? = nil,
        speakers: [String]? = nil,
        diarization: OpenAITranscriptionDiarization? = nil
    ) {
        self.task = task
        self.language = language
        self.duration = duration
        self.text = text
        self.segments = segments
        self.words = words
        self.usage = usage
        self.meta = meta
        self.speakers = speakers
        self.diarization = diarization
    }
}

/// A finished transcription, before it is rendered in the requested format.
public struct OpenAITranscriptionResponse: Sendable, Equatable {
    public var responseFormat: OpenAITranscriptionResponseFormat
    public var text: String
    public var language: String
    public var duration: Double
    public var segments: [OpenAITranscriptionSegment]
    public var words: [OpenAITranscriptionWord]?
    public var usage: OpenAITranscriptionUsage
    public var meta: OpenAITranscriptionMeta?
    public var speakers: [String]?
    public var diarization: OpenAITranscriptionDiarization?

    public init(
        responseFormat: OpenAITranscriptionResponseFormat,
        text: String,
        language: String,
        duration: Double,
        segments: [OpenAITranscriptionSegment],
        words: [OpenAITranscriptionWord]? = nil,
        usage: OpenAITranscriptionUsage,
        meta: OpenAITranscriptionMeta? = nil,
        speakers: [String]? = nil,
        diarization: OpenAITranscriptionDiarization? = nil
    ) {
        self.responseFormat = responseFormat
        self.text = text
        self.language = language
        self.duration = duration
        self.segments = segments
        self.words = words
        self.usage = usage
        self.meta = meta
        self.speakers = speakers
        self.diarization = diarization
    }

    public func jsonResponse() -> OpenAITranscriptionJSONResponse {
        .init(text: text, speakers: speakers, diarization: diarization)
    }

    public func verboseResponse() -> OpenAITranscriptionVerboseResponse {
        .init(
            language: language,
            duration: duration,
            text: text,
            segments: segments,
            words: words,
            usage: usage,
            meta: meta,
            speakers: speakers,
            diarization: diarization
        )
    }
}
