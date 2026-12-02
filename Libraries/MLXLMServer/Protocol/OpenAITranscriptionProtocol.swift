import Foundation

/// The `response_format` values `POST /v1/audio/transcriptions` serves.
public enum OpenAITranscriptionResponseFormat: String, Codable, Sendable, Equatable {
    case json = "json"
    case verboseJSON = "verbose_json"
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

    public init(
        fileData: Data,
        filename: String = OpenAITranscriptionRequest.defaultFilename,
        model: String? = nil,
        language: String? = nil,
        prompt: String? = nil,
        responseFormat: OpenAITranscriptionResponseFormat = .json,
        temperature: Float = 0.0
    ) {
        self.fileData = fileData
        self.filename = filename
        self.model = model
        self.language = language
        self.prompt = prompt
        self.responseFormat = responseFormat
        self.temperature = temperature
    }
}

public struct OpenAITranscriptionSegment: Codable, Sendable, Equatable {
    public var id: Int
    public var start: Double
    public var end: Double
    public var text: String

    public init(id: Int, start: Double, end: Double, text: String) {
        self.id = id
        self.start = start
        self.end = end
        self.text = text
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

/// Body of a `response_format=json` transcription.
public struct OpenAITranscriptionJSONResponse: Codable, Sendable, Equatable {
    public var text: String

    public init(text: String) {
        self.text = text
    }
}

/// Body of a `response_format=verbose_json` transcription.
public struct OpenAITranscriptionVerboseResponse: Codable, Sendable, Equatable {
    public var task: String
    public var language: String
    public var duration: Double
    public var text: String
    public var segments: [OpenAITranscriptionSegment]
    public var usage: OpenAITranscriptionUsage

    public init(
        task: String = "transcribe",
        language: String,
        duration: Double,
        text: String,
        segments: [OpenAITranscriptionSegment],
        usage: OpenAITranscriptionUsage
    ) {
        self.task = task
        self.language = language
        self.duration = duration
        self.text = text
        self.segments = segments
        self.usage = usage
    }
}

/// A finished transcription, before it is rendered in the requested format.
public struct OpenAITranscriptionResponse: Sendable, Equatable {
    public var responseFormat: OpenAITranscriptionResponseFormat
    public var text: String
    public var language: String
    public var duration: Double
    public var segments: [OpenAITranscriptionSegment]
    public var usage: OpenAITranscriptionUsage

    public init(
        responseFormat: OpenAITranscriptionResponseFormat,
        text: String,
        language: String,
        duration: Double,
        segments: [OpenAITranscriptionSegment],
        usage: OpenAITranscriptionUsage
    ) {
        self.responseFormat = responseFormat
        self.text = text
        self.language = language
        self.duration = duration
        self.segments = segments
        self.usage = usage
    }

    public func jsonResponse() -> OpenAITranscriptionJSONResponse {
        .init(text: text)
    }

    public func verboseResponse() -> OpenAITranscriptionVerboseResponse {
        .init(
            language: language,
            duration: duration,
            text: text,
            segments: segments,
            usage: usage
        )
    }
}
