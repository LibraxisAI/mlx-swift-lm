import Foundation
import HuggingFace
import Hummingbird
import MLXHuggingFace
import MLXLMCommon
import MLXWhisper

public protocol MLXWhisperServerEngine: Sendable {
    func availableModels() async throws -> [MLXServerModel]
    func createTranscription(request: OpenAITranscriptionRequest) async throws
        -> OpenAITranscriptionResponse
}

public enum MLXWhisperServerEngineError: Error, LocalizedError, Equatable, HTTPResponseError {
    /// The uploaded bytes are not audio the decoder can read. Fixed text: it
    /// names no file path and no request content.
    case undecodableAudio

    public var status: HTTPResponse.Status { .badRequest }

    public var errorDescription: String? {
        "The audio file could not be decoded. Send WAV, MP3, M4A, FLAC or CAF audio."
    }

    public func response(from request: Request, context: some RequestContext) throws -> Response {
        var response = try context.responseEncoder.encode(
            OpenAIErrorResponse(message: localizedDescription, type: "invalid_request_error"),
            from: request, context: context)
        response.status = status
        return response
    }
}

public struct MLXWhisperContainerEngine: MLXWhisperServerEngine {
    private let modelID: String
    private let engine: WhisperEngine

    public init(modelID: String, engine: WhisperEngine) {
        self.modelID = modelID
        self.engine = engine
    }

    public func availableModels() async throws -> [MLXServerModel] {
        [.init(id: modelID)]
    }

    public func createTranscription(request: OpenAITranscriptionRequest) async throws
        -> OpenAITranscriptionResponse
    {
        // The decoder reads the container format from the file extension.
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlx-whisper-\(UUID().uuidString)")
            .appendingPathExtension(Self.fileExtension(for: request.filename))
        defer { try? FileManager.default.removeItem(at: tempURL) }
        try request.fileData.write(to: tempURL, options: .atomic)

        let options = WhisperTranscriptionOptions(
            language: request.language,
            task: .transcribe,
            temperature: request.temperature,
            initialPrompt: request.prompt
        )
        let result: WhisperTranscriptionResult
        do {
            result = try await engine.transcribe(audioURL: tempURL, options: options)
        } catch WhisperError.audioLoadFailed {
            throw MLXWhisperServerEngineError.undecodableAudio
        }

        return .init(
            responseFormat: request.responseFormat,
            text: result.text,
            language: result.detectedLanguage ?? request.language ?? "",
            duration: result.durationSeconds,
            segments: result.segments.enumerated().map { index, segment in
                .init(id: index, start: segment.start, end: segment.end, text: segment.text)
            },
            usage: .init(
                elapsedSeconds: result.elapsedSeconds,
                promptTokens: result.promptTokens,
                generationTokens: result.generationTokens,
                peakMemoryBytes: result.peakMemoryBytes
            )
        )
    }

    /// The upload's extension, reduced to at most 8 ASCII letters and digits.
    /// `wav` when the filename has none.
    static func fileExtension(for filename: String) -> String {
        let raw = URL(fileURLWithPath: filename).pathExtension.lowercased()
        let allowed = Set("abcdefghijklmnopqrstuvwxyz0123456789".unicodeScalars)
        let kept = String(String.UnicodeScalarView(raw.unicodeScalars.filter(allowed.contains).prefix(8)))
        return kept.isEmpty ? "wav" : kept
    }
}

public enum MLXServerWhisperLoader {
    /// Weights, configs, tokenizer, and the optional `mel_filters.npz`.
    static let downloadPatterns = ["*.safetensors", "*.json", "*.npz"]

    /// Loads a Whisper checkpoint from a local directory or a Hugging Face repo id.
    public static func load(configuration: ModelConfiguration) async throws -> WhisperEngine {
        let directory: URL
        switch configuration.id {
        case .directory(let url):
            directory = url
        case .id(let id, let revision):
            let downloader: any Downloader = #hubDownloader()
            directory = try await downloader.download(
                id: id,
                revision: revision,
                matching: downloadPatterns,
                useLatest: false,
                progressHandler: { _ in }
            )
        }
        return try WhisperEngine(weightsDirectory: directory)
    }
}
