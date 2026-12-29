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
    case diarizationNotConfigured

    public var status: HTTPResponse.Status {
        switch self {
        case .undecodableAudio: .badRequest
        case .diarizationNotConfigured: .notImplemented
        }
    }

    public var errorDescription: String? {
        switch self {
        case .undecodableAudio:
            "The audio file could not be decoded. Send WAV, MP3, M4A, FLAC or CAF audio."
        case .diarizationNotConfigured:
            "Swift STT diarization requires a configured Sortformer model."
        }
    }

    public func response(from request: Request, context: some RequestContext) throws -> Response {
        var response = try context.responseEncoder.encode(
            OpenAIErrorResponse(
                message: localizedDescription,
                type: self == .undecodableAudio ? "invalid_request_error" : "unsupported_endpoint",
                code: self == .diarizationNotConfigured ? "diarization_not_configured" : nil
            ),
            from: request, context: context)
        response.status = status
        return response
    }
}

public struct MLXWhisperContainerEngine: MLXWhisperServerEngine {
    private let modelID: String
    private let engine: WhisperEngine
    private let diarizer: MLXSortformerDiarizer?

    public init(modelID: String, engine: WhisperEngine) {
        self.init(modelID: modelID, engine: engine, diarizer: nil)
    }

    init(modelID: String, engine: WhisperEngine, diarizer: MLXSortformerDiarizer?) {
        self.modelID = modelID
        self.engine = engine
        self.diarizer = diarizer
    }

    public func availableModels() async throws -> [MLXServerModel] {
        [.init(id: modelID)]
    }

    public func createTranscription(request: OpenAITranscriptionRequest) async throws
        -> OpenAITranscriptionResponse
    {
        let requestDiarizer: MLXSortformerDiarizer?
        if request.wantsDiarization {
            guard let diarizer else {
                throw MLXWhisperServerEngineError.diarizationNotConfigured
            }
            requestDiarizer = diarizer
        } else {
            requestDiarizer = nil
        }

        let totalClock = ContinuousClock()
        let totalStart = totalClock.now

        let decodeStart = totalClock.now
        let pcm = try Self.decodeAudio(for: request)
        let decodeMs = Self.milliseconds(totalClock.now - decodeStart)

        let alignWords = request.wantsDiarization || request.timestampGranularities.contains("word")
        let hotwordBoost = Self.resolvedHotwordBoost()
        let hotwords = request.hotwords.map { WhisperHotword(term: $0, boost: hotwordBoost) }
        let options = WhisperTranscriptionOptions(
            language: request.language,
            task: .transcribe,
            temperature: request.temperature,
            initialPrompt: request.prompt,
            alignWords: alignWords,
            hotwords: hotwords
        )

        let inferStart = totalClock.now
        let result = try await engine.transcribe(pcm16kMono: pcm, options: options)
        let inferMs = Self.milliseconds(totalClock.now - inferStart)
        let speakerTimeline = try await requestDiarizer?.diarize(pcm16kMono: pcm)

        let resolvedLanguage = result.detectedLanguage ?? request.language ?? ""
        let mappedSegments: [OpenAITranscriptionSegment] = result.segments.enumerated().map {
            index, segment in
            let startRounded = Self.roundSeconds(segment.start)
            let endRounded = Self.roundSeconds(segment.end)
            let segmentWords: [OpenAITranscriptionWord]? =
                alignWords
                ? (segment.words ?? []).map { word in
                    let wStart = Self.roundSeconds(word.start)
                    let wEnd = Self.roundSeconds(word.end)
                    return OpenAITranscriptionWord(
                        word: word.word,
                        start: wStart,
                        end: wEnd,
                        startMs: Self.millis(fromSeconds: word.start),
                        endMs: Self.millis(fromSeconds: word.end),
                        probability: word.probability,
                        timingSource: word.timingSource,
                        speaker: speakerTimeline?.speaker(start: wStart, end: wEnd)
                    )
                }
                : nil
            return OpenAITranscriptionSegment(
                id: index,
                start: startRounded,
                end: endRounded,
                text: segment.text,
                startMs: Self.millis(fromSeconds: segment.start),
                endMs: Self.millis(fromSeconds: segment.end),
                vadGroupId: segment.vadGroupId,
                noSpeechProb: segment.noSpeechProb,
                avgLogprob: segment.avgLogprob,
                compressionRatio: segment.compressionRatio,
                temperature: segment.temperature,
                qualityFlags: segment.qualityFlags.isEmpty ? nil : segment.qualityFlags,
                words: segmentWords,
                speaker: speakerTimeline?.speaker(start: startRounded, end: endRounded)
            )
        }

        let topLevelWords: [OpenAITranscriptionWord]?
        if alignWords {
            topLevelWords = mappedSegments.flatMap { $0.words ?? [] }
        } else {
            topLevelWords = nil
        }

        let metadata = engine.modelMetadata
        let sessionID = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let totalMs = max(decodeMs + inferMs, Self.milliseconds(totalClock.now - totalStart))
        let meta = OpenAITranscriptionMeta(
            sessionId: sessionID,
            sampleRateHz: WhisperAudioConfig.sampleRate,
            durationSec: Self.roundSeconds(result.durationSeconds),
            language: resolvedLanguage.isEmpty ? "unknown" : resolvedLanguage,
            vad: .init(
                engine: "none",
                threshold: 0.0,
                minSilenceMs: 0,
                speechPadMs: 0,
                maxGroupSec: 30.0,
                speechGroups: result.speechGroups,
                speechRatio: nil,
                discardedHallucinationSegments: result.discardedHallucinationSegments
            ),
            model: .init(
                modelId: modelID,
                format: metadata.format,
                precision: metadata.precision,
                weightsSha256: metadata.weightsSha256,
                adapterId: metadata.adapterId,
                sttBackend: "mlx_whisper_swift_server"
            ),
            formatting: .init(
                lightPlusApplied: false,
                lexiconDomain: nil,
                lexiconRulesVersion: nil,
                policy: "off",
                formatterBackend: nil,
                deliveredRevision: "committed"
            ),
            timingMs: .init(
                decode: decodeMs,
                vad: 0,
                infer: inferMs,
                lightPlus: 0,
                format: 0,
                total: totalMs
            ),
            sealStatus: result.text.isEmpty ? "no_speech" : "direct"
        )

        return .init(
            responseFormat: request.responseFormat,
            text: result.text,
            language: resolvedLanguage,
            duration: result.durationSeconds,
            segments: mappedSegments,
            words: topLevelWords,
            usage: .init(
                elapsedSeconds: result.elapsedSeconds,
                promptTokens: result.promptTokens,
                generationTokens: result.generationTokens,
                peakMemoryBytes: result.peakMemoryBytes
            ),
            meta: meta,
            speakers: speakerTimeline?.speakers,
            diarization: speakerTimeline?.diarization
        )
    }

    private static func roundSeconds(_ value: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return (max(0.0, value) * 1000.0).rounded() / 1000.0
    }

    private static func millis(fromSeconds value: Double) -> Int {
        guard value.isFinite else { return 0 }
        return max(0, Int((value * 1000.0).rounded()))
    }

    private static func milliseconds(_ duration: Duration) -> Int {
        let components = duration.components
        let secondsMs = components.seconds * 1_000
        let attosecondsMs = components.attoseconds / 1_000_000_000_000_000
        return Int(max(0, secondsMs + attosecondsMs))
    }

    static let defaultHotwordBoost: Float = 1.5

    /// Resolve `MLX_WHISPER_HOTWORD_BOOST` for server hotword requests, keeping `1.5` default.
    static func resolvedHotwordBoost(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Float {
        guard
            let raw = environment["MLX_WHISPER_HOTWORD_BOOST"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            let parsed = Float(raw),
            parsed.isFinite,
            parsed > 0
        else {
            return defaultHotwordBoost
        }
        return parsed
    }

    /// Reported by `/props`. `decodeAudio(for:)` must never stage an upload on disk.
    static let uploadStorage = "memory"

    /// Decode uploaded audio bytes purely in memory (zero temp files) and map
    /// decoder failures onto the stable `undecodableAudio` HTTP 400 error.
    static func decodeAudio(for request: OpenAITranscriptionRequest) throws -> [Float] {
        do {
            return try WhisperAudio.loadPCM16kMono(
                from: request.fileData,
                fileExtension: Self.fileExtension(for: request.filename)
            )
        } catch WhisperError.audioLoadFailed {
            throw MLXWhisperServerEngineError.undecodableAudio
        }
    }

    /// The upload's extension, reduced to at most 8 ASCII letters and digits.
    /// `wav` when the filename has none.
    static func fileExtension(for filename: String) -> String {
        let raw = URL(fileURLWithPath: filename).pathExtension.lowercased()
        let allowed = Set("abcdefghijklmnopqrstuvwxyz0123456789".unicodeScalars)
        let kept = String(
            String.UnicodeScalarView(raw.unicodeScalars.filter(allowed.contains).prefix(8)))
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
