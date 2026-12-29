import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import Testing

@testable import MLXLMServer

struct TranscriptionEndpointTests {
    @Test("route manifest exposes transcription endpoints")
    func routeManifestExposesTranscriptionEndpoints() {
        let pairs = Set(MLXServerRoute.manifest.map { "\($0.method.rawValue) \($0.path)" })
        #expect(pairs.contains("POST /v1/audio/transcriptions"))
        #expect(pairs.contains("POST /audio/transcriptions"))
    }

    @Test("CLI parses --whisper-model and MLX_SERVER_WHISPER_MODEL")
    func cliParsesWhisperModelFlagAndEnvironment() throws {
        let fromEnv = try MLXServerCLI.parse(
            arguments: ["mlx-server", "--model", "demo/llm"],
            environment: ["MLX_SERVER_WHISPER_MODEL": "LibraxisAI/whisper-large-v3-turbo-mlx-q8"]
        )
        guard case .run(let envConfig) = fromEnv else {
            Issue.record("Expected .run configuration from environment")
            return
        }
        #expect(envConfig.whisperModel == "LibraxisAI/whisper-large-v3-turbo-mlx-q8")

        let fromFlag = try MLXServerCLI.parse(
            arguments: [
                "mlx-server", "--model", "demo/llm", "--whisper-model", "/tmp/whisper-local",
            ],
            environment: ["MLX_SERVER_WHISPER_MODEL": "ignored/env"]
        )
        guard case .run(let flagConfig) = fromFlag else {
            Issue.record("Expected .run configuration from flag")
            return
        }
        #expect(flagConfig.whisperModel == "/tmp/whisper-local")
    }

    @Test("diarized_json and diarize opt in to speaker attribution")
    func multipartParsesDiarizationRequests() throws {
        for (field, value) in [("response_format", "diarized_json"), ("diarize", "true")] {
            let req = try MultipartFormParser.transcriptionRequest(from: [
                .init(name: "file", filename: "clip.wav", contentType: nil, data: Data([1])),
                .init(name: field, filename: nil, contentType: nil, data: Data(value.utf8)),
            ])
            #expect(req.wantsDiarization)
        }
    }

    @Test("speaker timeline merges chunks, clips padding and preserves overlap")
    func speakerTimelineMergesChunksAndPreservesOverlap() {
        let timeline = SpeakerTimeline(
            turns: [
                .init(speaker: "speaker_1", start: 2, end: 7),
                .init(speaker: "speaker_0", start: -0.02, end: 2),
                .init(speaker: "speaker_0", start: 2, end: 3),
                .init(speaker: "speaker_0", start: 7, end: 9),
            ], duration: 6)

        #expect(timeline.speakers == ["speaker_0", "speaker_1"])
        #expect(
            timeline.diarization.turns == [
                .init(speaker: "speaker_0", start: 0, end: 3),
                .init(speaker: "speaker_1", start: 2, end: 6),
            ])
        #expect(timeline.speaker(start: 0, end: 1) == "speaker_0")
        #expect(timeline.speaker(start: 2.5, end: 4) == "speaker_1")
        #expect(timeline.speaker(start: 6, end: 7) == nil)
    }

    @Test("multipart parser handles binary file, audio alias, and prefers file over audio")
    func multipartParserHandlesFileAudioAliasAndBinaryBytes() throws {
        let boundary = "----x9busBoundary7MA4YWxkTrZu0gW"
        let rawAudio = Data([0x52, 0x49, 0x46, 0x46, 0xFF, 0xFE, 0x00, 0x80, 0x7F])
        let altAudio = Data([0x01, 0x02, 0x03])

        let bodyBoth = multipartBody(
            boundary: boundary,
            parts: [
                (name: "audio", filename: "alt.wav", contentType: "audio/wav", data: altAudio),
                (name: "file", filename: "clip.m4a", contentType: "audio/mp4", data: rawAudio),
                (name: "language", filename: nil, contentType: nil, data: Data("pl".utf8)),
                (
                    name: "response_format", filename: nil, contentType: nil,
                    data: Data("verbose_json".utf8)
                ),
                (
                    name: "prompt", filename: nil, contentType: nil,
                    data: Data("LibraxisAI x9bus".utf8)
                ),
                (name: "temperature", filename: nil, contentType: nil, data: Data("0.2".utf8)),
            ]
        )
        let parsed = try MultipartFormParser.parse(body: bodyBoth, boundary: boundary)
        let req = try MultipartFormParser.transcriptionRequest(from: parsed)
        #expect(req.fileData == rawAudio)
        #expect(req.filename == "clip.m4a")
        #expect(req.language == "pl")
        #expect(req.prompt == "LibraxisAI x9bus")
        #expect(req.responseFormat == .verboseJSON)
        #expect(abs(req.temperature - 0.2) < 1e-5)

        let bodyAudioOnly = multipartBody(
            boundary: boundary,
            parts: [
                (name: "audio", filename: "router.wav", contentType: "audio/wav", data: rawAudio),
                (
                    name: "timestamp_granularities[]", filename: nil, contentType: nil,
                    data: Data("segment".utf8)
                ),
                (
                    name: "timestamp_granularities[]", filename: nil, contentType: nil,
                    data: Data("word".utf8)
                ),
                (
                    name: "hotwords", filename: nil, contentType: nil,
                    data: Data("Vetmedin, x9bus".utf8)
                ),
            ]
        )
        let parsedAlias = try MultipartFormParser.parse(body: bodyAudioOnly, boundary: boundary)
        let reqAlias = try MultipartFormParser.transcriptionRequest(from: parsedAlias)
        #expect(reqAlias.fileData == rawAudio)
        #expect(reqAlias.filename == "router.wav")
        #expect(reqAlias.responseFormat == .json)
        #expect(reqAlias.timestampGranularities == ["segment", "word"])
        #expect(reqAlias.hotwords == ["Vetmedin", "x9bus"])

        let badGranularity = multipartBody(
            boundary: boundary,
            parts: [
                (name: "file", filename: "a.wav", contentType: "audio/wav", data: rawAudio),
                (
                    name: "timestamp_granularities[]", filename: nil, contentType: nil,
                    data: Data("phoneme".utf8)
                ),
            ]
        )
        let parsedBad = try MultipartFormParser.parse(body: badGranularity, boundary: boundary)
        #expect(throws: MultipartFormError.self) {
            try MultipartFormParser.transcriptionRequest(from: parsedBad)
        }
    }

    @Test("POST /v1/audio/transcriptions returns 501 when whisper model is not configured")
    func unconfiguredWhisperReturnsNotImplemented() async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: StubChatEngine()),
            host: "127.0.0.1",
            port: 0
        )
        let boundary = "----unconfiguredBoundary"
        let body = multipartBody(
            boundary: boundary,
            parts: [
                (
                    name: "file", filename: "a.wav", contentType: "audio/wav",
                    data: Data([0x01, 0x02])
                )
            ]
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/audio/transcriptions",
                method: .post,
                headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                body: ByteBuffer(data: body)
            ) { response in
                #expect(response.status == .notImplemented)
                let error = try JSONDecoder().decode(
                    OpenAIErrorResponse.self, from: Data(buffer: response.body))
                #expect(error.error.type == "unsupported_endpoint")
                #expect(error.error.code == "transcriptions_not_configured")
            }
        }
    }

    @Test("POST /v1/audio/transcriptions serves json, verbose_json, text, and lists whisper model")
    func configuredWhisperServesAllResponseFormats() async throws {
        let whisper = StubWhisperEngine(modelID: "LibraxisAI/whisper-large-v3-turbo-mlx-q8")
        let service = MLXOpenAIService(engine: StubChatEngine(), whisperEngine: whisper)
        let app = MLXServerApplication.buildApplication(
            service: service, host: "127.0.0.1", port: 0)
        let boundary = "----whisperTestBoundary"
        let wavBytes = Data([0x52, 0x49, 0x46, 0x46, 0x00, 0x01, 0x02, 0x03])

        try await app.test(.router) { client in
            // GET /v1/models lists whisper model
            try await client.execute(uri: "/v1/models", method: .get) { response in
                #expect(response.status == .ok)
                let models = try JSONDecoder().decode(
                    OpenAIModelListResponse.self, from: Data(buffer: response.body))
                #expect(
                    models.data.contains { $0.id == "LibraxisAI/whisper-large-v3-turbo-mlx-q8" })
            }

            // json (default) with "whisper-1" alias
            let jsonBody = multipartBody(
                boundary: boundary,
                parts: [
                    (name: "file", filename: "take.wav", contentType: "audio/wav", data: wavBytes),
                    (name: "model", filename: nil, contentType: nil, data: Data("whisper-1".utf8)),
                    (name: "language", filename: nil, contentType: nil, data: Data("pl".utf8)),
                ]
            )
            try await client.execute(
                uri: "/v1/audio/transcriptions",
                method: .post,
                headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                body: ByteBuffer(data: jsonBody)
            ) { response in
                #expect(response.status == .ok)
                let payload = try JSONDecoder().decode(
                    OpenAITranscriptionJSONResponse.self, from: Data(buffer: response.body))
                #expect(payload.text == "Cześć Maciej, testujemy Swift Whisper.")
            }

            // verbose_json via /audio/transcriptions using "audio" alias
            let verboseBody = multipartBody(
                boundary: boundary,
                parts: [
                    (name: "audio", filename: "take.wav", contentType: "audio/wav", data: wavBytes),
                    (
                        name: "response_format", filename: nil, contentType: nil,
                        data: Data("verbose_json".utf8)
                    ),
                ]
            )
            try await client.execute(
                uri: "/audio/transcriptions",
                method: .post,
                headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                body: ByteBuffer(data: verboseBody)
            ) { response in
                #expect(response.status == .ok)
                let raw = Data(buffer: response.body)
                let payload = try JSONDecoder().decode(
                    OpenAITranscriptionVerboseResponse.self, from: raw)
                #expect(payload.task == "transcribe")
                #expect(payload.language == "pl")
                #expect(payload.duration == 4.25)
                #expect(payload.segments.count == 1)
                #expect(payload.usage.elapsedSeconds == 0.21)
                #expect(payload.usage.promptTokens == 4)
                #expect(payload.usage.generationTokens == 12)
                #expect(payload.usage.peakMemoryBytes == 900_000_000)
                let rawText = String(decoding: raw, as: UTF8.self)
                #expect(rawText.contains("elapsed_seconds"))
                #expect(rawText.contains("peak_memory_bytes"))
                #expect(payload.meta?.schema == "libraxis.stt-segment-seal.v1")
                #expect(payload.meta?.model.sttBackend == "mlx_whisper_swift_server")
                #expect(payload.segments[0].avgLogprob == -0.24)
                #expect(payload.segments[0].words?.first?.timingSource == "dtw")
            }

            // text format
            let textBody = multipartBody(
                boundary: boundary,
                parts: [
                    (name: "file", filename: "take.wav", contentType: "audio/wav", data: wavBytes),
                    (
                        name: "response_format", filename: nil, contentType: nil,
                        data: Data("text".utf8)
                    ),
                ]
            )
            try await client.execute(
                uri: "/v1/audio/transcriptions",
                method: .post,
                headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                body: ByteBuffer(data: textBody)
            ) { response in
                #expect(response.status == .ok)
                #expect(String(buffer: response.body) == "Cześć Maciej, testujemy Swift Whisper.")
            }

            // missing file returns 400
            let missingFileBody = multipartBody(
                boundary: boundary,
                parts: [(name: "language", filename: nil, contentType: nil, data: Data("pl".utf8))]
            )
            try await client.execute(
                uri: "/v1/audio/transcriptions",
                method: .post,
                headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                body: ByteBuffer(data: missingFileBody)
            ) { response in
                #expect(response.status == .badRequest)
            }
        }
    }

    @Test(
        "whisper-only service serves transcriptions and /v1/models and returns 501 for chat/responses"
    )
    func whisperOnlyServiceServesTranscriptionsAndRejectsGeneration() async throws {
        let whisper = StubWhisperEngine(modelID: "LibraxisAI/whisper-large-v3-mlx-q8")
        let service = MLXOpenAIService(engine: nil, whisperEngine: whisper)
        let app = MLXServerApplication.buildApplication(
            service: service, host: "127.0.0.1", port: 0)
        let boundary = "----whisperOnlyBoundary"
        let wavBytes = Data([0x52, 0x49, 0x46, 0x46, 0x00, 0x01, 0x02, 0x03])

        try await app.test(.router) { client in
            try await client.execute(uri: "/health", method: .get) { response in
                #expect(response.status == .ok)
            }

            try await client.execute(uri: "/v1/models", method: .get) { response in
                #expect(response.status == .ok)
                let models = try JSONDecoder().decode(
                    OpenAIModelListResponse.self, from: Data(buffer: response.body))
                #expect(models.data.map(\.id) == ["LibraxisAI/whisper-large-v3-mlx-q8"])
            }

            let verboseBody = multipartBody(
                boundary: boundary,
                parts: [
                    (name: "file", filename: "clip.wav", contentType: "audio/wav", data: wavBytes),
                    (
                        name: "response_format", filename: nil, contentType: nil,
                        data: Data("verbose_json".utf8)
                    ),
                    (
                        name: "timestamp_granularities[]", filename: nil, contentType: nil,
                        data: Data("word".utf8)
                    ),
                ]
            )
            try await client.execute(
                uri: "/v1/audio/transcriptions",
                method: .post,
                headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                body: ByteBuffer(data: verboseBody)
            ) { response in
                #expect(response.status == .ok)
                let raw = Data(buffer: response.body)
                let payload = try JSONDecoder().decode(
                    OpenAITranscriptionVerboseResponse.self, from: raw)
                #expect(payload.meta?.schema == "libraxis.stt-segment-seal.v1")
                #expect(payload.meta?.model.modelId == "LibraxisAI/whisper-large-v3-mlx-q8")
                #expect(payload.meta?.model.precision == "q8")
                #expect(payload.meta?.model.weightsSha256 == "deadbeef")
                #expect(payload.words?.first?.timingSource == "dtw")
            }

            let chatBody = Data(
                #"{"model":"LibraxisAI/whisper-large-v3-mlx-q8","messages":[{"role":"user","content":"hi"}]}"#
                    .utf8)
            try await client.execute(
                uri: "/v1/chat/completions",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(data: chatBody)
            ) { response in
                #expect(response.status == .notImplemented)
                let err = try JSONDecoder().decode(
                    OpenAIErrorResponse.self, from: Data(buffer: response.body))
                #expect(err.error.code == "generation_not_configured")
            }

            let respBody = Data(
                #"{"model":"LibraxisAI/whisper-large-v3-mlx-q8","input":"hi"}"#.utf8)
            try await client.execute(
                uri: "/v1/responses",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(data: respBody)
            ) { response in
                #expect(response.status == .notImplemented)
                let err = try JSONDecoder().decode(
                    OpenAIErrorResponse.self, from: Data(buffer: response.body))
                #expect(err.error.code == "generation_not_configured")
            }
        }
    }

    @Test("MLXWhisperContainerEngine decodes audio in memory without creating mlx-whisper temp files")
    func serverEngineDecodesInMemoryAndMapsErrors() throws {
        let before = Set(
            (try? FileManager.default.contentsOfDirectory(
                atPath: FileManager.default.temporaryDirectory.path)) ?? []
        ).filter { $0.hasPrefix("mlx-whisper-") }

        // Minimal 0.1 s 16 kHz mono 16-bit PCM WAV generated in memory.
        let sampleCount = 1_600
        var wav = Data()
        let dataBytes = sampleCount * 2
        wav.append(Data("RIFF".utf8))
        var u32 = UInt32(36 + dataBytes).littleEndian
        withUnsafeBytes(of: &u32) { wav.append(contentsOf: $0) }
        wav.append(Data("WAVEfmt ".utf8))
        var fmtLen = UInt32(16).littleEndian
        withUnsafeBytes(of: &fmtLen) { wav.append(contentsOf: $0) }
        var u16 = UInt16(1).littleEndian
        withUnsafeBytes(of: &u16) { wav.append(contentsOf: $0) }  // PCM
        withUnsafeBytes(of: &u16) { wav.append(contentsOf: $0) }  // mono
        var sr = UInt32(16_000).littleEndian
        withUnsafeBytes(of: &sr) { wav.append(contentsOf: $0) }
        var byteRate = UInt32(32_000).littleEndian
        withUnsafeBytes(of: &byteRate) { wav.append(contentsOf: $0) }
        var align = UInt16(2).littleEndian
        withUnsafeBytes(of: &align) { wav.append(contentsOf: $0) }
        var bits = UInt16(16).littleEndian
        withUnsafeBytes(of: &bits) { wav.append(contentsOf: $0) }
        wav.append(Data("data".utf8))
        var dSize = UInt32(dataBytes).littleEndian
        withUnsafeBytes(of: &dSize) { wav.append(contentsOf: $0) }
        for i in 0 ..< sampleCount {
            let s = sin(2.0 * .pi * 440.0 * Double(i) / 16_000.0)
            var v = Int16((0.4 * s * Double(Int16.max)).rounded()).littleEndian
            withUnsafeBytes(of: &v) { wav.append(contentsOf: $0) }
        }

        let validReq = OpenAITranscriptionRequest(
            fileData: wav, filename: "clinical.wav", responseFormat: .json)
        let pcm = try MLXWhisperContainerEngine.decodeAudio(for: validReq)
        #expect(pcm.count == sampleCount)

        let badReq = OpenAITranscriptionRequest(
            fileData: Data("corrupt bytes".utf8), filename: "clinical.wav", responseFormat: .json)
        #expect(throws: MLXWhisperServerEngineError.undecodableAudio) {
            _ = try MLXWhisperContainerEngine.decodeAudio(for: badReq)
        }

        let emptyReq = OpenAITranscriptionRequest(
            fileData: Data(), filename: "clinical.m4a", responseFormat: .json)
        #expect(throws: MLXWhisperServerEngineError.undecodableAudio) {
            _ = try MLXWhisperContainerEngine.decodeAudio(for: emptyReq)
        }

        let after = Set(
            (try? FileManager.default.contentsOfDirectory(
                atPath: FileManager.default.temporaryDirectory.path)) ?? []
        ).filter { $0.hasPrefix("mlx-whisper-") }
        #expect(after == before, "mlx-whisper temp files created: \(after.subtracting(before))")
    }

    @Test("MLXWhisperContainerEngine resolves MLX_WHISPER_HOTWORD_BOOST safely")
    func serverEngineResolvesHotwordBoostFromEnvironment() {
        #expect(MLXWhisperContainerEngine.resolvedHotwordBoost(environment: [:]) == 1.5)
        #expect(
            MLXWhisperContainerEngine.resolvedHotwordBoost(
                environment: ["MLX_WHISPER_HOTWORD_BOOST": " 2.75 "]
            ) == 2.75
        )
        for invalid in ["", "   ", "0", "-1.5", "nan", "inf", "-inf", "abc"] {
            #expect(
                MLXWhisperContainerEngine.resolvedHotwordBoost(
                    environment: ["MLX_WHISPER_HOTWORD_BOOST": invalid]
                ) == 1.5
            )
        }
    }

    @Test("GET /props reports transcription_audio_storage as memory")
    func propsReportsInMemoryAudioStorage() async throws {
        let whisper = StubWhisperEngine(modelID: "LibraxisAI/whisper-large-v3-mlx-q8")
        let service = MLXOpenAIService(engine: nil, whisperEngine: whisper)
        let app = MLXServerApplication.buildApplication(
            service: service, host: "127.0.0.1", port: 0)

        try await app.test(.router) { client in
            try await client.execute(uri: "/props", method: .get) { response in
                #expect(response.status == .ok)
                let props = try JSONDecoder().decode(
                    ServerPropsResponse.self, from: Data(buffer: response.body))
                #expect(props.transcriptionAudioStorage == "memory")
            }
        }
    }

    @Test("POST /v1/audio/transcriptions dispatches concurrent requests without serialization")
    func transcriptionRouteAllowsConcurrentRequests() async throws {
        let barrier = ConcurrentArrivalBarrier(target: 3)
        let whisper = BarrierWhisperEngine(
            modelID: "LibraxisAI/whisper-large-v3-mlx-q8",
            barrier: barrier
        )
        let service = MLXOpenAIService(engine: nil, whisperEngine: whisper)
        let app = MLXServerApplication.buildApplication(
            service: service, host: "127.0.0.1", port: 0)
        let boundary = "----concurrentBoundary"
        let wavBytes = Data([0x52, 0x49, 0x46, 0x46, 0x00, 0x01, 0x02, 0x03])

        try await app.test(.router) { client in
            try await withThrowingTaskGroup(of: String.self) { group in
                for lang in ["pl", "en", "de"] {
                    let body = multipartBody(
                        boundary: boundary,
                        parts: [
                            (
                                name: "file", filename: "\(lang).wav", contentType: "audio/wav",
                                data: wavBytes
                            ),
                            (name: "language", filename: nil, contentType: nil, data: Data(lang.utf8)),
                        ]
                    )
                    group.addTask {
                        try await client.execute(
                            uri: "/v1/audio/transcriptions",
                            method: .post,
                            headers: [.contentType: "multipart/form-data; boundary=\(boundary)"],
                            body: ByteBuffer(data: body)
                        ) { response in
                            #expect(response.status == .ok)
                            let payload = try JSONDecoder().decode(
                                OpenAITranscriptionJSONResponse.self,
                                from: Data(buffer: response.body))
                            return payload.text
                        }
                    }
                }
                var texts: Set<String> = []
                for try await text in group {
                    texts.insert(text)
                }
                #expect(texts == ["lang=pl", "lang=en", "lang=de"])
            }
        }
        #expect(await barrier.peakInFlight == 3)
    }
}

private actor ConcurrentArrivalBarrier {
    private let target: Int
    private var arrived = 0
    private(set) var peakInFlight = 0
    private var waiters: [CheckedContinuation<Void, Never>] = []

    init(target: Int) {
        self.target = target
    }

    func waitForAll() async {
        arrived += 1
        if arrived > peakInFlight {
            peakInFlight = arrived
        }
        if arrived >= target {
            let pending = waiters
            waiters.removeAll()
            for waiter in pending {
                waiter.resume()
            }
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }
}

private struct BarrierWhisperEngine: MLXWhisperServerEngine {
    let modelID: String
    let barrier: ConcurrentArrivalBarrier

    func availableModels() async throws -> [MLXServerModel] {
        [MLXServerModel(id: modelID)]
    }

    func createTranscription(
        request: OpenAITranscriptionRequest
    ) async throws -> OpenAITranscriptionResponse {
        await barrier.waitForAll()
        let lang = request.language ?? "unknown"
        return OpenAITranscriptionResponse(
            responseFormat: request.responseFormat,
            text: "lang=\(lang)",
            language: lang,
            duration: 1.0,
            segments: [],
            usage: .init(
                elapsedSeconds: 0.01, promptTokens: 1, generationTokens: 1, peakMemoryBytes: 0)
        )
    }
}

private func multipartBody(
    boundary: String,
    parts: [(name: String, filename: String?, contentType: String?, data: Data)]
) -> Data {
    var body = Data()
    for part in parts {
        body.append(Data("--\(boundary)\r\n".utf8))
        if let filename = part.filename {
            body.append(
                Data(
                    "Content-Disposition: form-data; name=\"\(part.name)\"; filename=\"\(filename)\"\r\n"
                        .utf8))
        } else {
            body.append(Data("Content-Disposition: form-data; name=\"\(part.name)\"\r\n".utf8))
        }
        if let contentType = part.contentType {
            body.append(Data("Content-Type: \(contentType)\r\n".utf8))
        }
        body.append(Data("\r\n".utf8))
        body.append(part.data)
        body.append(Data("\r\n".utf8))
    }
    body.append(Data("--\(boundary)--\r\n".utf8))
    return body
}

private actor StubChatEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] {
        [MLXServerModel(id: "stub/llm")]
    }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(.content("ok"))
            continuation.finish()
        }
    }

    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        TokenizeResponse(tokens: [])
    }

    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        DetokenizeResponse(text: "")
    }

    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        TokenizeResponse(tokens: [])
    }
}

private actor StubWhisperEngine: MLXWhisperServerEngine {
    let modelID: String

    init(modelID: String) {
        self.modelID = modelID
    }

    func availableModels() async throws -> [MLXServerModel] {
        [MLXServerModel(id: modelID)]
    }

    func createTranscription(
        request: OpenAITranscriptionRequest
    ) async throws -> OpenAITranscriptionResponse {
        let word = OpenAITranscriptionWord(
            word: "Cześć",
            start: 0.0,
            end: 0.85,
            startMs: 0,
            endMs: 850,
            probability: 0.96,
            timingSource: "dtw"
        )
        return OpenAITranscriptionResponse(
            responseFormat: request.responseFormat,
            text: "Cześć Maciej, testujemy Swift Whisper.",
            language: request.language ?? "pl",
            duration: 4.25,
            segments: [
                OpenAITranscriptionSegment(
                    id: 0,
                    start: 0.0,
                    end: 4.25,
                    text: "Cześć Maciej, testujemy Swift Whisper.",
                    startMs: 0,
                    endMs: 4250,
                    vadGroupId: 0,
                    noSpeechProb: 0.01,
                    avgLogprob: -0.24,
                    compressionRatio: 1.18,
                    temperature: 0.0,
                    qualityFlags: nil,
                    words: [word]
                )
            ],
            words: [word],
            usage: OpenAITranscriptionUsage(
                elapsedSeconds: 0.21,
                promptTokens: 4,
                generationTokens: 12,
                peakMemoryBytes: 900_000_000
            ),
            meta: OpenAITranscriptionMeta(
                sessionId: "test-session",
                durationSec: 4.25,
                language: request.language ?? "pl",
                vad: .init(speechGroups: 1),
                model: .init(
                    modelId: modelID,
                    format: "safetensors",
                    precision: "q8",
                    weightsSha256: "deadbeef",
                    adapterId: nil,
                    sttBackend: "mlx_whisper_swift_server"
                ),
                timingMs: .init(decode: 12, infer: 210, total: 222),
                sealStatus: "direct"
            )
        )
    }
}
