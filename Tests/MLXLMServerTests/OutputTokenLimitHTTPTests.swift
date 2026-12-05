import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import NIOEmbedded
import Testing

@testable import MLXLMServer

struct OutputTokenLimitHTTPTests {
    @Test(arguments: ["/v1/responses", "/v1/chat/completions"])
    func acceptsLargeJSON(path: String) async throws {
        let engine = TokenLimitFixtureEngine()
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: engine), host: "127.0.0.1", port: 0)
        let input = String(repeating: "a", count: 3 * 1024 * 1024)
        let body =
            path == "/v1/responses"
            ? #"{"model":"fixture","input":"\#(input)"}"#
            : #"{"model":"fixture","messages":[{"role":"user","content":"\#(input)"}]}"#
        try await app.test(.router) { client in
            try await client.execute(
                uri: path, method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: body)
            ) { response in
                #expect(response.status == .ok)
            }
        }
        #expect(await engine.seen == [nil])
    }

    @Test(arguments: [
        "/v1/responses", "/responses",
        "/v1/chat/completions", "/chat/completions", "/v1/chat/completions/batch",
        "/v1/completions", "/completions", "/completion",
        "/tokenize", "/detokenize", "/apply-template",
        "/v1/embeddings", "/embeddings", "/embedding",
    ])
    func rejectsOversizeDeclaredJSON(path: String) async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: TokenLimitFixtureEngine()), host: "127.0.0.1", port: 0
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: path, method: .post,
                headers: [
                    .contentType: "application/json",
                    .contentLength: String(64 * 1024 * 1024 + 1),
                ]
            ) { response in
                #expect(response.status == .contentTooLarge)
                try expectJSONSizeError(
                    headers: response.headers, body: Data(buffer: response.body))
            }
        }
    }

    @Test(arguments: ["/v1/responses", "/v1/chat/completions"])
    func rejectsOversizeStreamedJSON(path: String) async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: TokenLimitFixtureEngine()), host: "127.0.0.1", port: 0
        )
        let padding = ByteBuffer(repeating: 0x20, count: 1024 * 1024)
        let chunks = AsyncStream<ByteBuffer> { continuation in
            for _ in 0 ..< 64 { continuation.yield(padding) }
            continuation.yield(ByteBuffer(string: "{}"))
            continuation.finish()
        }
        let request = Request(
            head: .init(
                method: .post, scheme: "http", authority: "localhost", path: path,
                headerFields: [.contentType: "application/json", .transferEncoding: "chunked"]),
            body: .init(asyncSequence: chunks))
        let context = BasicRequestContext(
            source: .init(channel: EmbeddedChannel(), logger: app.logger)
        )
        let response = try await app.responder.respond(to: request, context: context)
        #expect(response.status == .contentTooLarge)
        let collector = ResponseBodyCollector()
        try await response.body.write(collector)
        try expectJSONSizeError(headers: response.headers, body: await collector.data)
    }

    @Test(arguments: ["/v1/responses", "/v1/chat/completions"])
    func malformedJSONRemainsBadRequest(path: String) async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: TokenLimitFixtureEngine()), host: "127.0.0.1", port: 0
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: path, method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string: "{")
            ) { response in
                #expect(response.status == .badRequest)
                #expect(response.headers[.contentType]?.hasPrefix("application/json") == true)
                let payload = try JSONDecoder().decode(
                    [String: [String: String]].self, from: Data(buffer: response.body))
                #expect(payload["error"]?["message"]?.isEmpty == false)
            }
        }
    }

    @Test(arguments: [false, true])
    func negativeLimitsFailBeforeEngineOrStreamingHeaders(streaming: Bool) async throws {
        let engine = TokenLimitFixtureEngine()
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: engine), host: "127.0.0.1", port: 0)
        try await app.test(.router) { client in
            for value in [-1, Int.min] {
                for (path, fields) in [
                    ("/v1/chat/completions", #""messages":[{"role":"user","content":"hi"}],"max_tokens":\#(value)"#),
                    ("/v1/completions", #""prompt":"hi","max_tokens":\#(value)"#),
                    ("/v1/responses", #""input":"hi","max_output_tokens":\#(value)"#),
                ] {
                    let body = #"{"model":"fixture","stream":\#(streaming),\#(fields)}"#
                    try await client.execute(uri: path, method: .post,
                        headers: [.contentType: "application/json"], body: ByteBuffer(string: body)) { response in
                        #expect(response.status == .badRequest)
                        let text = String(buffer: response.body)
                        let error = try JSONDecoder().decode(OpenAIErrorResponse.self, from: Data(text.utf8))
                        #expect(error.error.type == "invalid_request_error")
                        #expect(error.error.message == "Output token limits must not be negative.")
                        #expect(!text.contains("data:"))
                    }
                }
            }
        }
        #expect(await engine.seen.isEmpty, "invalid budgets must not load or submit a model")
    }

    @Test func batchRejectsNegativeBeforeEngine() async throws {
        let engine = TokenLimitFixtureEngine()
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: engine), host: "127.0.0.1", port: 0)
        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/chat/completions/batch", method: .post,
                headers: [.contentType: "application/json"], body: ByteBuffer(string:
                    #"[{"model":"fixture","messages":[{"role":"user","content":"hi"}],"max_tokens":-1}]"#)) { response in
                #expect(response.status == .badRequest)
            }
        }
        #expect(await engine.seen.isEmpty)
    }

    @Test func zeroPositiveAndOmittedLimitsRemainUnchanged() async throws {
        let engine = TokenLimitFixtureEngine()
        let service = MLXOpenAIService(engine: engine)
        for limit: Int? in [nil, 0, 1] {
            var request = OpenAIChatCompletionRequest(model: "fixture",
                messages: [.init(role: .user, content: .text("hi"))], maxTokens: limit)
            _ = try await service.createChatCompletion(request: request)
            request.stream = true
            for try await _ in try await service.streamChatCompletionFrames(request: request) {}
        }
        #expect(await engine.seen == [nil, nil, 0, 0, 1, 1])
    }
}

private func expectJSONSizeError(headers: HTTPFields, body: Data) throws {
    #expect(headers[.contentType]?.hasPrefix("application/json") == true)
    let response = try JSONDecoder().decode(OpenAIErrorResponse.self, from: body)
    #expect(response.error.type == "invalid_request_error")
    #expect(response.error.message.contains("64 MiB"))
}

private actor ResponseBodyCollector: ResponseBodyWriter {
    private(set) var data = Data()

    func write(_ buffer: ByteBuffer) async throws {
        data.append(contentsOf: buffer.readableBytesView)
    }

    func finish(_ trailingHeaders: HTTPFields?) async throws {}
}

private actor TokenLimitFixtureEngine: MLXServerEngine {
    var seen: [Int?] = []
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "fixture")] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest)
        async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        seen.append(request.maxTokens)
        return AsyncThrowingStream { continuation in
            if request.maxTokens != 0 { continuation.yield(.content("ok")) }
            continuation.yield(.info(.init(promptTokens: 1,
                completionTokens: request.maxTokens == 0 ? 0 : 1,
                promptTime: 0.01, generationTime: 0.01,
                stopReason: request.maxTokens == 0 ? "length" : "stop")))
            continuation.finish()
        }
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse { .init(text: "ok") }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
}
