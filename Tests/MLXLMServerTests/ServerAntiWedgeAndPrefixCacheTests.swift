import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLMCommon
import Testing

@testable import MLXLMServer

@Suite("Band 2 server error contract, anti-wedge guard, and additive prefix cache")
struct ServerAntiWedgeAndPrefixCacheTests {
    @Test("GET /v1/responses/{unknown} returns 404 response_not_found instead of 500")
    func unknownResponseIDReturns404() async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: ImmediateStubEngine()),
            host: "127.0.0.1",
            port: 0
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/responses/resp_does_not_exist",
                method: .get
            ) { response in
                #expect(response.status == .notFound)
                let decoded = try JSONDecoder().decode(
                    OpenAIErrorResponse.self,
                    from: Data(buffer: response.body)
                )
                #expect(decoded.error.type == "invalid_request_error")
                #expect(decoded.error.code == "response_not_found")
            }
        }
    }

    @Test("chat response_format cut-off maps to 422 response_format_cut_off_by_max_tokens")
    func chatResponseFormatCutoffMapsTo422() async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: TruncatedJSONStubEngine()),
            host: "127.0.0.1",
            port: 0
        )
        let body = #"""
            {
              "model": "stub",
              "messages": [{"role": "user", "content": "json"}],
              "response_format": {"type": "json_object"},
              "max_tokens": 8
            }
            """#
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/chat/completions",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: body)
            ) { response in
                #expect(response.status.code == 422)
                let decoded = try JSONDecoder().decode(
                    OpenAIErrorResponse.self,
                    from: Data(buffer: response.body)
                )
                #expect(decoded.error.type == "invalid_request_error")
                #expect(decoded.error.code == "response_format_cut_off_by_max_tokens")
            }
        }
    }

    @Test("omitted max_tokens resolves to finite cap and chat_template_kwargs.enable_thinking=false suppresses reasoning")
    func omittedMaxTokensAndChatTemplateKwargs() throws {
        let raw = #"""
            {
              "model": "qwen4",
              "messages": [{"role": "user", "content": "ping"}],
              "reasoning": {"effort": "high"},
              "chat_template_kwargs": {"enable_thinking": false, "ignored_var": "safe"}
            }
            """#
        let req = try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: Data(raw.utf8))
        #expect(req.generationParameters.maxTokens != nil)
        #expect((req.generationParameters.maxTokens ?? 0) > 0)
        #expect(req.chatTemplateKwargs?.enableThinking == false)
        #expect(try MLXModelContainerEngine.effectiveReasoningEffort(for: req) == "none")

        let respRaw = #"""
            {
              "model": "qwen4",
              "input": "ping",
              "reasoning": {"effort": "medium"},
              "chat_template_kwargs": {"enable_thinking": false}
            }
            """#
        let respReq = try JSONDecoder().decode(
            OpenAIResponseRequest.self,
            from: Data(respRaw.utf8)
        )
        #expect(respReq.chatCompletionRequest.chatTemplateKwargs?.enableThinking == false)
        #expect(
            try MLXModelContainerEngine.effectiveReasoningEffort(
                for: respReq.chatCompletionRequest
            ) == "none"
        )
    }

    @Test("prefixCachePartition preserves 28 GiB resident floor under 16 GiB additive override")
    func additivePrefixCachePartition() throws {
        let giB = 1 << 30
        let total32GiB = 32 * giB

        let def = try MLXCBv2ServerEngine.prefixCachePartition(
            totalCapacity: total32GiB,
            enabled: true,
            environment: [:]
        )
        #expect(def.residentBytes == 28 * giB)
        #expect(def.prefixCacheBytes == 4 * giB)
        #expect(def.source == "default")

        let override16GiB = try MLXCBv2ServerEngine.prefixCachePartition(
            totalCapacity: total32GiB,
            enabled: true,
            environment: ["MLX_SERVER_PREFIX_CACHE_MB": "16384"]
        )
        #expect(override16GiB.residentBytes == 28 * giB)
        #expect(override16GiB.prefixCacheBytes == 16 * giB)
        #expect(override16GiB.source == "env")

        #expect(throws: MLXCBv2ServerEngineError.self) {
            _ = try MLXCBv2ServerEngine.prefixCachePartition(
                totalCapacity: total32GiB,
                enabled: true,
                environment: ["MLX_SERVER_PREFIX_CACHE_MB": "0"]
            )
        }
        #expect(throws: MLXCBv2ServerEngineError.self) {
            _ = try MLXCBv2ServerEngine.prefixCachePartition(
                totalCapacity: total32GiB,
                enabled: true,
                environment: ["MLX_SERVER_PREFIX_CACHE_MB": "100000"]
            )
        }
    }
}

private final class ImmediateStubEngine: MLXServerEngine, Sendable {
    func loadedModels() async -> [String] { ["stub"] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerChatStreamEvent, Error>
    {
        AsyncThrowingStream { continuation in
            continuation.yield(.content("{\"ok\":true}"))
            continuation.yield(
                .info(
                    MLXServerGenerationInfo(
                        promptTokenCount: 4,
                        generationTokenCount: 3,
                        tokensPerSecond: 50,
                        stopReason: .stop
                    )
                )
            )
            continuation.finish()
        }
    }
    func streamTextCompletion(request: OpenAICompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerChatStreamEvent, Error>
    {
        try await streamChatCompletion(
            request: OpenAIChatCompletionRequest(
                model: request.model,
                messages: [OpenAIChatMessage(role: .user, content: .text(request.promptText))]
            )
        )
    }
}

private final class TruncatedJSONStubEngine: MLXServerEngine, Sendable {
    func loadedModels() async -> [String] { ["stub"] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerChatStreamEvent, Error>
    {
        AsyncThrowingStream { continuation in
            continuation.yield(.content("{\"incomplete\":"))
            continuation.yield(
                .info(
                    MLXServerGenerationInfo(
                        promptTokenCount: 4,
                        generationTokenCount: 8,
                        tokensPerSecond: 50,
                        stopReason: .maxTokens
                    )
                )
            )
            continuation.finish()
        }
    }
    func streamTextCompletion(request: OpenAICompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerChatStreamEvent, Error>
    {
        try await streamChatCompletion(
            request: OpenAIChatCompletionRequest(
                model: request.model,
                messages: [OpenAIChatMessage(role: .user, content: .text(request.promptText))]
            )
        )
    }
}
