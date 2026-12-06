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

    @Test("degenerate non-streaming repetition loop terminates cleanly with status incomplete")
    func repetitionLoopTerminatesWithoutWedging() async throws {
        let app = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: LoopingStubEngine()),
            host: "127.0.0.1",
            port: 0
        )
        let body = #"""
            {
              "model": "stub",
              "input": "describe gradient",
              "stream": false
            }
            """#
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/responses",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: body)
            ) { response in
                #expect(response.status == .ok)
                let payload = try #require(
                    try JSONSerialization.jsonObject(with: Data(buffer: response.body))
                        as? [String: Any]
                )
                #expect(payload["status"] as? String == "incomplete")
                let details = payload["incomplete_details"] as? [String: Any]
                #expect(details?["reason"] as? String == "max_output_tokens")
            }
        }
    }

    @Test("omitted max_tokens derives ceiling from model card without arbitrary static cap and chat_template_kwargs.enable_thinking=false suppresses reasoning")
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
        #expect(MLXLMServer.resolvedOutputTokenLimit(req.maxTokens, environment: [:]) == nil)
        let cardBound = req.generationParameters(
            defaults: nil,
            modelLimits: MLXModelCardLimits(contextWindow: 1_048_576),
            promptTokenCount: 16
        )
        #expect(cardBound.maxTokens == 1_048_560)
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

    @Test("local-path qwen3/deepseek_r1 checkpoints prime <think> from prompt tail without buffering until </think>")
    func localCheckpointQwen3PrimesReasoningImmediately() throws {
        let localConfig = ModelConfiguration(directory: URL(fileURLWithPath: "/tmp/qwen4-local"))
        #expect(localConfig.reasoningConfig == nil)

        let qwenConfig = try #require(
            MLXModelContainerEngine.taggedReasoningConfig(
                for: .qwen3, configuration: localConfig)
        )
        #expect(qwenConfig == QwenReasoningProtocol.tagged)
        #expect(
            MLXModelContainerEngine.taggedReasoningConfig(
                for: .deepseekR1, configuration: localConfig)?.startDelimiter == "<think>"
        )
        #expect(
            MLXModelContainerEngine.taggedReasoningConfig(
                for: .gemma4, configuration: localConfig) == nil
        )

        // Thinking ON: Qwen4 template appends `<think>\n` at prompt tail -> first chunk streams immediately as reasoning
        let primedOn = ReasoningEventEmitter.promptEndsInsideReasoning(
            renderedPromptTail: "<|im_start|>assistant\n<think>\n", config: qwenConfig)
        #expect(primedOn == true)
        var emitterOn = ReasoningEventEmitter(config: qwenConfig, primedInside: primedOn)
        #expect(
            emitterOn.process("Now I've got a good grasp")
                == [.reasoning("Now I've got a good grasp")]
        )
        #expect(
            emitterOn.process(" of the plan.</think>\n\nDone.")
                == [.reasoning(" of the plan."), .response("Done.")]
        )

        // Thinking OFF: Qwen4 template appends `<think>\n\n</think>\n\n` -> first chunk streams immediately as response
        let primedOff = ReasoningEventEmitter.promptEndsInsideReasoning(
            renderedPromptTail: "<|im_start|>assistant\n<think>\n\n</think>\n\n", config: qwenConfig)
        #expect(primedOff == false)
        var emitterOff = ReasoningEventEmitter(config: qwenConfig, primedInside: primedOff)
        #expect(emitterOff.process("Direct answer.") == [.response("Direct answer.")])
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

private struct ImmediateStubEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "stub")] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        AsyncThrowingStream { continuation in
            continuation.yield(.content("{\"ok\":true}"))
            continuation.yield(
                .info(
                    .init(
                        promptTokens: 4,
                        completionTokens: 3,
                        promptTime: 0.01,
                        generationTime: 0.01,
                        stopReason: "stop"
                    )
                )
            )
            continuation.finish()
        }
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse { .init(text: "ok") }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
}

private struct TruncatedJSONStubEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "stub")] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        AsyncThrowingStream { continuation in
            continuation.yield(.content("{\"incomplete\":"))
            continuation.yield(
                .info(
                    .init(
                        promptTokens: 4,
                        completionTokens: 8,
                        promptTime: 0.01,
                        generationTime: 0.01,
                        stopReason: "length"
                    )
                )
            )
            continuation.finish()
        }
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse { .init(text: "ok") }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
}

private struct LoopingStubEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "stub")] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        AsyncThrowingStream { continuation in
            let task = Task {
                for _ in 0 ..< 500 {
                    if Task.isCancelled { break }
                    continuation.yield(.content("Repeated gradient analysis line.\n"))
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse { .init(text: "ok") }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
}
