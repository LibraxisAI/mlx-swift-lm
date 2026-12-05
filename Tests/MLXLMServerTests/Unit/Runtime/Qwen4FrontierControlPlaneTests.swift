// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Hummingbird
import HummingbirdTesting
import Jinja
import NIOCore
import Testing

@testable import MLXLMCommon
@testable import MLXLMServer

extension UnitTests {
    struct Qwen4FrontierControlPlaneTests {
        @Test
        func cliParsesMTPModeMaxDraftAndQwen4BatchedQSA() throws {
            let parsed = try MLXServerCLI.parse(
                arguments: [
                    "--model", "qwen4-fixture",
                    "--batch-v2",
                    "--mtp-mode", "adaptive",
                    "--mtp-max-draft", "4",
                    "--qwen4-batched-qsa",
                ],
                environment: [:]
            )
            guard case .run(let config) = parsed else {
                Issue.record("Expected .run configuration")
                return
            }
            #expect(config.mtpMode == .adaptive)
            #expect(config.mtpMaxDraft == 4)
            #expect(config.qwen4BatchedQSA == true)

            let envParsed = try MLXServerCLI.parse(
                arguments: ["--model", "qwen4-fixture"],
                environment: [
                    "MLX_SERVER_MTP_MODE": "fixed:3",
                    "MLX_SERVER_MTP_MAX_DRAFT": "5",
                    "MLX_SERVER_QWEN4_BATCHED_QSA": "true",
                ]
            )
            guard case .run(let envConfig) = envParsed else {
                Issue.record("Expected .run configuration from env")
                return
            }
            #expect(envConfig.mtpMode == .fixed(3))
            #expect(envConfig.mtpMaxDraft == 5)
            #expect(envConfig.qwen4BatchedQSA == true)
        }

        @Test
        func cliRejectsInvalidMTPModeAndMaxDraft() {
            #expect(throws: MLXServerCLIError.self) {
                _ = try MLXServerCLI.parse(
                    arguments: ["--mtp-mode", "fixed:9"],
                    environment: [:]
                )
            }
            #expect(throws: MLXServerCLIError.self) {
                _ = try MLXServerCLI.parse(
                    arguments: ["--mtp-max-draft", "0"],
                    environment: [:]
                )
            }
        }

        @Test
        func serverMetricsAndPropsExportRuntimeTelemetryAndCapabilities() async throws {
            let caps = ServerEngineCapabilities(
                maxConcurrency: 4,
                mtpMode: "adaptive",
                mtpMaxDraft: 4,
                prefixCacheMode: "hybrid",
                qwen4BatchedQSA: true
            )
            let snap = CBv2RuntimeTelemetrySnapshot(
                mtpRounds: 12,
                mtpDraftedTokens: 36,
                mtpAcceptedTokens: 27,
                mtpSelectedDepth: 3,
                mtpDecodeRowBucket: 2,
                prefixCacheHits: 5,
                prefixCacheMisses: 2,
                prefixCacheSavedTokens: 4096,
                batchedQSACohortSteps: 8,
                activeDecodeRows: 2
            )
            let metrics = ServerMetrics(
                runtimeTelemetryProvider: { snap },
                engineCapabilities: caps
            )
            let prom = await metrics.prometheusText()
            #expect(prom.contains("mlx_server_mtp_rounds_total 12"))
            #expect(prom.contains("mlx_server_mtp_drafted_tokens_total 36"))
            #expect(prom.contains("mlx_server_mtp_accepted_tokens_total 27"))
            #expect(prom.contains("mlx_server_mtp_selected_depth 3"))
            #expect(prom.contains("mlx_server_prefix_cache_hits_total 5"))
            #expect(prom.contains("mlx_server_prefix_cache_misses_total 2"))
            #expect(prom.contains("mlx_server_prefix_cache_saved_tokens_total 4096"))

            let service = MLXOpenAIService(engine: StubServerEngine(), metrics: metrics)
            let app = MLXServerApplication.buildApplication(
                service: service,
                host: "127.0.0.1",
                port: 0
            )
            try await app.test(.router) { client in
                try await client.execute(uri: "/props", method: .get) { response in
                    #expect(response.status == .ok)
                    let raw = String(buffer: response.body)
                    #expect(raw.contains("\"max_concurrency\":4"))
                    #expect(raw.contains("\"mtp_mode\":\"adaptive\""))
                    #expect(raw.contains("\"qwen4_batched_qsa\":true"))
                }
            }
        }

        @Test
        func jinjaErrorMapsToBadRequestWithoutEchoingPrompt() async throws {
            let secretPrompt = "TOP_SECRET_USER_PROMPT_9912"
            let service = MLXOpenAIService(engine: ThrowingJinjaEngine())
            let app = MLXServerApplication.buildApplication(
                service: service,
                host: "127.0.0.1",
                port: 0
            )
            try await app.test(.router) { client in
                let body = #"{"model":"stub","input":"\#(secretPrompt)"}"#
                try await client.execute(
                    uri: "/v1/responses",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: body)
                ) { response in
                    #expect(response.status == .badRequest)
                    let text = String(buffer: response.body)
                    #expect(text.contains("invalid_request_error"))
                    #expect(!text.contains(secretPrompt))
                }
            }
        }
    }
}

private struct StubServerEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "stub")] }
    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
    func generateCompletion(
        request: OpenAICompletionRequest
    ) async throws -> OpenAICompletionResponse {
        .init(
            id: "cmpl_1",
            model: "stub",
            choices: [.init(text: "", index: 0, finishReason: "stop")],
            usage: .init(promptTokens: 1, completionTokens: 0)
        )
    }
    func streamCompletion(
        request: OpenAICompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerCompletionStreamEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        .init(content: "")
    }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
}

private struct ThrowingJinjaEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "stub")] }
    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        throw JinjaError.runtime("Simulated Jinja runtime failure with \(request.messages)")
    }
    func generateCompletion(
        request: OpenAICompletionRequest
    ) async throws -> OpenAICompletionResponse {
        throw JinjaError.syntax("Simulated Jinja syntax failure")
    }
    func streamCompletion(
        request: OpenAICompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerCompletionStreamEvent, Error> {
        throw JinjaError.syntax("Simulated Jinja syntax failure")
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        .init(content: "")
    }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        throw JinjaError.syntax("Simulated Jinja syntax failure")
    }
}
