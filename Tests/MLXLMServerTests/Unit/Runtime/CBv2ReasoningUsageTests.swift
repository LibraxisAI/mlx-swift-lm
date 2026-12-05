import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct CBv2ReasoningUsageTests {
        private let config = QwenReasoningProtocol.tagged

        @Test func qwen4UsesTaggedAccountingWithoutModelBudgetMetadata() {
            let qwen4 = Qwen4UsageStub()
            #expect(qwen4.reasoningConfig == nil)
            #expect(MLXCBv2ServerEngine.reasoningUsageConfig(for: qwen4, configured: nil) == config)
            #expect(
                MLXCBv2ServerEngine.reasoningUsageConfig(
                    for: qwen4, configured: .alwaysOnThinking) == .alwaysOnThinking)
            #expect(
                MLXCBv2ServerEngine.reasoningUsageConfig(
                    for: StubLanguageModel(), configured: nil) == nil)
        }

        @Test(arguments: [false, true], [false, true])
        func countsRawThoughtTokensInResponsesUsage(primed: Bool, coalesced: Bool) throws {
            let tokenizer = MarkerTokenizer()
            let prompt = primed ? [1] : []
            var counter = try #require(
                MLXCBv2ServerEngine.ReasoningTokenCounter(
                    config: config,
                    emitter: MLXModelContainerEngine.reasoningEmitter(
                        config: config, tokenizer: tokenizer, promptTail: prompt),
                    tokenizer: tokenizer, stopTokens: [7], tracksTools: true))
            let tokens = (primed ? [] : [1]) + [2, 3, 4, 5, 6, 7]
            let chunks = coalesced ? [tokens] : tokens.map { [$0] }
            for chunk in chunks {
                counter.ingest(chunk)
            }
            let info = MLXCBv2ServerEngine.info(
                .init(promptTokens: 10, completionTokens: tokens.count), reason: .stop,
                reasoningTokens: counter.count)
            #expect(info.reasoningTokens == 2)
            #expect(info.completionTokens == tokens.count)

            var writer = ResponsesStreamWriter(
                request: .init(model: "fixture", input: .text("hello")), idProvider: { $0 })
            writer.update(info)
            let response = try writer.finish()
            #expect(response.usage?.outputTokensDetails.reasoningTokens == 2)
            #expect(response.usage?.outputTokens == tokens.count)
            #expect(writer.takeFrames().contains { $0.contains(#""reasoning_tokens":2"#) })
        }

        @Test func implicitToolBoundaryKeepsPayloadOutOfReasoning() throws {
            var counter = try #require(
                MLXCBv2ServerEngine.ReasoningTokenCounter(
                    config: config, emitter: .init(config: config, primedInside: true),
                    tokenizer: MarkerTokenizer(), stopTokens: [7], tracksTools: true))
            counter.ingest([2, 8, 1, 3, 9, 5, 1, 3, 7])
            #expect(counter.count == 2)
        }

        @Test func missingAtomicDelimiterLeavesUsageUnreported() {
            let counter = MLXCBv2ServerEngine.ReasoningTokenCounter(
                config: config, emitter: .init(config: config, primedInside: false),
                tokenizer: MarkerTokenizer(hasAtomicClose: false), stopTokens: [7],
                tracksTools: false)
            #expect(counter == nil)
        }

        @Test func nonStreamingResponsesPreserveReasoningTokensUsage() async throws {
            let service = MLXOpenAIService(engine: ReasoningUsageFixtureEngine())
            let response = try await service.createResponse(
                request: .init(
                    model: "qwen4-fixture",
                    input: .text("17 * 19"),
                    reasoning: .init(effort: "medium")
                )
            )
            #expect(response.usage?.inputTokens == 33)
            #expect(response.usage?.outputTokens == 128)
            #expect(response.usage?.outputTokensDetails.reasoningTokens == 64)
        }

        private struct MarkerTokenizer: Tokenizer {
            var hasAtomicClose = true
            private var vocabulary: [Int: String] {
                var tokens = [
                    1: "<think>", 2: "reason", 3: "ing", 5: "ans", 6: "wer",
                    7: "<eos>", 8: "<tool_call>", 9: "</tool_call>",
                ]
                if hasAtomicClose { tokens[4] = "</think>" }
                return tokens
            }

            var bosToken: String? { nil }
            var eosToken: String? { "<eos>" }
            var unknownToken: String? { nil }

            func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                tokenIds.compactMap { vocabulary[$0] }.joined()
            }
            func convertTokenToId(_ token: String) -> Int? {
                vocabulary.first { $0.value == token }?.key
            }
            func convertIdToToken(_ id: Int) -> String? { vocabulary[id] }
            func applyChatTemplate(
                messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        private final class Qwen4UsageStub: Module, LanguageModel, Qwen4ExpMTPTargeting {
            var qwen4ExpTextTarget: Qwen4ExpTextModel {
                fatalError("Usage must not access the model's tensors.")
            }

            func prepare(
                _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
                prefill: PrefillParameters
            ) throws -> PrepareResult {
                throw StubModelError()
            }

            func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
        }

        private struct ReasoningUsageFixtureEngine: MLXServerEngine {
            func availableModels() async throws -> [MLXServerModel] { [.init(id: "qwen4-fixture")] }
            func streamChatCompletion(
                request: OpenAIChatCompletionRequest
            ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
                AsyncThrowingStream { continuation in
                    continuation.yield(.parsed(.init(content: "", reasoningContent: "thinking")))
                    continuation.yield(.parsed(.init(content: "323", reasoningContent: nil)))
                    continuation.yield(
                        .info(
                            .init(
                                promptTokens: 33,
                                completionTokens: 128,
                                promptTime: 0.05,
                                generationTime: 0.5,
                                stopReason: "stop",
                                cachedPromptTokens: 0,
                                reasoningTokens: 64
                            )
                        )
                    )
                    continuation.finish()
                }
            }
            func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
                .init(tokens: [])
            }
            func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
                .init(text: "")
            }
            func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
                .init(tokens: [])
            }
        }
    }
}
