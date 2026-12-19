import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct GuidedTemplateContextTests {
        private struct TurnStopTokenizer: MLXLMCommon.Tokenizer {
            func encode(text: String, addSpecialTokens: Bool) -> [Int] {
                if text == "<turn|>" { return [106] }
                if text == "<atomic>" { return [107] }
                return text.unicodeScalars.map { Int($0.value) }
            }

            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

            func convertTokenToId(_ token: String) -> Int? {
                switch token {
                case "</s>": return 1
                case "<turn|>": return 106
                default: return nil
                }
            }

            func convertIdToToken(_ id: Int) -> String? { nil }

            var bosToken: String? { nil }
            var eosToken: String? { "</s>" }
            var unknownToken: String? { nil }

            func applyChatTemplate(
                messages: [[String: any Sendable]],
                tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        private func context(
            effort: String?, format: OpenAIResponseFormat?
        ) throws -> (thinking: Bool, effort: String)? {
            var request = OpenAIChatCompletionRequest(model: "m", messages: [])
            request.reasoning = effort.map { OpenAIReasoningConfig(effort: $0) }
            request.responseFormat = format
            guard let values = try MLXModelContainerEngine.chatTemplateContext(for: request) else {
                return nil
            }
            return (values["enable_thinking"] as? Bool ?? true, values["reasoning_effort"] as? String ?? "")
        }

        @Test(arguments: [OpenAIResponseFormat.jsonObject()])
        func guidedOutputDisablesThinkingWhateverTheEffort(format: OpenAIResponseFormat) throws {
            for effort in [nil, "none", "low", "medium", "high", "xhigh"] as [String?] {
                let result = try context(effort: effort, format: format)
                #expect(result?.thinking == false)
                #expect(result?.effort == "none")
            }
        }

        @Test
        func plainTextKeepsTheRequestedEffort() throws {
            #expect(try context(effort: nil, format: nil) == nil)
            #expect(try context(effort: "medium", format: .text())?.thinking == true)
            #expect(try context(effort: "medium", format: nil)?.effort == "medium")
            #expect(try context(effort: "none", format: nil)?.thinking == false)
        }

        @Test
        func invalidEffortStillThrowsOnGuidedRequests() {
            #expect(throws: (any Error).self) {
                _ = try context(effort: "bogus", format: .jsonObject())
            }
        }

        @Test
        func resolvedStopTokensIncludePrimaryEOSExtraEOSAndConfiguredIDs() {
            var config = ModelConfiguration(id: "gemma4-test")
            config.eosTokenIds = [1, 105]
            config.extraEOSTokens = ["<turn|>", "<atomic>", "multi-token-stop"]
            let stops = MLXCBv2ServerEngine.resolvedStopTokens(
                tokenizer: TurnStopTokenizer(), configuration: config)
            #expect(stops == Set([1, 105, 106, 107]))
        }
    }
}
