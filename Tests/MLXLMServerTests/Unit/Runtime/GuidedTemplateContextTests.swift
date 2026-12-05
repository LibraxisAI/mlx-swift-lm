import Testing

@testable import MLXLMServer

extension UnitTests {
    struct GuidedTemplateContextTests {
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
    }
}
