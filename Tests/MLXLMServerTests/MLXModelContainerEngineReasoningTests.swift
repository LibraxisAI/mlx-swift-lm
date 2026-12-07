// Copyright © 2026 Eigen Labs Inc.

import Testing

@testable import MLXLMServer

struct MLXModelContainerEngineReasoningTests {
    private func request(_ reasoning: OpenAIReasoningConfig? = nil) -> OpenAIChatCompletionRequest {
        .init(model: "fixture", messages: [.init(role: .user, content: .text("hello"))],
              reasoningParser: .qwen3, reasoning: reasoning)
    }

    @Test func absentEmptyAndParserOnlyReasoningRemainSupported() throws {
        try MLXModelContainerEngine.validateReasoningControls(request())
        try MLXModelContainerEngine.validateReasoningControls(request(.init()))
    }

    @Test(arguments: ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    func validReasoningEffortsAreAccepted(_ effort: String) throws {
        try MLXModelContainerEngine.validateReasoningControls(request(.init(effort: effort)))
    }

    @Test(arguments: ["", "unknown", "ultra"])
    func invalidReasoningEffortIsRejected(_ effort: String) {
        #expect(throws: MLXModelContainerEngineError.unsupportedReasoningControl(
            "reasoning.effort (expected none, minimal, low, medium, high, xhigh, or max)")) {
            try MLXModelContainerEngine.validateReasoningControls(request(.init(effort: effort)))
        }
    }

    @Test(arguments: [false, true])
    func explicitEnabledCannotSucceedWithoutBeingApplied(_ enabled: Bool) {
        #expect(throws: MLXModelContainerEngineError.unsupportedReasoningControl("reasoning.enabled")) {
            try MLXModelContainerEngine.validateReasoningControls(request(.init(enabled: enabled)))
        }
    }

    @Test func responsesEffortValidatesThroughTheSameEngineGuard() throws {
        let valid = OpenAIResponseRequest(model: "fixture", input: .text("hello"),
            reasoning: .init(effort: "none"))
        try MLXModelContainerEngine.validateReasoningControls(valid.chatCompletionRequest)

        let xhigh = OpenAIResponseRequest(model: "fixture", input: .text("hello"),
            reasoning: .init(effort: "xhigh"))
        try MLXModelContainerEngine.validateReasoningControls(xhigh.chatCompletionRequest)

        let maxEffort = OpenAIResponseRequest(model: "fixture", input: .text("hello"),
            reasoning: .init(effort: "max"))
        try MLXModelContainerEngine.validateReasoningControls(maxEffort.chatCompletionRequest)

        let invalid = OpenAIResponseRequest(model: "fixture", input: .text("hello"),
            reasoning: .init(effort: "bogus"))
        #expect(throws: MLXModelContainerEngineError.unsupportedReasoningControl(
            "reasoning.effort (expected none, minimal, low, medium, high, xhigh, or max)")) {
            try MLXModelContainerEngine.validateReasoningControls(invalid.chatCompletionRequest)
        }
        #expect(MLXModelContainerEngineError.unsupportedReasoningControl("reasoning.effort").status.code == 400)
    }
}
