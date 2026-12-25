import Foundation
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct GenerationGuardAndReasoningBudgetTests {
        @Test func slidingWindowDetectsMultiLineLoopWithNewlines() {
            var guard_ = MLXServerRepetitionGuard(structured: false)
            let line = "Repeated gradient analysis line that is long enough.\n"
            var hit = false
            for _ in 0 ..< 8 {
                if guard_.append(line) {
                    hit = true
                    break
                }
            }
            #expect(hit)
        }

        @Test func slidingWindowDetectsCommaContainingPeriodLoop() {
            var guard_ = MLXServerRepetitionGuard(structured: false)
            let period =
                "alpha, beta, gamma, and delta form one looping clause here. "
            var hit = false
            // 4x period of ~56 chars spans >= 192 chars.
            for _ in 0 ..< 12 {
                if guard_.append(period) {
                    hit = true
                    break
                }
            }
            #expect(hit)
        }

        @Test func structuredJSONArraysDoNotTripLineCollapse() {
            var guard_ = MLXServerRepetitionGuard(structured: true)
            var hit = false
            // Repeated JSON object lines are structured and must not abort.
            for i in 0 ..< 12 {
                let line = "{\"id\": \(i), \"value\": \(i)}\n"
                if guard_.append(line) {
                    hit = true
                    break
                }
            }
            #expect(!hit)

            // Repeated identical compact JSON objects in an array must also not
            // trip the periodic detector, while a loop inside a string still aborts.
            var compactArrayGuard = MLXServerRepetitionGuard(structured: true)
            // 4 repeats of this object span the 192-char period window.
            let repeatedObject =
                "{\"enabled\":true,\"status\":\"active\",\"payload\":\"0123456789abcdef\"}"
            let identicalArray =
                "["
                + Array(repeating: repeatedObject, count: 16).joined(separator: ",")
                + "]"
            let compactHit = compactArrayGuard.append(identicalArray)
            #expect(!compactHit)

            var prettyArrayGuard = MLXServerRepetitionGuard(structured: true)
            var prettyHit = false
            for _ in 0 ..< 12 {
                if prettyArrayGuard.append(repeatedObject + ",\n") {
                    prettyHit = true
                    break
                }
            }
            #expect(!prettyHit)

            var stringLoopGuard = MLXServerRepetitionGuard(structured: true)
            let stringLoop =
                "{\"notes\":\""
                + String(repeating: "alpha, beta, gamma, delta loop clause. ", count: 10)
                + "\"}"
            let stringLoopHit = stringLoopGuard.append(stringLoop)
            #expect(stringLoopHit)
        }

        @Test func markdownTableAndCodeDoNotTripUniqueCollapse() {
            var guard_ = MLXServerRepetitionGuard(structured: false)
            var table = "| a | b | c |\n|---|---|---|\n"
            for i in 0 ..< 40 {
                table += "| \(i) | \(i) | \(i) |\n"
            }
            let tableHit = guard_.append(table)
            #expect(!tableHit)

            var codeGuard = MLXServerRepetitionGuard(structured: false)
            var code = "```swift\n"
            for i in 0 ..< 40 {
                code += "let x\(i) = \(i)\n"
            }
            code += "```\n"
            let codeHit = codeGuard.append(code)
            #expect(!codeHit)
        }

        @Test func incompleteReasonMapsRepetitionNeverCompleted() {
            let repetition = MLXOpenAIService.incompleteReason(for: .repetition)
            #expect(repetition.finishReason == "repetition_loop")
            #expect(repetition.detailReason == "repetition_loop")

            let deadline = MLXOpenAIService.incompleteReason(for: .deadline)
            #expect(deadline.finishReason == "length")
            #expect(deadline.detailReason == "max_output_tokens")
        }

        @Test func estimatedReasoningTokensFromTextIsPositive() {
            let text = String(repeating: "thinking step by step about the answer. ", count: 20)
            let tokens = MLXOpenAIService.estimatedReasoningTokens(
                from: text, completionTokens: 500)
            #expect(tokens != nil)
            #expect((tokens ?? 0) > 0)
            #expect((tokens ?? 0) <= 500)
        }

        @Test func reasoningEffortBudgetsMatchDefaultsAndEnv() {
            #expect(MLXOpenAIService.reasoningTokenBudget(effort: "none") == 0)
            #expect(MLXOpenAIService.reasoningTokenBudget(effort: "minimal") == 64)
            #expect(MLXOpenAIService.reasoningTokenBudget(effort: "low") == 256)
            #expect(MLXOpenAIService.reasoningTokenBudget(effort: "medium") == nil)

            let env = [
                "MLX_SERVER_REASONING_BUDGET_LOW": "128",
                "MLX_SERVER_REASONING_BUDGET_MINIMAL": "32",
            ]
            #expect(
                MLXOpenAIService.reasoningTokenBudget(effort: "low", environment: env) == 128)
            #expect(
                MLXOpenAIService.reasoningTokenBudget(effort: "minimal", environment: env)
                    == 32)
        }

        @Test func softReasoningBudgetDetectsOverflow() {
            let text = String(repeating: "word ", count: 200)
            #expect(MLXOpenAIService.reasoningBudgetExceeded(text: text, budget: 16))
            #expect(!MLXOpenAIService.reasoningBudgetExceeded(text: "hi", budget: 256))
            #expect(!MLXOpenAIService.reasoningBudgetExceeded(text: text, budget: nil))
        }

        @Test func containerBackedMinimalEffortStopsWhenReasoningBudgetIsExceeded() async throws {
            let reasoning = String(
                repeating: "step by step reasoning about the question. ", count: 20)
            #expect(MLXOpenAIService.reasoningBudgetExceeded(text: reasoning, budget: 64))
            let engine = ReasoningBudgetHeldEngine(reasoning: reasoning)
            let service = MLXOpenAIService(engine: engine)
            var request = OpenAIChatCompletionRequest(
                model: "fixture",
                messages: [.init(role: .user, content: .text("hi"))],
                reasoning: .init(effort: "minimal"))

            let collected = try await service.createChatCompletion(request: request)
            #expect(collected.choices.first?.finishReason == "length")
            #expect(collected.choices.first?.message.reasoningContent == reasoning)
            #expect(collected.choices.first?.message.textContent != "leaked-answer")

            request.stream = true
            var streamedReasoning = ""
            var streamedContent = ""
            var finishReason: String?
            for try await frame in try await service.streamChatCompletionFrames(request: request) {
                for line in frame.split(separator: "\n") where line.hasPrefix("data: {") {
                    let value =
                        try JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8))
                        as? [String: Any]
                    for choice in value?["choices"] as? [[String: Any]] ?? [] {
                        let delta = choice["delta"] as? [String: Any]
                        streamedReasoning += delta?["reasoning_content"] as? String ?? ""
                        streamedContent += delta?["content"] as? String ?? ""
                        if let reason = choice["finish_reason"] as? String {
                            finishReason = reason
                        }
                    }
                }
            }
            #expect(streamedReasoning == reasoning)
            #expect(!streamedContent.contains("leaked-answer"))
            #expect(finishReason == "length")

            let response = try await service.createResponse(
                request: .init(
                    model: "fixture", input: .text("hi"),
                    reasoning: .init(effort: "minimal")))
            #expect(response.status == .incomplete)
            #expect(response.incompleteDetails?.reason == "max_output_tokens")
        }

        @Test func responsesWriterTreatsRepetitionLoopAsIncomplete() throws {
            var writer = ResponsesStreamWriter(
                request: .init(model: "fixture", input: .text("hello")),
                idProvider: { "id_\($0)" })
            try writer.start()
            try writer.append(ParsedReasoning(content: "looping", reasoningContent: nil))
            writer.update(
                .init(
                    promptTokens: 3, completionTokens: 40, promptTime: 0.01,
                    generationTime: 0.2, stopReason: "repetition_loop",
                    reasoningTokens: 12))
            let response = try writer.finish()
            #expect(response.status == .incomplete)
            #expect(response.incompleteDetails?.reason == "repetition_loop")
            #expect(response.usage?.outputTokensDetails.reasoningTokens == 12)
            let frames = writer.takeFrames()
            #expect(frames.contains { $0.contains("response.incomplete") })
            #expect(!frames.contains { $0.contains("response.completed") })
        }
    }
}

private struct ReasoningBudgetHeldEngine: MLXServerEngine {
    let reasoning: String

    func availableModels() async throws -> [MLXServerModel] { [] }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                continuation.yield(
                    .parsed(.init(content: "", reasoningContent: reasoning)))
                do {
                    try await Task.sleep(for: .seconds(30))
                    continuation.yield(
                        .parsed(.init(content: "leaked-answer", reasoningContent: nil)))
                    continuation.yield(
                        .info(
                            .init(
                                promptTokens: 3, completionTokens: 80, promptTime: 0,
                                generationTime: 0, stopReason: "stop")))
                    continuation.finish()
                } catch {
                    continuation.finish()
                }
            }
            continuation.onTermination = { _ in task.cancel() }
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
