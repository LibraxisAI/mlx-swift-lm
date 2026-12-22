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

        @Test func reasoningWindowTiersMatchFrontierDefaultsAndEnv() {
            #expect(ReasoningWindowPolicy.tierTokens(effort: "none", environment: [:]) == nil)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "minimal", environment: [:]) == 1024)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "low", environment: [:]) == 2048)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "medium", environment: [:]) == 8192)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "high", environment: [:]) == 32768)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "xhigh", environment: [:]) == 65536)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "max", environment: [:]) == 65536)

            let env = [
                "MLX_SERVER_REASONING_WINDOW_LOW": "1536",
                "MLX_SERVER_REASONING_WINDOW_MINIMAL": "512",
            ]
            #expect(ReasoningWindowPolicy.tierTokens(effort: "low", environment: env) == 1536)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "minimal", environment: env) == 512)
        }

        @Test func softWindowClampsByDynamicAnswerReserve() {
            #expect(ReasoningWindowPolicy.answerReserve(maxTokens: 1024) == 256)
            #expect(ReasoningWindowPolicy.answerReserve(maxTokens: 32768) == 4096)
            #expect(
                ReasoningWindowPolicy.softWindow(
                    effort: "medium", maxTokens: 4096, environment: [:]) == 3072)
            #expect(
                ReasoningWindowPolicy.softWindow(
                    effort: "low", maxTokens: 16384, environment: [:]) == 2048)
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
