import Foundation
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct OutputTokenDefaultTests {
        @Test(arguments: [nil, "", "0", "-1", "12.5", "9999999999999999999999999"] as [String?])
        func absentOrInvalidEnvironmentLeavesLimitUnspecified(raw: String?) {
            var environment: [String: String] = [:]
            environment["MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS"] = raw
            #expect(MLXLMServer.resolvedOutputTokenLimit(nil, environment: environment) == nil)
        }

        @Test(arguments: [nil, 0, 1, 16_384] as [Int?], [1, 10_000, Int.max])
        func resolvesOnlyOmittedLimits(requestedLimit: Int?, configuredLimit: Int) {
            let resolved = MLXLMServer.resolvedOutputTokenLimit(
                requestedLimit,
                environment: ["MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS": String(configuredLimit)])
            #expect(resolved == (requestedLimit ?? configuredLimit))
        }

        @Test func exhaustedCardContextRejectsRequestsAndSmallRemaindersAreUsable() throws {
            let card = MLXModelCardLimits(contextWindow: 262_144)
            try MLXLMServer.validateContext(card, promptTokens: 262_143, requestedOutput: nil)
            #expect(
                MLXLMServer.resolvedOutputTokenLimit(
                    nil, modelLimits: card, promptTokenCount: 262_143, environment: [:]) == 1)
            #expect(throws: MLXModelContainerEngineError.self) {
                try MLXLMServer.validateContext(card, promptTokens: 262_144, requestedOutput: nil)
            }
            #expect(throws: MLXModelContainerEngineError.self) {
                try MLXLMServer.validateContext(card, promptTokens: 262_143, requestedOutput: 2)
            }
        }

        @Test func derivesOmittedOutputCeilingFromModelCardContextWindowMinusPrompt() throws {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("mlx-card-limits-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }

            let configJSON = """
                {
                  "model_type": "gemma4",
                  "text_config": {
                    "model_type": "gemma4_text",
                    "max_position_embeddings": 262144
                  }
                }
                """
            try Data(configJSON.utf8).write(to: dir.appendingPathComponent("config.json"))

            let card = MLXModelCardLimits.load(from: dir)
            #expect(card == MLXModelCardLimits(contextWindow: 262_144, maxOutputTokens: nil))

            let resolved = MLXLMServer.resolvedOutputTokenLimit(
                nil,
                modelLimits: card,
                promptTokenCount: 805,
                environment: [:]
            )
            #expect(resolved == 262_144 - 805)

            // Explicit card max_output_tokens in generation_config.json caps omitted limit
            let genJSON = """
                { "max_new_tokens": 131072 }
                """
            try Data(genJSON.utf8).write(to: dir.appendingPathComponent("generation_config.json"))
            let cappedCard = MLXModelCardLimits.load(from: dir)
            #expect(
                cappedCard == MLXModelCardLimits(contextWindow: 262_144, maxOutputTokens: 131_072))
            #expect(
                MLXLMServer.resolvedOutputTokenLimit(
                    nil, modelLimits: cappedCard, promptTokenCount: 805, environment: [:]
                ) == 131_072
            )
            // Near end of context window, remainingContext still bounds card max_new_tokens
            #expect(
                MLXLMServer.resolvedOutputTokenLimit(
                    nil, modelLimits: cappedCard, promptTokenCount: 260_000, environment: [:]
                ) == 2_144
            )
        }
    }
}
