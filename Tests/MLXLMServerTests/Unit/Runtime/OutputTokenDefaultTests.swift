import Testing

@testable import MLXLMServer

extension UnitTests {
    struct OutputTokenDefaultTests {
        @Test(arguments: [nil, "", "0", "-1", "12.5", "9999999999999999999999999"] as [String?])
        func absentOrInvalidEnvironmentUsesHighDefault(raw: String?) {
            var environment: [String: String] = [:]
            environment["MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS"] = raw
            #expect(MLXLMServer.resolvedOutputTokenLimit(nil, environment: environment) == 65_536)
        }

        @Test(arguments: [nil, 0, 1, 16_384] as [Int?], [1, 10_000, Int.max])
        func resolvesOnlyOmittedLimits(requestedLimit: Int?, configuredLimit: Int) {
            let resolved = MLXLMServer.resolvedOutputTokenLimit(
                requestedLimit,
                environment: ["MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS": String(configuredLimit)])
            #expect(resolved == (requestedLimit ?? configuredLimit))
        }
    }
}
