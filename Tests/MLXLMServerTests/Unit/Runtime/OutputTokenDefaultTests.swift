import Testing

@testable import MLXLMServer

extension UnitTests {
    struct OutputTokenDefaultTests {
        @Test(arguments: [nil, 0, 1, 16_384] as [Int?])
        func resolvesOnlyOmittedLimits(requestedLimit: Int?) {
            let expectedLimit = requestedLimit ?? 8_192
            #expect(MLXLMServer.resolvedOutputTokenLimit(requestedLimit) == expectedLimit)
        }
    }
}
