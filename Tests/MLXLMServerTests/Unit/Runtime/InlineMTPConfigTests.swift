import Testing

@testable import MLXLMServer

extension UnitTests {
    struct InlineMTPConfigTests {
        @Test(arguments: ["adaptive", "auto", "none", "0"])
        func adaptiveModesUseDrafterMaximum(mode: String) {
            let result = MLXCBv2ServerEngine.resolveInlineMTPConfig(
                drafterMaximum: 4, environment: ["MLX_SERVER_MTP_FIXED_DRAFT": mode])
            #expect(result.config.enabled)
            #expect(result.config.verificationMode == .rectangular)
            #expect(result.config.maxDraftTokens == 4)
            #expect(result.config.fixedDraftTokens == nil)
            #expect(!result.invalidFixedDraft)
        }

        @Test(arguments: [1, 2, 3, 4, 5])
        func explicitFixedDepthUsesConfiguredMaximum(depth: Int) {
            let result = MLXCBv2ServerEngine.resolveInlineMTPConfig(
                drafterMaximum: 4,
                environment: [
                    "MLX_SERVER_MTP_FIXED_DRAFT": String(depth), "MLX_SERVER_MTP_MAX_DRAFT": "3",
                ])
            #expect(result.config.maxDraftTokens == 3)
            #expect(result.config.fixedDraftTokens == min(depth, 3))
            #expect(!result.invalidFixedDraft)
        }

        @Test(arguments: [nil, "", "bad", "-1", "6"] as [String?])
        func absentOrInvalidModeKeepsLegacyDepth(mode: String?) {
            var environment = ["MLX_SERVER_MTP_MAX_DRAFT": "5"]
            environment["MLX_SERVER_MTP_FIXED_DRAFT"] = mode
            let result = MLXCBv2ServerEngine.resolveInlineMTPConfig(
                drafterMaximum: 4, environment: environment)
            #expect(result.config.maxDraftTokens == 2)
            #expect(result.config.fixedDraftTokens == 2)
            #expect(result.invalidFixedDraft == (mode != nil))
        }

        @Test(arguments: [nil, "bad", "0", "6"] as [String?], [nil, 4] as [Int?])
        func invalidMaximumFallsBackToDrafter(maximum: String?, drafterMaximum: Int?) {
            var environment = ["MLX_SERVER_MTP_FIXED_DRAFT": "5"]
            environment["MLX_SERVER_MTP_MAX_DRAFT"] = maximum
            let result = MLXCBv2ServerEngine.resolveInlineMTPConfig(
                drafterMaximum: drafterMaximum, environment: environment)
            #expect(result.config.maxDraftTokens == (drafterMaximum ?? 2))
            #expect(result.config.fixedDraftTokens == (drafterMaximum ?? 2))
            #expect(!result.invalidFixedDraft)
        }
    }
}
