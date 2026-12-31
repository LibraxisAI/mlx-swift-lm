// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite
    struct VistaQubeObservabilityTests {

        @Test
        func prefixCacheAllowlistCoversLoopbackTailscaleAndAuth() {
            #expect(MLXServer.prefixCacheAllowed(host: "127.0.0.1", apiKeyConfigured: false))
            #expect(MLXServer.prefixCacheAllowed(host: "::1", apiKeyConfigured: false))
            #expect(MLXServer.prefixCacheAllowed(host: "localhost", apiKeyConfigured: false))
            #expect(MLXServer.prefixCacheAllowed(host: "100.75.30.90", apiKeyConfigured: false))
            #expect(MLXServer.prefixCacheAllowed(host: "100.64.0.1", apiKeyConfigured: false))
            #expect(MLXServer.prefixCacheAllowed(host: "100.127.255.254", apiKeyConfigured: false))
            #expect(
                MLXServer.prefixCacheAllowed(host: "fd7a:115c:a1e0::1", apiKeyConfigured: false))
            #expect(!MLXServer.prefixCacheAllowed(host: "192.168.1.50", apiKeyConfigured: false))
            #expect(!MLXServer.prefixCacheAllowed(host: "0.0.0.0", apiKeyConfigured: false))
            #expect(MLXServer.prefixCacheAllowed(host: "0.0.0.0", apiKeyConfigured: true))
        }

        @Test
        func constantTimeEqualsMatchesExactBytesOnly() {
            let expected = Array("qube-key-123".utf8)
            #expect(ServerAPIKeyMiddleware.constantTimeEquals(expected, Array("qube-key-123".utf8)))
            #expect(
                !ServerAPIKeyMiddleware.constantTimeEquals(expected, Array("qube-key-124".utf8)))
            #expect(!ServerAPIKeyMiddleware.constantTimeEquals(expected, Array("qube-key".utf8)))
            #expect(!ServerAPIKeyMiddleware.constantTimeEquals(expected, []))
        }

        @Test
        func cliParsesApiKeyAndModelAliasesSpaceAndEqualsSyntax() throws {
            let spaceCmd = try MLXServerCLI.parse(
                arguments: [
                    "mlx-server", "qwen4",
                    "--api-key", "secret-val",
                    "--model-aliases", "soap, ai-suggestions, chat, soap",
                ],
                environment: [:]
            )
            guard case .run(let spaceConfig) = spaceCmd else {
                Issue.record("Expected .run command for space syntax")
                return
            }
            #expect(spaceConfig.apiKey == "secret-val")
            #expect(spaceConfig.modelAliases == ["soap", "ai-suggestions", "chat"])

            let equalsCmd = try MLXServerCLI.parse(
                arguments: [
                    "mlx-server", "qwen4",
                    "--api-key=secret-eq",
                    "--model-aliases=master,emergency,vision",
                ],
                environment: [:]
            )
            guard case .run(let equalsConfig) = equalsCmd else {
                Issue.record("Expected .run command for equals syntax")
                return
            }
            #expect(equalsConfig.apiKey == "secret-eq")
            #expect(equalsConfig.modelAliases == ["master", "emergency", "vision"])
        }

        @Test
        func stallWatchdogAcceptsBothEnvVarAliases() {
            #expect(
                MLXServerTelemetrySampler.stallThresholdSeconds(
                    environment: ["MLX_SERVER_STALL_WATCHDOG_SECONDS": "45"]
                ) == 45
            )
            #expect(
                MLXServerTelemetrySampler.stallThresholdSeconds(
                    environment: ["MLX_SERVER_STEP_WATCHDOG_SECONDS": "90"]
                ) == 90
            )
            #expect(
                MLXServerTelemetrySampler.stallThresholdSeconds(
                    environment: ["MLX_SERVER_STALL_WATCHDOG_SECONDS": "0"]
                ) == 0
            )
        }

        @Test
        func telemetryWitnessEncodesSnakeCaseKeys() throws {
            let wire = Qwen4WitnessWire(
                compiledFFHits: 10,
                compiledFFBypasses: 1,
                compiledGDNHits: 30,
                compiledHCHits: 40,
                pleDeferredHits: 12,
                pleEagerFallbacks: 0,
                layerAsyncSubmits: 0
            )
            let data = try JSONEncoder().encode(wire)
            let json = try #require(
                try JSONSerialization.jsonObject(with: data) as? [String: Int]
            )
            #expect(json["compiled_ff_hits"] == 10)
            #expect(json["compiled_ff_bypasses"] == 1)
            #expect(json["compiled_gdn_hits"] == 30)
            #expect(json["compiled_hc_hits"] == 40)
            #expect(json["ple_deferred_hits"] == 12)
            #expect(json["ple_eager_fallbacks"] == 0)
            #expect(json["layer_async_submits"] == 0)
        }

        @Test
        func stepTimingsDecodesLegacyPayloadWithoutConstrainedChainRedraws() throws {
            let legacyJSON = #"""
                {
                  "graph_build_ms": 8.25,
                  "gpu_eval_wait_ms": 7.5,
                  "step_wall_ms": 18.0,
                  "decode_tok_per_s": 87.4,
                  "prefill_tok_per_s": 1400.0,
                  "ttft_ms_last": 1200.0,
                  "ttft_ms_p50": 1200.0,
                  "ttft_ms_p95": 1200.0,
                  "steps_executed": 262,
                  "chained_decode_steps": 256
                }
                """#
            let decodedLegacy = try JSONDecoder().decode(
                MLXTelemetryV1.StepTimings.self,
                from: Data(legacyJSON.utf8)
            )
            #expect(decodedLegacy.stepsExecuted == 262)
            #expect(decodedLegacy.chainedDecodeSteps == 256)
            #expect(decodedLegacy.constrainedChainRedraws == 0)

            let current = MLXTelemetryV1.StepTimings(
                stepsExecuted: 64,
                chainedDecodeSteps: 60,
                constrainedChainRedraws: 7
            )
            let encoded = try JSONEncoder().encode(current)
            let decodedCurrent = try JSONDecoder().decode(
                MLXTelemetryV1.StepTimings.self,
                from: encoded
            )
            #expect(decodedCurrent.constrainedChainRedraws == 7)
            let raw = try #require(
                try JSONSerialization.jsonObject(with: encoded) as? [String: Any]
            )
            #expect((raw["constrained_chain_redraws"] as? Int) == 7)
        }
    }
}
