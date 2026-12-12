// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

extension KernelTests {
    @Suite("Qwen4Exp decode command buffers & fast-path validation", .serialized)
    struct Qwen4ExpDecodeCommandBufferTests {
        private static func makeTextConfiguration() -> Qwen4ExpTextConfiguration {
            var c = Qwen4ExpTextConfiguration()
            c.hiddenSize = 64
            c.hiddenLayers = 2
            c.attentionHeads = 2
            c.kvHeads = 1
            c.headDim = 64
            c.linearNumValueHeads = 2
            c.linearNumKeyHeads = 1
            c.linearKeyHeadDim = 64
            c.linearValueHeadDim = 64
            c.vocabularySize = 64
            c.maxPositionEmbeddings = 512
            c.fullAttentionInterval = 2
            c.layerTypes = ["linear_attention", "qwen_sparse_attention"]
            c.hcCount = 2
            c.hcLowrank = 8
            c.pleLayerIds = []
            c.pleEmbedDim = 64
            c.indexerNHeads = 2
            c.indexerKVHeads = 1
            c.indexerHeadDim = 32
            c.indexerBudget = 16
            c.indexerCompressRatio = 4
            c.numExperts = 2
            c.numExpertsPerTok = 1
            c.sharedExpertIntermediateSize = 32
            c.moeIntermediateSize = 32
            c.mropeSection = [2, 1, 1]
            c.partialRotaryFactor = 0.25
            c.mtpNumHiddenLayers = 1
            return c
        }

        private static func makeTextModel() -> Qwen4ExpTextModel {
            MLXRandom.seed(8401)
            let model = Qwen4ExpTextModel(makeTextConfiguration())
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)
            return model
        }

        private static func makeWrappedModel() -> Qwen4ExpModel {
            MLXRandom.seed(8402)
            let model = Qwen4ExpModel(Qwen4ExpConfiguration(textConfig: makeTextConfiguration()))
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)
            return model
        }

        @Test func declaresDecodeAndSpeculativeLimitsThroughSteppableAdapter() {
            defer {
                Qwen4ExpDecodeCommandBuffers.overrideForTesting = nil
                Qwen4ExpDecodeCommandBuffers.speculativeOverrideForTesting = nil
            }
            Qwen4ExpDecodeCommandBuffers.overrideForTesting = true
            Qwen4ExpDecodeCommandBuffers.speculativeOverrideForTesting = true

            let textAdapter = CBv2SteppableLanguageModelAdapter(Self.makeTextModel())
            #expect(textAdapter.decodeCommandBufferLimits == Qwen4ExpDecodeCommandBuffers.limits)
            #expect(
                textAdapter.speculativeCommandBufferLimits == Qwen4ExpDecodeCommandBuffers.limits)

            let wrappedAdapter = CBv2SteppableLanguageModelAdapter(Self.makeWrappedModel())
            #expect(wrappedAdapter.decodeCommandBufferLimits == Qwen4ExpDecodeCommandBuffers.limits)
            #expect(
                wrappedAdapter.speculativeCommandBufferLimits
                    == Qwen4ExpDecodeCommandBuffers.limits)
            #expect(Qwen4ExpDecodeCommandBuffers.defaultOperations == 100)
            #expect(Qwen4ExpDecodeCommandBuffers.defaultMegabytes == 1 << 20)
        }

        @Test func switchesRestoreMLXDefaultsAndParseOperations() {
            #expect(Qwen4ExpDecodeCommandBuffers.enabled(nil))
            for on in ["", " ", "1", "on", "true", "YES"] {
                #expect(Qwen4ExpDecodeCommandBuffers.enabled(on), "\(on)")
            }
            for off in ["0", "off", "false", "no", " OFF ", "No"] {
                #expect(!Qwen4ExpDecodeCommandBuffers.enabled(off), "\(off)")
            }
            #expect(Qwen4ExpDecodeCommandBuffers.makeLimits(operationsRaw: nil).operations == 100)
            #expect(Qwen4ExpDecodeCommandBuffers.makeLimits(operationsRaw: "200").operations == 200)
            #expect(Qwen4ExpDecodeCommandBuffers.makeLimits(operationsRaw: "0").operations == 1)
            #expect(Qwen4ExpDecodeCommandBuffers.makeLimits(operationsRaw: "bad").operations == 100)

            defer {
                Qwen4ExpDecodeCommandBuffers.overrideForTesting = nil
                Qwen4ExpDecodeCommandBuffers.speculativeOverrideForTesting = nil
            }
            let adapter = CBv2SteppableLanguageModelAdapter(Self.makeTextModel())

            Qwen4ExpDecodeCommandBuffers.overrideForTesting = false
            Qwen4ExpDecodeCommandBuffers.speculativeOverrideForTesting = true
            #expect(adapter.decodeCommandBufferLimits == nil)
            #expect(adapter.speculativeCommandBufferLimits == nil)

            Qwen4ExpDecodeCommandBuffers.overrideForTesting = true
            Qwen4ExpDecodeCommandBuffers.speculativeOverrideForTesting = false
            #expect(adapter.decodeCommandBufferLimits == Qwen4ExpDecodeCommandBuffers.limits)
            #expect(adapter.speculativeCommandBufferLimits == nil)

            Qwen4ExpDecodeCommandBuffers.speculativeOverrideForTesting = true
            #expect(
                adapter.speculativeCommandBufferLimits == Qwen4ExpDecodeCommandBuffers.limits)
        }

        @Test func decodeAndVerifyLimitsKeepExactBytes() {
            let model = Self.makeTextModel()
            let everyOp = GPU.CommandBufferLimits(operations: 1, megabytes: 1)
            let limits = Qwen4ExpDecodeCommandBuffers.limits

            for width in [1, 2, 4] {
                let tokens = MLXArray((0 ..< width).map { Int32(($0 * 7 + 3) % 64) })
                    .reshaped(1, width)
                let expected = GPU.withCommandBufferLimits(everyOp) {
                    let out = model(tokens, cache: nil)
                    eval(out)
                    return out
                }
                let actual = GPU.withCommandBufferLimits(limits) {
                    let out = model(tokens, cache: nil)
                    eval(out)
                    return out
                }
                #expect(expected.asData(access: .copy).data == actual.asData(access: .copy).data)
            }
        }

        @Test func compiledFeedforwardFastPathMatchesAndInvalidatesOnParameterSwap() throws {
            let model = Self.makeTextModel()
            model.train(false)
            let layer = model.model.layers[0]
            let hidden = MLXRandom.normal([1, 2, layer.mlpHyperConnection.hcCount * 64])
                .asType(.bfloat16)
            eval(hidden)

            Qwen4ExpCompiledFeedforwardInvocation.reset()
            let first = try #require(
                Qwen4ExpCompiledFeedforwardCache.shared.call(layer: layer, input: hidden))
            let second = try #require(
                Qwen4ExpCompiledFeedforwardCache.shared.call(layer: layer, input: hidden))
            eval(first, second)
            #expect(first.asData(access: .copy).data == second.asData(access: .copy).data)
            #expect(Qwen4ExpCompiledFeedforwardInvocation.snapshot().compiled == 2)

            // Mutating a weight must invalidate the fast-path match and retrace with the new tensor.
            let doubled = layer.mlp.gate.weight * MLXArray(Float(2.0)).asType(.bfloat16)
            eval(doubled)
            try layer.mlp.update(
                parameters: ModuleParameters.unflattened(["gate.weight": doubled]), verify: [])
            let updated = try #require(
                Qwen4ExpCompiledFeedforwardCache.shared.call(layer: layer, input: hidden))
            let eager = layer.feedforward(hidden)
            eval(updated, eager)
            #expect(updated.asData(access: .copy).data == eager.asData(access: .copy).data)
        }
    }
}
