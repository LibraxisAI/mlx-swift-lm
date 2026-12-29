import Foundation
import MLX
import MLXLMCommon
import MLXNN

private final class Mistral5LogitsKernelManager: Sendable {
    static let shared = Mistral5LogitsKernelManager()

    let kernel: MLXFast.MLXFastKernel?

    private init() {
        self.kernel = MLXFast.metalKernel(
            name: "mistral5_logits",
            inputNames: ["x", "w"],
            outputNames: ["out"],
            source: """
                    uint row = thread_position_in_grid.y;
                    uint lane = thread_index_in_simdgroup;
                    uint start = thread_position_in_grid.z * T;
                    auto weights = reinterpret_cast<const device bfloat4*>(w) + row * (D/4);
                    auto input = reinterpret_cast<const device bfloat4*>(x) + start * (D/4);
                    float4 acc[T];
                    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
                    for (int i = lane; i < D / 4; i += 32) {
                        float4 v = float4(weights[i]);
                        for (int t = 0; t < T; ++t) {
                            acc[t] += v * float4(input[t * (D/4) + i]);
                        }
                    }
                    for (int t = 0; t < T; ++t) {
                        float s = simd_sum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
                        if (lane == 0) out[(start + t) * V + row] = s;
                    }
                """
        )
    }
}

/// Output projection returning FP32 logits from BF16 weights without casting the matrix.
public final class Mistral5OutputProjection: Mistral5Linear {
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let v = weight.dim(0)
        let d = weight.dim(1)
        // Rows that share one read of the weights: tokens, or the batch at one token per row.
        let axis = x.ndim == 3 && x.dim(1) > 1 ? 1 : 0
        let rows = x.ndim == 1 ? 1 : x.dim(axis)
        if Device.defaultDevice() == .gpu,
            bias == nil,
            x.ndim <= 3,
            x.dtype == .bfloat16,
            weight.dtype == .bfloat16,
            d % 128 == 0,
            v % 8 == 0,
            rows > 0,
            x.size > 0,
            let kernel = Mistral5LogitsKernelManager.shared.kernel
        {
            if rows <= 8 {
                let batchGroups = x.size / (d * rows)
                return kernel(
                    [contiguous(x), contiguous(weight)],
                    template: [("D", d), ("T", rows), ("V", v)],
                    grid: (32, v, batchGroups),
                    threadGroup: (32, 8, 1),
                    outputShapes: [Array(x.shape.dropLast()) + [v]],
                    outputDTypes: [.float32]
                )[0]
            }
            // Chunk longer sequences to avoid materializing a full FP32 copy of lm_head.
            var chunks: [MLXArray] = []
            var start = 0
            while start < rows {
                let end = min(start + 8, rows)
                let slice =
                    axis == 1
                    ? x[0..., start ..< end, 0...]
                    : x[start ..< end]
                chunks.append(callAsFunction(slice))
                start = end
            }
            return concatenated(chunks, axis: axis)
        }
        let out = matmul(x.asType(.float32), weight.transposed())
        if let bias {
            return out + bias
        }
        return out
    }
}

public final class Mistral5DecoderLayer: Module {
    public let isLinear: Bool

    @ModuleInfo(key: "attention") public var attention: Module
    @ModuleInfo(key: "attention_connection") public var attentionConnection: Mistral5WideConnection
    @ModuleInfo(key: "attention_norm") public var attentionNorm: Mistral5RMSNorm
    @ModuleInfo(key: "ffn_connection") public var ffnConnection: Mistral5WideConnection?
    @ModuleInfo(key: "ffn_norm") public var ffnNorm: Mistral5RMSNorm?
    @ModuleInfo(key: "shortcut_moe_reader") public var shortcutMoEReader: Mistral5WideRead?
    @ModuleInfo(key: "ffn") public var ffn: Module?

    public init(_ config: Mistral5TextConfiguration, mixer: Character, ffnKind: Character?) {
        self.isLinear = mixer == "M"
        self._attention.wrappedValue =
            isLinear ? Mistral5GatedDeltaProduct(config) : Mistral5SparseAttention(config)
        self._attentionConnection.wrappedValue = Mistral5WideConnection(
            numResiduals: config.numResiduals, maxForget: config.maxForget)
        self._attentionNorm.wrappedValue = Mistral5RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)

        if let ffnKind {
            self._ffnConnection.wrappedValue = Mistral5WideConnection(
                numResiduals: config.numResiduals, maxForget: config.maxForget)
            self._ffnNorm.wrappedValue = Mistral5RMSNorm(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
            if ffnKind == "E" {
                self._shortcutMoEReader.wrappedValue = Mistral5WideRead(
                    numResiduals: config.numResiduals)
                self._ffn.wrappedValue = Mistral5ShortcutMoE(config)
            } else {
                self._ffn.wrappedValue = Mistral5FeedForward(
                    config, intermediate: config.intermediateSize)
            }
        }
        super.init()
    }

    public func callAsFunction(
        _ streams: MLXArray,
        cache: KVCache? = nil,
        paddingMask: MLXArray? = nil
    ) -> MLXArray {
        forward(streams) { mixerInput in
            if let gdp = attention as? Mistral5GatedDeltaProduct {
                return gdp(mixerInput, cache: cache as? ArraysCache, paddingMask: paddingMask)
            } else if let attn = attention as? Mistral5SparseAttention {
                return attn(mixerInput, cache: cache, paddingMask: paddingMask)
            } else {
                fatalError("Unexpected Mistral 5 mixer module: \(type(of: attention))")
            }
        }
    }

    /// Runs the residual connections and FFN around `mixer`.
    func forward(_ streams: MLXArray, mixer: (MLXArray) -> MLXArray) -> MLXArray {
        let mixerOutput = mixer(attentionNorm(attentionConnection.read(streams)))
        let y = attentionConnection.write(streams, update: mixerOutput)

        guard let ffn, let ffnConnection, let ffnNorm else {
            return y
        }
        let ffnInput = ffnNorm(ffnConnection.read(y))
        let update: MLXArray
        if let moe = ffn as? Mistral5ShortcutMoE, let shortcutMoEReader {
            // The routed path reads the pre-mixer streams.
            update = moe(ffnInput, shortcut: shortcutMoEReader(streams))
        } else if let dense = ffn as? Mistral5FeedForward {
            update = dense(ffnInput)
        } else {
            fatalError("Unexpected Mistral 5 FFN module: \(type(of: ffn))")
        }
        return ffnConnection.write(y, update: update)
    }
}

public final class Mistral5TextInnerModel: Module {
    public let numResiduals: Int

    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "layers") public var layers: [Mistral5DecoderLayer]
    @ModuleInfo(key: "wide_residual_readout") public var wideResidualReadout: Mistral5WideRead
    @ModuleInfo(key: "norm") public var norm: Mistral5RMSNorm

    public init(_ config: Mistral5TextConfiguration) {
        self.numResiduals = config.numResiduals
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = config.blocks.map { spec in
            Mistral5DecoderLayer(config, mixer: spec.mixer, ffnKind: spec.ffn)
        }
        self._wideResidualReadout.wrappedValue = Mistral5WideRead(
            numResiduals: config.numResiduals)
        self._norm.wrappedValue = Mistral5RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        paddingMask: MLXArray? = nil
    ) -> MLXArray {
        var streams = embedStreams(inputs)
        let b = streams.dim(0)
        let n = streams.dim(1)

        var resolvedMask: MLXArray? = nil
        if let paddingMask {
            precondition(
                paddingMask.ndim == 2
                    && (paddingMask.dim(0) == 1 || paddingMask.dim(0) == b)
                    && paddingMask.dim(1) >= n,
                "Expected a (batch, tokens) mask covering the input"
            )
            resolvedMask = broadcast(
                paddingMask.asType(.bool), to: [b, paddingMask.dim(1)])
        }

        if let cache {
            precondition(
                cache.count == layers.count,
                "Cache length (\(cache.count)) must match layer count (\(layers.count))"
            )
        }
        for (i, layer) in layers.enumerated() {
            streams = layer(streams, cache: cache?[i], paddingMask: resolvedMask)
        }
        return readout(streams)
    }

    /// Embeds tokens and copies them into every residual stream: `[B, L, residuals, D]`.
    func embedStreams(_ inputs: MLXArray) -> MLXArray {
        precondition(
            inputs.ndim == 2,
            "Mistral5TextModel expects 2D [batch, seq] tokens, got shape \(inputs.shape)")
        let x = embedTokens(inputs)
        return broadcast(
            x[.ellipsis, .newAxis, 0...], to: [x.dim(0), x.dim(1), numResiduals, x.dim(2)])
    }

    /// Mixes the residual streams into normalized hidden states.
    func readout(_ streams: MLXArray) -> MLXArray {
        norm(wideResidualReadout(streams))
    }
}

public final class Mistral5TextModel: Module, LLMModel, KVCacheDimensionProvider {
    public let configuration: Mistral5TextConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var kvCacheStart: KVCacheStart { .deferred }

    @ModuleInfo(key: "model") public var model: Mistral5TextInnerModel
    @ModuleInfo(key: "lm_head") public var lmHead: Mistral5OutputProjection

    public init(_ configuration: Mistral5TextConfiguration) {
        self.configuration = configuration
        self.vocabularySize = configuration.vocabSize
        self.kvHeads = Array(repeating: 1, count: configuration.numHiddenLayers)
        self._model.wrappedValue = Mistral5TextInnerModel(configuration)
        self._lmHead.wrappedValue = Mistral5OutputProjection(
            configuration.hiddenSize, configuration.vocabSize, bias: false)
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwardWithPaddingMask(inputs, cache: cache, paddingMask: nil)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        LMOutput(
            logits: forwardWithPaddingMask(input.tokens, cache: cache, paddingMask: input.mask))
    }

    public func nextTokenLogits(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let hidden = model(input.tokens, cache: cache, paddingMask: input.mask)
        return LMOutput(logits: lmHead(hidden[0..., (-1)..., 0...]))
    }

    public func forwardWithPaddingMask(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        paddingMask: MLXArray?
    ) -> MLXArray {
        let hidden = model(inputs, cache: cache, paddingMask: paddingMask)
        return lmHead(hidden)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        model.layers.map { layer in
            layer.isLinear ? ArraysCache(size: 2) : KVCacheSimple()
        }
    }

    public func makeCache() -> [KVCache] {
        model.layers.map { layer in
            layer.isLinear ? ArraysCache(size: 2) : KVCacheSimple()
        }
    }
}

extension Mistral5TextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Mistral5TextModel {
    public var toolCallFormat: ToolCallFormat? { .mistral }

    public var reasoningConfig: ReasoningConfig? {
        ReasoningConfig(
            startDelimiter: "[THINK]",
            endDelimiter: "[/THINK]",
            promptStrategy: .alwaysOn,
            isSpecialToken: true,
            implicitEndDelimiters: ["[TOOL_CALLS]"]
        )
    }
}
