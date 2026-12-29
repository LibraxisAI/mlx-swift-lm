import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Output projection returning FP32 logits from model-dtype weights.
public final class Mistral5OutputProjection: Mistral5Linear {
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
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
        let mixerInput = attentionNorm(attentionConnection.read(streams))
        let mixerOutput: MLXArray
        if let gdp = attention as? Mistral5GatedDeltaProduct {
            mixerOutput = gdp(
                mixerInput, cache: cache as? ArraysCache, paddingMask: paddingMask)
        } else if let attn = attention as? Mistral5SparseAttention {
            mixerOutput = attn(mixerInput, cache: cache, paddingMask: paddingMask)
        } else {
            fatalError("Unexpected Mistral 5 mixer module: \(type(of: attention))")
        }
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
        let x = embedTokens(inputs)
        let b = x.dim(0)
        let n = x.dim(1)
        let d = x.dim(2)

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

        var streams = broadcast(
            x[.ellipsis, .newAxis, 0...], to: [b, n, numResiduals, d])
        if let cache {
            precondition(
                cache.count == layers.count,
                "Cache length (\(cache.count)) must match layer count (\(layers.count))"
            )
        }
        for (i, layer) in layers.enumerated() {
            streams = layer(streams, cache: cache?[i], paddingMask: resolvedMask)
        }
        return norm(wideResidualReadout(streams))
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
}
