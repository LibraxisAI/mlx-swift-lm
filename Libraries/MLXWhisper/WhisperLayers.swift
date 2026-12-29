import Foundation
import MLX
import MLXFast
import MLXNN

// MARK: - Attention

/// Multi-head attention shared by encoder self-attention and decoder self/cross-attention.
/// Whisper omits the bias on `k_proj`; all other projections carry bias.
final class WhisperAttention: Module {
    let embedDim: Int
    let numHeads: Int
    let headDim: Int
    let scaling: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(embedDim: Int, numHeads: Int) {
        self.embedDim = embedDim
        self.numHeads = numHeads
        self.headDim = embedDim / numHeads
        self.scaling = pow(Float(headDim), -0.5)

        self._qProj.wrappedValue = Linear(embedDim, embedDim, bias: true)
        self._kProj.wrappedValue = Linear(embedDim, embedDim, bias: false)
        self._vProj.wrappedValue = Linear(embedDim, embedDim, bias: true)
        self._outProj.wrappedValue = Linear(embedDim, embedDim, bias: true)
    }

    func callAsFunction(
        _ hidden: MLXArray,
        keyValueInput: MLXArray,
        cachedKeys: inout MLXArray?,
        cachedValues: inout MLXArray?,
        cacheOffset: inout Int,
        maxCacheLength: Int,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) -> MLXArray {
        let B = hidden.shape[0]
        let Tq = hidden.shape[1]

        let q = qProj(hidden).reshaped([B, Tq, numHeads, headDim]).transposed(0, 2, 1, 3)

        let Tnew = keyValueInput.shape[1]
        let newK =
            kProj(keyValueInput).reshaped([B, Tnew, numHeads, headDim]).transposed(0, 2, 1, 3)
        let newV =
            vProj(keyValueInput).reshaped([B, Tnew, numHeads, headDim]).transposed(0, 2, 1, 3)

        let prev = cacheOffset
        let next = prev + Tnew
        if cachedKeys == nil || next > (cachedKeys?.shape[2] ?? 0) {
            let allocLen = max(maxCacheLength, next)
            let newBufK = MLXArray.zeros([B, numHeads, allocLen, headDim], dtype: newK.dtype)
            let newBufV = MLXArray.zeros([B, numHeads, allocLen, headDim], dtype: newV.dtype)
            if prev > 0, let oldK = cachedKeys, let oldV = cachedValues {
                newBufK[0..., 0..., 0 ..< prev, 0...] = oldK[0..., 0..., 0 ..< prev, 0...]
                newBufV[0..., 0..., 0 ..< prev, 0...] = oldV[0..., 0..., 0 ..< prev, 0...]
            }
            cachedKeys = newBufK
            cachedValues = newBufV
        }
        cachedKeys![0..., 0..., prev ..< next, 0...] = newK
        cachedValues![0..., 0..., prev ..< next, 0...] = newV
        cacheOffset = next

        let keys = cachedKeys![0..., 0..., 0 ..< next, 0...]
        let values = cachedValues![0..., 0..., 0 ..< next, 0...]

        let attn = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: keys,
            values: values,
            scale: scaling,
            mask: mask
        )

        let merged = attn.transposed(0, 2, 1, 3).reshaped([B, Tq, embedDim])
        return outProj(merged)
    }

    func callAsFunction(
        _ hidden: MLXArray,
        keyValueInput: MLXArray,
        cachedKeys: MLXArray? = nil,
        cachedValues: MLXArray? = nil,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
    ) -> (MLXArray, MLXArray, MLXArray) {
        let B = hidden.shape[0]
        let Tq = hidden.shape[1]

        let q = qProj(hidden).reshaped([B, Tq, numHeads, headDim]).transposed(0, 2, 1, 3)

        let keys: MLXArray
        let values: MLXArray
        if let cachedKeys, let cachedValues {
            let Tnew = keyValueInput.shape[1]
            let newK =
                kProj(keyValueInput).reshaped([B, Tnew, numHeads, headDim]).transposed(0, 2, 1, 3)
            let newV =
                vProj(keyValueInput).reshaped([B, Tnew, numHeads, headDim]).transposed(0, 2, 1, 3)
            keys = MLX.concatenated([cachedKeys, newK], axis: 2)
            values = MLX.concatenated([cachedValues, newV], axis: 2)
        } else {
            let Tk = keyValueInput.shape[1]
            keys = kProj(keyValueInput).reshaped([B, Tk, numHeads, headDim]).transposed(0, 2, 1, 3)
            values =
                vProj(keyValueInput).reshaped([B, Tk, numHeads, headDim]).transposed(0, 2, 1, 3)
        }

        let attn = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: keys,
            values: values,
            scale: scaling,
            mask: mask
        )

        let merged = attn.transposed(0, 2, 1, 3).reshaped([B, Tq, embedDim])
        return (outProj(merged), keys, values)
    }
}

// MARK: - Encoder

final class WhisperEncoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: WhisperAttention
    @ModuleInfo(key: "self_attn_layer_norm") var selfAttnLayerNorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm

    init(config: WhisperConfig) {
        let d = config.dModel
        self._selfAttn.wrappedValue = WhisperAttention(
            embedDim: d,
            numHeads: config.encoderAttentionHeads
        )
        self._selfAttnLayerNorm.wrappedValue = LayerNorm(dimensions: d)
        self._fc1.wrappedValue = Linear(d, config.encoderFfnDim, bias: true)
        self._fc2.wrappedValue = Linear(config.encoderFfnDim, d, bias: true)
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: d)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var residual = x
        var h = selfAttnLayerNorm(x)
        let (attnOut, _, _) = selfAttn(h, keyValueInput: h)
        h = residual + attnOut

        residual = h
        h = finalLayerNorm(h)
        h = gelu(fc1(h))
        h = fc2(h)
        return residual + h
    }
}

final class WhisperEncoder: Module {
    let config: WhisperConfig

    @ModuleInfo(key: "conv1") var conv1: Conv1d
    @ModuleInfo(key: "conv2") var conv2: Conv1d
    @ModuleInfo(key: "embed_positions") var embedPositions: Embedding
    @ModuleInfo(key: "layers") var layers: [WhisperEncoderLayer]
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm

    init(config: WhisperConfig) {
        self.config = config
        let d = config.dModel
        self._conv1.wrappedValue = Conv1d(
            inputChannels: config.numMelBins,
            outputChannels: d,
            kernelSize: 3,
            stride: 1,
            padding: 1
        )
        self._conv2.wrappedValue = Conv1d(
            inputChannels: d,
            outputChannels: d,
            kernelSize: 3,
            stride: 2,
            padding: 1
        )
        self._embedPositions.wrappedValue = Embedding(
            embeddingCount: config.maxSourcePositions,
            dimensions: d
        )
        self._layers.wrappedValue = (0 ..< config.encoderLayers).map { _ in
            WhisperEncoderLayer(config: config)
        }
        self._layerNorm.wrappedValue = LayerNorm(dimensions: d)
    }

    func callAsFunction(_ inputFeatures: MLXArray) -> MLXArray {
        var h = gelu(conv1(inputFeatures.asType(conv1.weight.dtype)))
        h = gelu(conv2(h))
        let seqLen = h.shape[1]
        h = h + embedPositions.weight[0 ..< seqLen]
        for layer in layers {
            h = layer(h)
        }
        return layerNorm(h)
    }
}

// MARK: - Decoder

struct WhisperLayerCache {
    var selfKeys: MLXArray? = nil
    var selfValues: MLXArray? = nil
    var selfOffset: Int = 0
    var crossKeys: MLXArray? = nil
    var crossValues: MLXArray? = nil
}

final class WhisperDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: WhisperAttention
    @ModuleInfo(key: "self_attn_layer_norm") var selfAttnLayerNorm: LayerNorm
    @ModuleInfo(key: "encoder_attn") var encoderAttn: WhisperAttention
    @ModuleInfo(key: "encoder_attn_layer_norm") var encoderAttnLayerNorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm

    init(config: WhisperConfig) {
        let d = config.dModel
        self._selfAttn.wrappedValue = WhisperAttention(
            embedDim: d,
            numHeads: config.decoderAttentionHeads
        )
        self._selfAttnLayerNorm.wrappedValue = LayerNorm(dimensions: d)
        self._encoderAttn.wrappedValue = WhisperAttention(
            embedDim: d,
            numHeads: config.decoderAttentionHeads
        )
        self._encoderAttnLayerNorm.wrappedValue = LayerNorm(dimensions: d)
        self._fc1.wrappedValue = Linear(d, config.decoderFfnDim, bias: true)
        self._fc2.wrappedValue = Linear(config.decoderFfnDim, d, bias: true)
        self._finalLayerNorm.wrappedValue = LayerNorm(dimensions: d)
    }

    func callAsFunction(
        _ x: MLXArray,
        encoderHidden: MLXArray,
        selfMask: MLXFast.ScaledDotProductAttentionMaskMode,
        maxCacheLength: Int,
        cache: inout WhisperLayerCache
    ) -> MLXArray {
        var residual = x
        var h = selfAttnLayerNorm(x)
        let selfOut = selfAttn(
            h,
            keyValueInput: h,
            cachedKeys: &cache.selfKeys,
            cachedValues: &cache.selfValues,
            cacheOffset: &cache.selfOffset,
            maxCacheLength: maxCacheLength,
            mask: selfMask
        )
        h = residual + selfOut

        residual = h
        h = encoderAttnLayerNorm(h)
        let (crossOut, crossK, crossV): (MLXArray, MLXArray, MLXArray)
        if let cachedCrossK = cache.crossKeys, let cachedCrossV = cache.crossValues {
            let B = h.shape[0]
            let Tq = h.shape[1]
            let q = encoderAttn.qProj(h)
                .reshaped([B, Tq, encoderAttn.numHeads, encoderAttn.headDim])
                .transposed(0, 2, 1, 3)
            let attn = MLXFast.scaledDotProductAttention(
                queries: q,
                keys: cachedCrossK,
                values: cachedCrossV,
                scale: encoderAttn.scaling,
                mask: .none
            )
            let merged = attn.transposed(0, 2, 1, 3).reshaped([B, Tq, encoderAttn.embedDim])
            crossOut = encoderAttn.outProj(merged)
            crossK = cachedCrossK
            crossV = cachedCrossV
        } else {
            (crossOut, crossK, crossV) = encoderAttn(
                h,
                keyValueInput: encoderHidden,
                cachedKeys: nil,
                cachedValues: nil,
                mask: .none
            )
        }
        cache.crossKeys = crossK
        cache.crossValues = crossV
        h = residual + crossOut

        residual = h
        h = finalLayerNorm(h)
        h = gelu(fc1(h))
        h = fc2(h)
        return residual + h
    }

    /// Run one uncached full-sequence pass over `tokens` against `encoderHidden`,
    /// capturing pre-softmax cross-attention `[T, frames]` (`Float32`) for each
    /// head in `selectedHeads`.
    func forwardCapturingCrossQK(
        _ x: MLXArray,
        encoderHidden: MLXArray,
        selfMask: MLXFast.ScaledDotProductAttentionMaskMode,
        selectedHeads: [Int],
        contentFrames: Int,
        computeHiddenOutput: Bool
    ) -> (hidden: MLXArray, captured: [MLXArray]) {
        var residual = x
        var h = selfAttnLayerNorm(x)
        let (selfOut, _, _) = selfAttn(
            h,
            keyValueInput: h,
            cachedKeys: nil,
            cachedValues: nil,
            mask: selfMask
        )
        h = residual + selfOut

        residual = h
        let crossIn = encoderAttnLayerNorm(h)
        let B = crossIn.shape[0]
        let Tq = crossIn.shape[1]
        let Tk = encoderHidden.shape[1]
        let q = encoderAttn.qProj(crossIn)
            .reshaped([B, Tq, encoderAttn.numHeads, encoderAttn.headDim])
            .transposed(0, 2, 1, 3)
        let k = encoderAttn.kProj(encoderHidden)
            .reshaped([B, Tk, encoderAttn.numHeads, encoderAttn.headDim])
            .transposed(0, 2, 1, 3)

        var captured: [MLXArray] = []
        if !selectedHeads.isEmpty {
            let frames = min(Tk, contentFrames)
            captured.reserveCapacity(selectedHeads.count)
            for headIndex in selectedHeads {
                let qHead = q[0, headIndex, 0..., 0...].asType(.float32)
                let kHead = k[0, headIndex, 0 ..< frames, 0...].asType(.float32)
                let scores = matmul(qHead, kHead.transposed(1, 0)) * encoderAttn.scaling
                captured.append(scores)
            }
        }

        guard computeHiddenOutput else {
            return (residual, captured)
        }

        let v = encoderAttn.vProj(encoderHidden)
            .reshaped([B, Tk, encoderAttn.numHeads, encoderAttn.headDim])
            .transposed(0, 2, 1, 3)
        let attn = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: k,
            values: v,
            scale: encoderAttn.scaling,
            mask: .none
        )
        let merged = attn.transposed(0, 2, 1, 3).reshaped([B, Tq, encoderAttn.embedDim])
        h = residual + encoderAttn.outProj(merged)

        residual = h
        h = finalLayerNorm(h)
        h = gelu(fc1(h))
        h = fc2(h)
        return (residual + h, captured)
    }
}

final class WhisperDecoder: Module {
    let config: WhisperConfig

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embed_positions") var embedPositions: Embedding
    @ModuleInfo(key: "layers") var layers: [WhisperDecoderLayer]
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm

    init(config: WhisperConfig) {
        self.config = config
        let d = config.dModel
        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabSize,
            dimensions: d
        )
        self._embedPositions.wrappedValue = Embedding(
            embeddingCount: config.maxTargetPositions,
            dimensions: d
        )
        self._layers.wrappedValue = (0 ..< config.decoderLayers).map { _ in
            WhisperDecoderLayer(config: config)
        }
        self._layerNorm.wrappedValue = LayerNorm(dimensions: d)
    }

    func callAsFunction(
        tokens: MLXArray,
        startPosition: Int,
        encoderHidden: MLXArray,
        caches: inout [WhisperLayerCache]
    ) -> MLXArray {
        let Tnew = tokens.shape[1]
        let posIndices = MLXArray((startPosition ..< (startPosition + Tnew)).map { Int32($0) })
            .expandedDimensions(axis: 0)

        let selfMask: MLXFast.ScaledDotProductAttentionMaskMode
        if Tnew > 1 {
            let total = startPosition + Tnew
            selfMask = .array(causalMask(Tnew: Tnew, Ttotal: total, dtype: encoderHidden.dtype))
        } else {
            selfMask = .none
        }

        return self(
            tokens: tokens,
            positions: posIndices,
            encoderHidden: encoderHidden,
            selfMask: selfMask,
            caches: &caches
        )
    }

    /// Batched decoder step supporting per-slot position IDs (`[B, Tnew]` or `[1, Tnew]`)
    /// and an explicit self-attention mask for left-padded heterogeneous prompts.
    func callAsFunction(
        tokens: MLXArray,
        positions: MLXArray,
        encoderHidden: MLXArray,
        selfMask: MLXFast.ScaledDotProductAttentionMaskMode,
        maxCacheLength: Int? = nil,
        caches: inout [WhisperLayerCache]
    ) -> MLXArray {
        var h = embedTokens(tokens) + embedPositions(positions)
        let cacheLimit = maxCacheLength ?? config.maxTargetPositions

        for index in layers.indices {
            h = layers[index](
                h,
                encoderHidden: encoderHidden,
                selfMask: selfMask,
                maxCacheLength: cacheLimit,
                cache: &caches[index]
            )
        }
        return layerNorm(h)
    }

    /// Additive causal mask `[B, 1, maxLen, maxLen]` for left-padded batched prefill.
    /// Padded query rows attend to themselves so softmax never produces NaN.
    static func leftPaddedPrefillMask(padLengths: [Int], maxLen: Int, dtype: DType) -> MLXArray {
        let batch = padLengths.count
        var values = [Float](repeating: -1e9, count: batch * maxLen * maxLen)
        for b in 0 ..< batch {
            let pad = padLengths[b]
            let batchBase = b * maxLen * maxLen
            for q in 0 ..< maxLen {
                let rowBase = batchBase + q * maxLen
                if q < pad {
                    values[rowBase + q] = 0.0
                } else {
                    for k in pad ... q {
                        values[rowBase + k] = 0.0
                    }
                }
            }
        }
        return MLXArray(values).reshaped([batch, 1, maxLen, maxLen]).asType(dtype)
    }

    /// Additive mask `[B, 1, 1, maxTotalLen]` hiding left-padded prefix keys during decode.
    static func leftPaddedDecodeMask(
        padLengths: [Int],
        maxTotalLen: Int,
        dtype: DType
    ) -> MLXArray {
        let batch = padLengths.count
        var values = [Float](repeating: 0.0, count: batch * maxTotalLen)
        for b in 0 ..< batch {
            let pad = min(padLengths[b], maxTotalLen)
            let base = b * maxTotalLen
            for k in 0 ..< pad {
                values[base + k] = -1e9
            }
        }
        return MLXArray(values).reshaped([batch, 1, 1, maxTotalLen]).asType(dtype)
    }

    func causalMask(Tnew: Int, Ttotal: Int, dtype: DType) -> MLXArray {
        let startPosition = Ttotal - Tnew
        let rows = MLXArray((0 ..< Tnew).map { Int32($0 + startPosition) }).expandedDimensions(
            axis: 1)
        let cols = MLXArray((0 ..< Ttotal).map(Int32.init)).expandedDimensions(axis: 0)
        let allowed = cols .<= rows
        let zero = MLXArray.zeros([Tnew, Ttotal], dtype: dtype)
        let negInf = MLXArray.full([Tnew, Ttotal], values: MLXArray(Float(-1e9)), dtype: dtype)
        return MLX.where(allowed, zero, negInf)
    }

    func projectToVocab(_ hidden: MLXArray) -> MLXArray {
        embedTokens.asLinear(hidden)
    }

    /// One uncached full-sequence pass returning stacked pre-softmax cross-attention
    /// `[alignmentHeads.count, T, min(E, contentFrames)]` (`Float32`) in `alignmentHeads` order.
    func alignmentQK(
        tokens: MLXArray,
        encoderHidden: MLXArray,
        alignmentHeads: [(layer: Int, head: Int)],
        contentFrames: Int
    ) -> MLXArray? {
        let seqLen = tokens.shape[1]
        let encoderFrames = encoderHidden.shape[1]
        guard !alignmentHeads.isEmpty, seqLen > 0, seqLen <= config.maxTargetPositions,
            contentFrames > 0, encoderFrames > 0
        else {
            return nil
        }
        var maxLayer = -1
        var slotsByLayer: [Int: [(slot: Int, head: Int)]] = [:]
        for (slot, pair) in alignmentHeads.enumerated() {
            guard pair.layer >= 0, pair.layer < layers.count,
                pair.head >= 0, pair.head < config.decoderAttentionHeads
            else {
                return nil
            }
            if pair.layer > maxLayer { maxLayer = pair.layer }
            slotsByLayer[pair.layer, default: []].append((slot, pair.head))
        }
        guard maxLayer >= 0 else { return nil }

        let posIndices = MLXArray((0 ..< seqLen).map(Int32.init))
        let positions = embedPositions(posIndices).expandedDimensions(axis: 0)
        var h = embedTokens(tokens) + positions

        let selfMask: MLXFast.ScaledDotProductAttentionMaskMode =
            seqLen > 1
            ? .array(causalMask(Tnew: seqLen, Ttotal: seqLen, dtype: h.dtype))
            : .none

        var capturedSlots = [MLXArray?](repeating: nil, count: alignmentHeads.count)
        for layerIndex in 0 ... maxLayer {
            let selected = slotsByLayer[layerIndex] ?? []
            let headIndices = selected.map(\.head)
            let needNextHidden = layerIndex < maxLayer
            let (nextHidden, captured) = layers[layerIndex].forwardCapturingCrossQK(
                h,
                encoderHidden: encoderHidden,
                selfMask: selfMask,
                selectedHeads: headIndices,
                contentFrames: contentFrames,
                computeHiddenOutput: needNextHidden
            )
            h = nextHidden
            for ((slot, _), matrix) in zip(selected, captured) {
                capturedSlots[slot] = matrix
            }
        }

        var ordered: [MLXArray] = []
        ordered.reserveCapacity(alignmentHeads.count)
        for slot in capturedSlots {
            guard let matrix = slot else { return nil }
            ordered.append(matrix)
        }
        return MLX.stacked(ordered, axis: 0)
    }
}

// MARK: - Container

final class WhisperSubmodels: Module {
    @ModuleInfo(key: "encoder") var encoder: WhisperEncoder
    @ModuleInfo(key: "decoder") var decoder: WhisperDecoder

    init(config: WhisperConfig) {
        self._encoder.wrappedValue = WhisperEncoder(config: config)
        self._decoder.wrappedValue = WhisperDecoder(config: config)
    }
}
