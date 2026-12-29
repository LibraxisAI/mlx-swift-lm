import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Linear matching single-token GEMV accumulation for short verification blocks.
public class Mistral5Linear: Linear {
    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        // One token per row is a plain GEMM that reads the weights once for all rows.
        if x.ndim != 3 || x.dim(1) > 8 || x.dim(1) == 1 {
            return super.callAsFunction(x)
        }
        let b = x.dim(0)
        let n = x.dim(1)
        let d = x.dim(2)
        if Device.defaultDevice() == .cpu || d >= 16 * weight.dim(0) {
            let flat = x.reshaped(b * n, 1, d)
            let rows = (0 ..< (b * n)).map { i in super.callAsFunction(flat[i ..< (i + 1)]) }
            return concatenated(rows, axis: 0).reshaped(b, n, -1)
        }
        let rows = MLXArray.zeros([b, n], dtype: .uint32)
        let out = gatherMM(x[.ellipsis, .newAxis, 0...], weight.transposed(), rhsIndices: rows)
            .squeezed(axis: -2)
        if let bias {
            return out + bias
        }
        return out
    }
}

/// E4M3 FP8 round-trip using a power-of-two scale per block.
public func roundFP8(
    _ x: MLXArray,
    groupSize: Int = 32,
    scale: MLXArray? = nil
) -> MLXArray {
    let blocks = x.asType(.float32).reshaped(Array(x.shape.dropLast()) + [-1, groupSize])
    let blockScale: MLXArray
    if let scale {
        blockScale = scale[.ellipsis, .newAxis]
    } else {
        let amax = max(abs(blocks), axis: -1)
        let floor = Float.leastNormalMagnitude
        let exponent = ceil(log2(maximum(amax / Float(448.0), floor)))
        blockScale = pow(Float(2.0), exponent)[.ellipsis, .newAxis]
    }
    let values = toFP8(clip(blocks / blockScale, min: Float(-448.0), max: Float(448.0)))
    return (fromFP8(values, dtype: .float32) * blockScale).reshaped(x.shape).asType(x.dtype)
}

/// Matches the 64-key MQA tile, rounding probabilities before multiplying V.
func singleTileAttention(
    q: MLXArray,
    k: MLXArray,
    v: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
) -> MLXArray {
    let n = q.dim(1)
    let dim = q.dim(3)
    let length = k.dim(2)
    let qf = q.swappedAxes(1, 2).asType(.float32)
    let scaleLog2e = pow(Float(dim), -0.5) * Float(log2(M_E))
    var scores = matmul(qf, k.asType(.float32).swappedAxes(-1, -2)) * scaleLog2e

    switch mask {
    case .causal:
        let causal =
            MLXArray(Int32(0) ..< Int32(length))[.newAxis, 0...]
            .<= MLXArray(Int32(length - n) ..< Int32(length))[0..., .newAxis]
        scores = which(causal, scores, MLXArray(-Float.infinity))
    case .array(let maskArray):
        if maskArray.dtype == .bool {
            scores = which(maskArray, scores, MLXArray(-Float.infinity))
        } else {
            scores = scores + maskArray
        }
    case .none:
        break
    default:
        break
    }

    var maximumScore = max(scores, axis: -1, keepDims: true)
    maximumScore = which(isFinite(maximumScore), maximumScore, MLXArray(Float(0)))
    let weights = exp((scores - maximumScore) * Float(log(2.0)))
    let values = matmul(weights.asType(q.dtype).asType(.float32), v.asType(.float32))
    let denom = maximum(Float(1.0), weights.sum(axis: -1, keepDims: true))
    return (values / denom).asType(q.dtype).swappedAxes(1, 2)
}

private final class KeyValidityBox: @unchecked Sendable {
    let value: MLXArray
    init(_ value: MLXArray) { self.value = value }
}

private final class KeyValidityStore: @unchecked Sendable {
    private let lock = NSLock()
    private let table = NSMapTable<AnyObject, KeyValidityBox>.weakToStrongObjects()

    func get(_ cache: AnyObject) -> MLXArray? {
        lock.lock()
        defer { lock.unlock() }
        return table.object(forKey: cache)?.value
    }

    func set(_ value: MLXArray, for cache: AnyObject) {
        lock.lock()
        defer { lock.unlock() }
        table.setObject(KeyValidityBox(value), forKey: cache)
    }
}

private let keyValidityStore = KeyValidityStore()

private func resolveKeyValidity(
    cache: KVCache?,
    paddingMask: MLXArray?,
    batch: Int,
    n: Int,
    length: Int
) -> MLXArray? {
    let cacheObj = cache as AnyObject?
    let previous = cacheObj.flatMap { keyValidityStore.get($0) }
    guard paddingMask != nil || previous != nil else { return nil }

    let currentMask =
        paddingMask?.asType(.bool) ?? MLXArray.ones([batch, n], dtype: .bool)
    let valid: MLXArray
    if currentMask.dim(1) >= length {
        valid = currentMask[0..., (-length)...]
    } else {
        let prefix = length - n
        let prefixMask =
            previous.map { $0[0..., ..<prefix] } ?? MLXArray.ones([batch, prefix], dtype: .bool)
        valid = concatenated([prefixMask, currentMask[0..., (-n)...]], axis: 1)
    }
    if let cacheObj {
        keyValidityStore.set(valid, for: cacheObj)
    }
    return valid
}

public final class Mistral5Indexer: Module {
    public let heads: Int
    public let dim: Int
    public let fp8: Bool

    @ModuleInfo(key: "q_input_norm") public var qInputNorm: LayerNorm
    @ModuleInfo(key: "wq_b") public var wqB: Mistral5Linear
    @ModuleInfo(key: "wk") public var wk: Mistral5Linear
    @ModuleInfo(key: "k_norm") public var kNorm: LayerNorm
    @ModuleInfo(key: "weights_proj") public var weightsProj: Mistral5Linear

    public init(_ config: Mistral5TextConfiguration) {
        let d = config.hiddenSize
        let args = config.dsa
        self.heads = args.nHeads
        self.dim = args.headDim
        self.fp8 = args.fp8Indexer
        self._qInputNorm.wrappedValue = LayerNorm(dimensions: d, eps: args.normEps)
        self._wqB.wrappedValue = Mistral5Linear(d, heads * dim, bias: false)
        self._wk.wrappedValue = Mistral5Linear(d, dim, bias: false)
        self._kNorm.wrappedValue = LayerNorm(dimensions: dim, eps: args.normEps)
        self._weightsProj.wrappedValue = Mistral5Linear(d, heads, bias: false)
        super.init()
    }

    public func keys(_ x: MLXArray) -> MLXArray {
        let k = kNorm(wk(x))
        return fp8 ? roundFP8(k, groupSize: dim) : k
    }

    public func callAsFunction(_ x: MLXArray, keys: MLXArray) -> MLXArray {
        var q = wqB(qInputNorm(x)).reshaped(x.dim(0), x.dim(1), heads, dim)
        if fp8 {
            q = roundFP8(q, groupSize: dim)
        }
        let scores = MLXNN.relu(matmul(q, keys.swappedAxes(-1, -2)))
        let weights =
            weightsProj(x).asType(.float32) * pow(Float(dim * heads), -0.5)
        return (scores * weights[.ellipsis, .newAxis]).sum(axis: 2)
    }
}

/// NoPE multi-query sparse attention packing `[k, index_k]` into one KV cache.
public final class Mistral5SparseAttention: Module {
    public let heads: Int
    public let dim: Int
    public let topk: Int
    public let fp8: Bool

    @ModuleInfo(key: "wq") public var wq: Mistral5Linear
    @ModuleInfo(key: "wk") public var wk: Mistral5Linear
    @ModuleInfo(key: "wv") public var wv: Mistral5Linear
    @ModuleInfo(key: "wo") public var wo: Mistral5Linear
    @ModuleInfo(key: "indexer") public var indexer: Mistral5Indexer

    public init(_ config: Mistral5TextConfiguration) {
        let d = config.hiddenSize
        self.heads = config.numAttentionHeads
        self.dim = config.headDim
        self.topk = config.dsa.topk
        self.fp8 = config.dsa.fp8KVCache
        self._wq.wrappedValue = Mistral5Linear(d, heads * dim, bias: false)
        self._wk.wrappedValue = Mistral5Linear(d, dim, bias: false)
        self._wv.wrappedValue = Mistral5Linear(d, dim, bias: false)
        self._wo.wrappedValue = Mistral5Linear(heads * dim, d, bias: false)
        self._indexer.wrappedValue = Mistral5Indexer(config)
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        cache: KVCache? = nil,
        paddingMask: MLXArray? = nil
    ) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        let q = wq(x).reshaped(b, n, heads, dim)
        var k = wk(x)
        var v = wv(x)
        if fp8 {
            k = roundFP8(k, groupSize: 128)
            v = roundFP8(v, groupSize: 128)
        }
        // Pack index keys beside MQA keys so cache updates keep them aligned.
        var packedK = concatenated([k, indexer.keys(x)], axis: -1)[0..., .newAxis, 0..., 0...]
        var packedV = v[0..., .newAxis, 0..., 0...]

        let mask = createAttentionMask(h: x, cache: cache)
        if let cache {
            (packedK, packedV) = cache.update(keys: packedK, values: packedV)
        }

        let kvParts = split(packedK, indices: [dim], axis: -1)
        let rawK = kvParts[0]
        let indexK = kvParts[1]
        let validKeys = resolveKeyValidity(
            cache: cache, paddingMask: paddingMask, batch: b, n: n, length: rawK.dim(2))

        let y = attendBlock(
            x: x,
            q: q,
            k: rawK,
            v: packedV,
            indexK: indexK,
            mask: mask,
            validKeys: validKeys
        )
        return wo(y.reshaped(b, n, -1))
    }

    /// Projects all rows together, then lets each row attend its own KV history.
    func cbv2Forward(
        _ x: MLXArray, attentionCache: any CBv2AttendingLayerCache
    ) -> MLXArray {
        guard let cache = attentionCache as? any CBv2Qwen4GatheredCache else {
            preconditionFailure(
                "Mistral 5 CBv2 attention needs a cache that can update KV without attending, "
                    + "got \(type(of: attentionCache))")
        }
        let b = x.dim(0)
        let n = x.dim(1)
        let q = wq(x).reshaped(b, n, heads, dim)
        var k = wk(x)
        var v = wv(x)
        if fp8 {
            k = roundFP8(k, groupSize: 128)
            v = roundFP8(v, groupSize: 128)
        }
        let packedK = concatenated([k, indexer.keys(x)], axis: -1)[0..., .newAxis, 0..., 0...]
        let packedV = v[0..., .newAxis, 0..., 0...]

        // A CBv2 row stores K and V in one dtype; promote mismatches to FP32 so neither narrows.
        let storageType: DType = packedK.dtype == packedV.dtype ? packedK.dtype : .float32
        let storedK = packedK.dtype == storageType ? packedK : packedK.asType(storageType)
        let storedV = packedV.dtype == storageType ? packedV : packedV.asType(storageType)
        let views = cache.updateKVAndAdvanceOffsets(keys: storedK, values: storedV)
        precondition(views.count == b, "Mistral 5 CBv2 attention row count mismatch")

        let mask: MLXFast.ScaledDotProductAttentionMaskMode = n > 1 ? .causal : .none
        let rows = views.enumerated().map { row, view -> MLXArray in
            let rowK =
                view.keys.dtype == packedK.dtype ? view.keys : view.keys.asType(packedK.dtype)
            let rowV =
                view.values.dtype == packedV.dtype
                ? view.values : view.values.asType(packedV.dtype)
            let kvParts = split(rowK, indices: [dim], axis: -1)
            return attendBlock(
                x: b == 1 ? x : x[row ..< (row + 1)],
                q: b == 1 ? q : q[row ..< (row + 1)],
                k: kvParts[0],
                v: rowV,
                indexK: kvParts[1],
                mask: mask,
                validKeys: nil
            )
        }
        let y = b == 1 ? rows[0] : concatenated(rows, axis: 0)
        return wo(y.reshaped(b, n, -1))
    }

    /// Runs blocks of 2 to 8 tokens one query at a time to match single-token decode.
    private func attendBlock(
        x: MLXArray,
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        indexK: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        validKeys: MLXArray?
    ) -> MLXArray {
        let n = x.dim(1)
        guard n > 1 && n <= 8 else {
            return attend(
                x: x, q: q, k: k, v: v, indexK: indexK, mask: mask, validKeys: validKeys)
        }
        let offset = k.dim(2) - n
        var parts: [MLXArray] = []
        parts.reserveCapacity(n)
        for i in 0 ..< n {
            let end = offset + i + 1
            let visible: MLXFast.ScaledDotProductAttentionMaskMode
            if case .array(let maskArray) = mask {
                visible = .array(maskArray[.ellipsis, i ..< (i + 1), ..<end])
            } else {
                visible = .none
            }
            parts.append(
                attend(
                    x: x[0..., i ..< (i + 1)],
                    q: q[0..., i ..< (i + 1)],
                    k: k[0..., 0..., ..<end],
                    v: v[0..., 0..., ..<end],
                    indexK: indexK[0..., 0..., ..<end],
                    mask: visible,
                    validKeys: validKeys?[0..., ..<end]
                )
            )
        }
        return concatenated(parts, axis: 1)
    }

    private func attend(
        x: MLXArray,
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        indexK: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        validKeys: MLXArray?
    ) -> MLXArray {
        let qLen = q.dim(1)
        let kLen = k.dim(2)
        let scale = pow(Float(dim), -0.5)

        if kLen <= topk {
            var effectiveMask = mask
            if let validKeys {
                let padding = validKeys[0..., .newAxis, .newAxis, 0...]
                switch mask {
                case .causal:
                    let causal = createCausalMask(n: qLen, offset: kLen - qLen)
                    effectiveMask = .array(causal & padding)
                case .array(let maskArray):
                    effectiveMask = .array(maskArray & padding)
                case .none:
                    effectiveMask = .array(padding)
                default:
                    effectiveMask = .array(padding)
                }
            }
            if qLen > 8 && kLen <= 64 && q.dtype == .bfloat16 {
                return singleTileAttention(q: q, k: k, v: v, mask: effectiveMask)
            }
            return MLXFast.scaledDotProductAttention(
                queries: q.swappedAxes(1, 2),
                keys: k,
                values: v,
                scale: scale,
                mask: effectiveMask
            ).swappedAxes(1, 2)
        }

        let offset = kLen - qLen
        var parts: [MLXArray] = []
        let chunkSize = 32
        var start = 0
        while start < qLen {
            let end = min(start + chunkSize, qLen)
            var scores = indexer(x[0..., start ..< end], keys: indexK)
            var visible: MLXArray
            switch mask {
            case .array(let maskArray):
                visible =
                    maskArray.ndim == 4
                    ? maskArray[0..., 0, start ..< end, 0...]
                    : maskArray[start ..< end, 0...]
            default:
                let keyPositions = MLXArray(Int32(0) ..< Int32(kLen))[.newAxis, 0...]
                let queryPositions = MLXArray(Int32(offset + start) ..< Int32(offset + end))[
                    0..., .newAxis]
                visible = lessEqual(keyPositions, queryPositions)
            }
            if let validKeys {
                visible = visible & validKeys[0..., .newAxis, 0...]
            }
            scores = which(visible, scores, MLXArray(-Float.infinity))
            let ids = stopGradient(
                argPartition(-scores, kth: topk - 1, axis: -1)[.ellipsis, ..<topk])
            let valid = takeAlong(scores, ids, axis: -1) .!= MLXArray(-Float.infinity)
            let gatheredK = takeAlong(k, ids[.ellipsis, .newAxis], axis: 2)
            let gatheredV = takeAlong(v, ids[.ellipsis, .newAxis], axis: 2)
            parts.append(
                MLXFast.scaledDotProductAttention(
                    queries: q[0..., start ..< end],
                    keys: gatheredK,
                    values: gatheredV,
                    scale: scale,
                    mask: .array(valid[0..., 0..., .newAxis, 0...])
                )
            )
            start = end
        }
        return concatenated(parts, axis: 1)
    }
}
