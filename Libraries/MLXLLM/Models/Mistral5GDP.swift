import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let mistral5CausalSiLU4Compiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile {
    x, weight in
    let n = x.dim(1) - 3
    let w = weight[0..., 0..., 0].asType(.float32)
    let y =
        x[0..., 0 ..< n, 0...].asType(.float32) * w[0..., 0]
        + x[0..., 1 ..< (1 + n), 0...].asType(.float32) * w[0..., 1]
        + x[0..., 2 ..< (2 + n), 0...].asType(.float32) * w[0..., 2]
        + x[0..., 3 ..< (3 + n), 0...].asType(.float32) * w[0..., 3]
    return (y / (1 + exp(-y))).asType(x.dtype)
}

private let mistral5UnitNormCompiled: @Sendable (MLXArray) -> MLXArray = compile(
    shapeless: true
) { x in
    let v = x.asType(.float32)
    return (v * rsqrt((v * v).sum(axis: -1, keepDims: true) + 1e-6)).asType(x.dtype)
}

/// Depthwise causal filter and SiLU sharing a single FP32 accumulator.
func causalSiLU(_ x: MLXArray, weight: MLXArray) -> MLXArray {
    let width = weight.dim(1)
    if width == 4 {
        return mistral5CausalSiLU4Compiled(x, weight)
    }
    let n = x.dim(1) - width + 1
    let w = weight[0..., 0..., 0].asType(.float32)
    var y = x[0..., 0 ..< n, 0...].asType(.float32) * w[0..., 0]
    for i in 1 ..< width {
        y = y + x[0..., i ..< (i + n), 0...].asType(.float32) * w[0..., i]
    }
    return (y / (1 + exp(-y))).asType(x.dtype)
}

func unitNorm(_ x: MLXArray) -> MLXArray {
    mistral5UnitNormCompiled(x)
}

private final class Mistral5InverseKernelManager: Sendable {
    static let shared = Mistral5InverseKernelManager()

    let direct: MLXFast.MLXFastKernel?
    let blocked: MLXFast.MLXFastKernel?

    private init() {
        self.direct = MLXFast.metalKernel(
            name: "mistral5_direct_inverse",
            inputNames: ["a"],
            outputNames: ["out"],
            source: """
                    uint lane = thread_index_in_simdgroup;
                    uint offset = thread_position_in_grid.y * 4096;
                    uint col = thread_position_in_grid.x / 4;
                    uint part = lane % 4;
                    float vec[16];
                    for (ushort j = 0; j < 16; ++j) vec[j] = 0;
                    for (ushort i = 0; i < 64; ++i) {
                        float sum = 0;
                        auto row = a + offset + i * 64;
                        for (ushort j = 0; j < (i + 3) / 4; ++j)
                            sum += row[j * 4 + part] * vec[j];
                        sum += simd_shuffle_xor(sum, 1);
                        sum += simd_shuffle_xor(sum, 2);
                        if (part == i % 4) {
                            vec[i / 4] = float(i == col) - sum;
                            out[offset + i * 64 + col] = vec[i / 4];
                        }
                    }
                """
        )
        self.blocked = MLXFast.metalKernel(
            name: "mistral5_block_inverse",
            inputNames: ["a"],
            outputNames: ["out"],
            source: """
                    uint lane = thread_index_in_simdgroup;
                    uint offset = thread_position_in_grid.y * 4096;
                    uint col = thread_position_in_grid.x / 4;
                    uint part = lane % 4;
                    uint start = col / 16;
                    threadgroup float diag[1024];
                    float v[4][4];
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            v[i][j] = 0;
                    for (int i = 0; i < 16; i++) {
                        float s = 0;
                        auto row = a + offset + (start * 16 + i) * 64 + start * 16;
                        for (int j = 0; j < 4; j++)
                            s += row[4 * j + part] * v[start][j];
                        s += simd_shuffle_xor(s, 1);
                        s += simd_shuffle_xor(s, 2);
                        if (part == i % 4) {
                            float x = float(i == col % 16) - s;
                            v[start][i / 4] = x;
                            diag[start * 256 + i * 16 + col % 16] = x;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = start + 1; i < 4; i++) {
                        float tmp[4];
                        for (int r = 0; r < 4; r++) {
                            auto row = a + offset + (i * 16 + r * 4 + part) * 64;
                            float acc = 0;
                            for (uint j = start; j < i; j++) {
                                float s = 0;
                                for (int l = 0; l < 4; l++) {
                                    for (int t = 0; t < 4; t++)
                                        s += row[j * 16 + 4 * l + t] *
                                             simd_shuffle(v[j][l], ushort(lane / 4 * 4 + t));
                                }
                                acc += s;
                            }
                            tmp[r] = acc;
                        }
                        for (int r = 0; r < 4; r++) {
                            float s = 0;
                            for (int j = 0; j < 4; j++)
                                for (int t = 0; t < 4; t++)
                                    s += diag[i * 256 + (r * 4 + part) * 16 + j * 4 + t] *
                                         simd_shuffle(tmp[j], ushort(lane / 4 * 4 + t));
                            v[i][r] = -s;
                        }
                    }
                    for (int i = 0; i < 4; i++)
                        for (int r = 0; r < 4; r++)
                            out[offset + (i * 16 + r * 4 + part) * 64 + col] = v[i][r];
                """
        )
    }
}

/// Invert `I + L` using Metal direct/blocked forward substitution on GPU when eligible.
func mistral5UnitLowerInverse(_ lower: MLXArray) -> MLXArray {
    guard Device.defaultDevice() == .gpu,
        lower.ndim >= 3,
        lower.dim(-1) == 64,
        lower.dim(-2) == 64,
        lower.dtype == .float32,
        lower.size % 4096 == 0,
        let kernel =
            lower.dim(-3) == 24
            ? Mistral5InverseKernelManager.shared.direct
            : Mistral5InverseKernelManager.shared.blocked
    else {
        return portableUnitLowerInverse(lower)
    }
    return kernel(
        [contiguous(lower)],
        grid: (256, lower.size / 4096, 1),
        threadGroup: (256, 1, 1),
        outputShapes: [lower.shape],
        outputDTypes: [.float32]
    )[0]
}

/// Invert `I + L` for a strictly lower-triangular matrix `L` by block doubling in FP32.
func portableUnitLowerInverse(_ lower: MLXArray) -> MLXArray {
    let size = lower.dim(-1)
    let batch = Array(lower.shape.dropLast(2))
    var inv = MLXArray.ones(batch + [size, 1, 1], dtype: .float32)
    var width = 1
    while width < size {
        let side = 2 * width
        let blocks = size / side
        let tiles = lower.reshaped(batch + [blocks, side, blocks, side])
        let crossDiag = diagonal(tiles, axis1: -4, axis2: -2)
        let cross = crossDiag.movedAxis(source: -1, destination: -3)[
            .ellipsis, width..., ..<width]
        let paired = inv.reshaped(batch + [blocks, 2, width, width])
        let a = paired[.ellipsis, 0, 0..., 0...]
        let d = paired[.ellipsis, 1, 0..., 0...]
        let left = -matmul(matmul(d, cross), a)
        let top = concatenated([a, MLXArray.zeros(like: a)], axis: -1)
        let bottom = concatenated([left, d], axis: -1)
        inv = concatenated([top, bottom], axis: -2)
        width = side
    }
    return inv.squeezed(axis: -3)
}

/// Process 64 expanded Householder steps per tile, carrying FP32 recurrent state.
func mistral5GroupedUpdate(
    q: MLXArray,
    k: MLXArray,
    v: MLXArray,
    logDecay: MLXArray,
    beta: MLXArray,
    state: MLXArray,
    mask: MLXArray? = nil
) -> (MLXArray, MLXArray) {
    let b = k.dim(0)
    let length = k.dim(1)
    let heads = k.dim(2)
    let dk = k.dim(3)
    let dv = v.dim(3)
    let block = 64
    let pad = (block - (length % block)) % block
    let dtype = k.dtype

    var qIn = q
    var logDecayIn = logDecay
    var betaIn = beta
    if let mask {
        let m = mask.asType(.bool)
        betaIn = which(m[.ellipsis, .newAxis], betaIn, MLXArray(0, dtype: betaIn.dtype))
        logDecayIn = which(
            m[.ellipsis, .newAxis], logDecayIn, MLXArray(0, dtype: logDecayIn.dtype))
        qIn = which(m[.ellipsis, .newAxis, .newAxis], qIn, MLXArray(0, dtype: qIn.dtype))
    }

    func tile(_ x: MLXArray) -> MLXArray {
        let paddedX =
            pad > 0
            ? padded(x, widths: [0, [0, pad], 0, 0])
            : x
        return paddedX.reshaped(b, -1, block, heads, x.dim(-1)).transposed(1, 0, 3, 2, 4)
    }

    let qT = tile(qIn)
    let kT = tile(k)
    let vT = tile(v)
    let g = cumsum(tile(logDecayIn[.ellipsis, .newAxis]), axis: -2)
    let betaT = tile(betaIn[.ellipsis, .newAxis])

    // Clamp the unused upper triangle before exp to avoid overflow.
    let decay = exp(minimum(Float(0), g - g.swappedAxes(-1, -2)))
    let gain = exp(g)
    let kf = kT.asType(.float32)
    let kt = kf.swappedAxes(-1, -2)
    let lower = tril(matmul(kf, kt) * decay * betaT, k: -1)
    let inv = mistral5UnitLowerInverse(lower).asType(dtype)
    let w = matmul(inv, (kf * betaT * gain).asType(dtype))
    let u = matmul(inv, (vT * betaT).asType(dtype))
    let qf = qT.asType(.float32)
    let scores = tril(matmul(qf, kt) * decay).asType(dtype)
    let tail = exp(g[.ellipsis, (-1)..., 0...] - g)

    let invSqrtDk = pow(Float(dk), -0.5)
    var carry = state.asType(.float32)
    var outputs: [MLXArray] = []
    outputs.reserveCapacity(kT.dim(0))

    for i in 0 ..< kT.dim(0) {
        // Round the read of the previous state while keeping the carry in FP32.
        let h = carry.asType(dtype).asType(.float32).swappedAxes(-1, -2)
        let delta = u[i] - matmul(w[i].asType(.float32), h)
        let current = matmul(
            scores[i].asType(.float32),
            delta.asType(dtype).asType(.float32))
        let y = matmul(qf[i], h) * gain[i] + current
        outputs.append((y * invSqrtDk).asType(dtype))
        let weighted = (delta * tail[i]).asType(dtype).asType(.float32)
        carry =
            carry * gain[i, .ellipsis, (-1)..., 0...]
            + matmul(weighted.swappedAxes(-1, -2), kf[i])
    }

    let stacked = stacked(outputs, axis: 1).swappedAxes(2, 3)
    return (stacked.reshaped(b, -1, heads, dv)[0..., ..<length, 0..., 0...], carry)
}

/// Sequential reference recurrence used for short verification blocks (`n <= 8`).
func mistral5GatedDeltaOps(
    q: MLXArray,
    k: MLXArray,
    v: MLXArray,
    g: MLXArray,
    beta: MLXArray,
    state: MLXArray,
    mask: MLXArray? = nil
) -> (MLXArray, MLXArray) {
    let steps = q.dim(1)
    var carry = state.asType(.float32)
    var outputs: [MLXArray] = []
    outputs.reserveCapacity(steps)
    let boolMask = mask?.asType(.bool)

    for t in 0 ..< steps {
        let oldState = carry
        let decay = g[0..., t][.ellipsis, .newAxis, .newAxis]
        carry = carry * decay
        let kStep = k[0..., t][.ellipsis, .newAxis, 0...]
        let kvMem = (carry * kStep).sum(axis: -1)
        let delta = (v[0..., t] - kvMem) * beta[0..., t][.ellipsis, .newAxis]
        carry = carry + kStep * delta[.ellipsis, .newAxis]
        let qStep = q[0..., t][.ellipsis, .newAxis, 0...]
        let y = (carry * qStep).sum(axis: -1)
        if let boolMask {
            let m = boolMask[0..., t].expandedDimensions(axes: [1, 2, 3])
            carry = which(m, carry, oldState)
        }
        outputs.append(y.asType(q.dtype))
    }

    return (stacked(outputs, axis: 1), carry)
}

/// Each token decays the state once, applies `r` Householder updates, then reads it.
public final class Mistral5GatedDeltaProduct: Module {
    public let h: Int
    public let dk: Int
    public let dv: Int
    public let r: Int
    public let width: Int
    public let lowerBound: Float?
    public let eps: Float
    public let qSize: Int
    public let kSize: Int

    @ModuleInfo(key: "qkv") public var qkv: Mistral5Linear
    @ModuleInfo(key: "conv") public var conv: Conv1d
    @ModuleInfo(key: "wo_gate") public var woGate: Mistral5Linear
    @ModuleInfo(key: "w_decay") public var wDecay: Mistral5Linear
    @ModuleInfo(key: "w_beta") public var wBeta: Mistral5Linear
    @ModuleInfo(key: "wo") public var wo: Mistral5Linear
    @ParameterInfo(key: "A_log") public var aLog: MLXArray
    @ParameterInfo(key: "dt_bias") public var dtBias: MLXArray
    @ParameterInfo(key: "o_norm") public var oNorm: MLXArray

    public init(_ config: Mistral5TextConfiguration) {
        let args = config.gdp
        self.h = args.nQKHeads
        self.dk = args.qkHeadDim
        self.dv = args.vHeadDim
        self.r = args.numHouseholder
        self.width = args.convKernelSize
        self.lowerBound = args.decay.lowerBound
        self.eps = config.rmsNormEps
        let d = config.hiddenSize
        self.qSize = h * dk
        self.kSize = qSize * r
        let out = h * dv
        let channels = qSize + kSize + out * r

        self._qkv.wrappedValue = Mistral5Linear(d, channels, bias: false)
        self._conv.wrappedValue = Conv1d(
            inputChannels: channels,
            outputChannels: channels,
            kernelSize: width,
            groups: channels,
            bias: false
        )
        self._woGate.wrappedValue = Mistral5Linear(d, out, bias: false)
        self._wDecay.wrappedValue = Mistral5Linear(d, h, bias: false)
        self._wBeta.wrappedValue = Mistral5Linear(d, h * r, bias: false)
        self._aLog.wrappedValue = MLXArray.zeros([h])
        self._dtBias.wrappedValue = MLXArray.zeros([h])
        self._oNorm.wrappedValue = MLXArray.ones([out])
        self._wo.wrappedValue = Mistral5Linear(out, d, bias: false)
        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        cache: ArraysCache? = nil,
        paddingMask: MLXArray? = nil
    ) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)

        var mask = cache?.makeMask(N: n)
        if let paddingMask {
            let current = paddingMask[0..., (-n)...].asType(.bool)
            mask = mask.map { $0 & current } ?? current
        }

        var projectedQKV = qkv(x)
        if let mask {
            projectedQKV = which(
                mask[.ellipsis, .newAxis], projectedQKV, MLXArray(0, dtype: projectedQKV.dtype))
        }

        let history =
            cache?[0] ?? MLXArray.zeros([b, width - 1, projectedQKV.dim(-1)], dtype: x.dtype)
        let convInput = concatenated([history, projectedQKV], axis: 1)

        if let cache {
            let lengths = cache.currentLengths
            if lengths == nil && paddingMask == nil {
                cache[0] = contiguous(convInput[0..., n...])
            } else {
                // Keep the convolution window ending at the last real token.
                let end: MLXArray
                if paddingMask != nil, let mask {
                    let steps = MLXArray(Int32(1) ..< Int32(n + 1))[.newAxis, 0...]
                    end = max(which(mask, steps, MLXArray(Int32(0))), axis: 1)
                } else if let lengths {
                    end = clip(lengths, min: 0, max: n)
                } else {
                    end = MLXArray.full([b], values: MLXArray(Int32(n)))
                }
                let idx =
                    end[0..., .newAxis]
                    + MLXArray(Int32(0) ..< Int32(width - 1))[.newAxis, 0...]
                cache[0] = takeAlong(convInput, idx[.ellipsis, .newAxis], axis: 1)
            }
            cache.advance(n)
        }

        let convOut = causalSiLU(convInput, weight: conv.weight)
        let parts = split(convOut, indices: [qSize, qSize + kSize], axis: -1)
        var q = parts[0].reshaped(b, n, h, dk)
        var k = parts[1].reshaped(b, n, h, r, dk).swappedAxes(2, 3).flattened(start: 1, end: 2)
        let v = parts[2].reshaped(b, n, h, r, dv).swappedAxes(2, 3).flattened(start: 1, end: 2)

        let betaRaw = wBeta(x).reshaped(b, n, h, r).swappedAxes(2, 3).flattened(start: 1, end: 2)
        let beta = sigmoid(betaRaw.asType(.float32))
        var dt = wDecay(x).asType(.float32) + dtBias
        dt = which(dt .<= 20, log(1 + exp(dt)), dt)
        var logG = -exp(aLog.asType(.float32)) * dt
        if let lowerBound {
            logG = maximum(logG, lowerBound)
        }

        let expandedMask = mask.map { repeated($0, count: r, axis: 1) }
        let state = cache?[1] ?? MLXArray.zeros([b, h, dv, dk], dtype: .float32)
        q = repeated(unitNorm(q), count: r, axis: 1)
        k = unitNorm(k)

        let yExpanded: MLXArray
        let nextState: MLXArray
        if n > 8 {
            let g = padded(
                logG[0..., 0..., .newAxis, 0...],
                widths: [0, 0, [0, r - 1], 0]
            ).flattened(start: 1, end: 2)
            (yExpanded, nextState) = mistral5GroupedUpdate(
                q: q, k: k, v: v, logDecay: g, beta: beta, state: state, mask: expandedMask)
        } else {
            let g = padded(
                exp(logG)[0..., 0..., .newAxis, 0...],
                widths: [0, 0, [0, r - 1], 0],
                value: MLXArray(Float(1))
            ).flattened(start: 1, end: 2)
            let invSqrtDk = pow(Float(dk), -0.5)
            let useKernel =
                Device.defaultDevice() == .gpu
                && isGatedDeltaKernelAvailable
                && dk % 32 == 0
                && dv % 4 == 0
            if useKernel {
                (yExpanded, nextState) = gatedDeltaKernel(
                    q: q * invSqrtDk,
                    k: k,
                    v: v,
                    g: g,
                    beta: beta,
                    state: state,
                    mask: expandedMask)
            } else {
                (yExpanded, nextState) = mistral5GatedDeltaOps(
                    q: q * invSqrtDk,
                    k: k,
                    v: v,
                    g: g,
                    beta: beta,
                    state: state,
                    mask: expandedMask)
            }
        }

        if let cache {
            cache[1] = nextState
        }

        let stepIndices = MLXArray(
            Array(stride(from: Int32(r - 1), to: Int32(n * r), by: r)))
        let y = take(yExpanded, stepIndices, axis: 1).reshaped(b, n, -1)
        let gated = y.asType(.float32) * silu(woGate(x).asType(.float32))
        let normed = MLXFast.rmsNorm(
            gated.reshaped(b, n, h, dv),
            weight: MLXArray.ones([dv], dtype: .float32),
            eps: eps)
        return wo((normed.flattened(start: 2) * oNorm).asType(x.dtype))
    }
}
