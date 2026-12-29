import Foundation
import MLX
import MLXLMCommon
import MLXNN

private let mistral5RoutedActivationCompiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { x, limit in
    square(MLXNN.relu(limit * tanh(x.asType(.float32) / limit)).asType(x.dtype))
}

private let mistral5ClampedRelu2Compiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(
    shapeless: true
) { x, limit in
    square(MLXNN.relu(limit * tanh(x.asType(.float32) / limit))).asType(x.dtype)
}

func mistral5ClampedRelu(_ x: MLXArray, limit: Float) -> MLXArray {
    MLXNN.relu(limit * tanh(x.asType(.float32) / limit))
}

/// Routed experts round the clamped ReLU back to the model dtype before squaring.
func mistral5RoutedActivation(_ x: MLXArray, limit: Float) -> MLXArray {
    mistral5RoutedActivationCompiled(x, MLXArray(limit, dtype: .float32))
}

/// Dense and shared FFNs keep the intermediate in FP32 through the square.
func mistral5ClampedRelu2(_ x: MLXArray, limit: Float) -> MLXArray {
    mistral5ClampedRelu2Compiled(x, MLXArray(limit, dtype: .float32))
}

public final class Mistral5FeedForward: Module, UnaryLayer {
    public let limit: Float
    @ModuleInfo(key: "w1") public var w1: Mistral5Linear
    @ModuleInfo(key: "w2") public var w2: Mistral5Linear

    public init(_ config: Mistral5TextConfiguration, intermediate: Int) {
        self.limit = config.squaredReluTanhClampScale
        self._w1.wrappedValue = Mistral5Linear(config.hiddenSize, intermediate, bias: false)
        self._w2.wrappedValue = Mistral5Linear(intermediate, config.hiddenSize, bias: false)
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(mistral5ClampedRelu2Compiled(w1(x), MLXArray(limit, dtype: .float32)))
    }
}

public final class Mistral5PackedExperts: Module {
    public let numExperts: Int
    public let expertLatentDim: Int
    public let expertHiddenDim: Int
    public let parts: Int
    public let limit: Float

    @ModuleInfo(key: "fc1") public var fc1: SwitchLinear
    @ModuleInfo(key: "fc2") public var fc2: SwitchLinear

    public init(_ config: Mistral5TextConfiguration) {
        let moe = config.moe
        self.numExperts = moe.numExperts
        self.expertLatentDim = moe.expertLatentDim
        self.expertHiddenDim = moe.expertHiddenDim
        self.parts = moe.expertPartitions
        self.limit = config.squaredReluTanhClampScale
        self._fc1.wrappedValue = SwitchLinear(
            inputDims: expertLatentDim,
            outputDims: expertHiddenDim,
            numExperts: numExperts,
            bias: false
        )
        self._fc2.wrappedValue = SwitchLinear(
            inputDims: expertHiddenDim / parts,
            outputDims: expertLatentDim,
            numExperts: parts * numExperts,
            bias: false
        )
        super.init()
    }

    public func activation(_ x: MLXArray) -> MLXArray {
        mistral5RoutedActivationCompiled(x, MLXArray(limit, dtype: .float32))
    }

    public func weighted(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let seqLen = x.dim(1)
        var xIn = x.expandedDimensions(axes: [-2, -3])
        var idxIn = indices
        var order: MLXArray? = nil
        if indices.size >= 64 && seqLen > 8 {
            let sorted = gatherSort(x: xIn, indices: indices)
            xIn = sorted.0
            idxIn = sorted.1
            order = sorted.2
        }
        let sortedFlag = order != nil
        let hidden = activation(fc1(xIn, idxIn, sortedIndices: sortedFlag))

        if parts == 1 {
            var y = fc2(hidden, idxIn, sortedIndices: sortedFlag)
            if let order {
                y = y[order]
            }
            y = y.reshaped(weights.shape + [-1])
            return (y * weights[.ellipsis, .newAxis]).sum(axis: -2).asType(y.dtype)
        }

        let sliced = hidden.reshaped(Array(hidden.shape.dropLast()) + [parts, -1])
            .movedAxis(source: -2, destination: 0)
        let offsets =
            MLXArray(Int32(0) ..< Int32(parts)).asType(idxIn.dtype) * Int32(numExperts)
        let partIndices =
            idxIn[.newAxis, .ellipsis]
            + offsets.reshaped([parts] + Array(repeating: 1, count: idxIn.ndim))
        let partialsOut = fc2(sliced, partIndices, sortedIndices: sortedFlag)

        var reduced: [MLXArray] = []
        reduced.reserveCapacity(parts)
        for p in 0 ..< parts {
            var part = partialsOut[p]
            if let order {
                part = part[order]
            }
            part = part.reshaped(weights.shape + [-1])
            reduced.append((part * weights[.ellipsis, .newAxis]).sum(axis: -2).asType(x.dtype))
        }
        return stacked(reduced, axis: 0).asType(.float32).sum(axis: 0).asType(x.dtype)
    }
}

public final class Mistral5ShortcutMoE: Module {
    public let topK: Int
    public let routedScale: Float
    public let logitBias: Bool

    @ModuleInfo(key: "gate") public var gate: Mistral5Linear
    @ParameterInfo(key: "router_biases") public var routerBiases: MLXArray
    @ModuleInfo(key: "routed_expert_down_proj") public var routedExpertDownProj: Mistral5Linear
    @ModuleInfo(key: "routed_expert_norm") public var routedExpertNorm: Mistral5RMSNorm
    @ModuleInfo(key: "routed_expert_up_proj") public var routedExpertUpProj: Mistral5Linear
    @ModuleInfo(key: "experts") public var experts: Mistral5PackedExperts
    @ModuleInfo(key: "shared_experts") public var sharedExperts: Mistral5FeedForward
    @ModuleInfo(key: "shortcut_moe_pre_norm") public var shortcutMoEPreNorm: Module

    public init(_ config: Mistral5TextConfiguration, useShortcut: Bool = true) {
        let moe = config.moe
        let d = config.hiddenSize
        let latent = moe.expertLatentDim
        self.topK = moe.numExpertsPerTok
        self.routedScale = moe.routedScale
        self.logitBias = moe.routerBiasSpace == "logit"
        self._gate.wrappedValue = Mistral5Linear(d, moe.numExperts, bias: false)
        self._routerBiases.wrappedValue = MLXArray.zeros([moe.numExperts])
        self._routedExpertDownProj.wrappedValue = Mistral5Linear(d, latent, bias: false)
        self._routedExpertNorm.wrappedValue = Mistral5RMSNorm(
            dimensions: latent, eps: config.rmsNormEps)
        self._routedExpertUpProj.wrappedValue = Mistral5Linear(latent, d, bias: false)
        self._experts.wrappedValue = Mistral5PackedExperts(config)
        self._sharedExperts.wrappedValue = Mistral5FeedForward(
            config, intermediate: moe.expertHiddenDim)
        self._shortcutMoEPreNorm.wrappedValue =
            useShortcut ? Mistral5RMSNorm(dimensions: d, eps: config.rmsNormEps) : Identity()
        super.init()
    }

    public func route(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let logits = gate(x.asType(.float32))
        let scores = sigmoid(logits)
        // Router bias only affects expert selection, never mixing weights.
        let keys = (logitBias ? logits : scores) + routerBiases
        let indices = stopGradient(argPartition(-keys, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        let weights = takeAlong(scores, indices, axis: -1)
        return (indices, weights / weights.sum(axis: -1, keepDims: true) * routedScale)
    }

    public func callAsFunction(_ x: MLXArray, shortcut: MLXArray) -> MLXArray {
        let normedShortcut: MLXArray
        if let norm = shortcutMoEPreNorm as? Mistral5RMSNorm {
            normedShortcut = norm(shortcut)
        } else {
            normedShortcut = shortcut
        }
        let (indices, weights) = route(normedShortcut)
        let routed = experts.weighted(
            routedExpertDownProj(normedShortcut), indices: indices, weights: weights)
        let y = routedExpertUpProj(routedExpertNorm(routed))
        return y.asType(.float32) + sharedExperts(x)
    }
}
