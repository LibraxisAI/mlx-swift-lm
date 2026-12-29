import Foundation
import MLX
import MLXNN

/// RMSNorm keeping the normalized value in FP32 through the learned scale.
public final class Mistral5RMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") public var weight: MLXArray
    public let eps: Float

    public init(dimensions: Int, eps: Float = 1e-5) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight.asType(.float32), eps: eps).asType(x.dtype)
    }
}

private let mistral5ReadStreams3Compiled: @Sendable (MLXArray, MLXArray) -> MLXArray = compile {
    streams, readLogit in
    let w = sigmoid(readLogit.asType(.float32)).asType(streams.dtype).asType(.float32)
    let mixed =
        streams[.ellipsis, 0, 0...] * w[0]
        + streams[.ellipsis, 1, 0...] * w[1]
        + streams[.ellipsis, 2, 0...] * w[2]
    return mixed.asType(streams.dtype)
}

private let mistral5WriteStreamsCompiled:
    @Sendable (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) -> MLXArray = compile(
        shapeless: true
    ) { streams, update, retentionLogit, writeLogit, maxForget in
        let keep = expandedDimensions(
            1 - maxForget * sigmoid(-retentionLogit.asType(.float32)), axis: -1)
        let writeWeight = expandedDimensions(
            2 * sigmoid(writeLogit.asType(.float32)), axis: -1)
        return (streams * keep + expandedDimensions(update, axis: -2) * writeWeight)
            .asType(streams.dtype)
    }

/// Reads a learned weighted combination across the wide residual streams.
public class Mistral5WideRead: Module {
    @ParameterInfo(key: "read_logit") public var readLogit: MLXArray

    public init(numResiduals: Int) {
        self._readLogit.wrappedValue = MLXArray.zeros([numResiduals])
        super.init()
    }

    public func callAsFunction(_ streams: MLXArray) -> MLXArray {
        if readLogit.dim(0) == 3 {
            return mistral5ReadStreams3Compiled(streams, readLogit)
        }
        // Round read coefficients to the stream dtype before the FP32 reduction.
        let w = sigmoid(readLogit.asType(.float32)).asType(streams.dtype).asType(.float32)
        var mixed = streams[.ellipsis, 0, 0...] * w[0]
        for i in 1 ..< w.dim(0) {
            mixed = mixed + streams[.ellipsis, i, 0...] * w[i]
        }
        return mixed.asType(streams.dtype)
    }
}

/// Wide residual read/write connection with bounded per-stream forgetting.
public final class Mistral5WideConnection: Mistral5WideRead {
    public let maxForget: Float
    @ParameterInfo(key: "write_logit") public var writeLogit: MLXArray
    @ParameterInfo(key: "retention_logit") public var retentionLogit: MLXArray

    public init(numResiduals: Int, maxForget: Float) {
        self.maxForget = maxForget
        self._writeLogit.wrappedValue = MLXArray.zeros([numResiduals])
        self._retentionLogit.wrappedValue = MLXArray.zeros([numResiduals])
        super.init(numResiduals: numResiduals)
    }

    public func read(_ streams: MLXArray) -> MLXArray {
        callAsFunction(streams)
    }

    public func write(_ streams: MLXArray, update: MLXArray) -> MLXArray {
        mistral5WriteStreamsCompiled(
            streams, update, retentionLogit, writeLogit, MLXArray(maxForget, dtype: .float32))
    }
}
