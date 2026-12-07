import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Qwen4ExpCompiledFeedforwardInvocation {
    public struct Snapshot: Sendable, Equatable {
        public let compiled, eager, bypassProfile, bypassObservation: Int
        public let bypassShape, bypassState, bypassFlag: Int
    }

    fileprivate static let compiled = Qwen4ExpRelaxedCounter()
    fileprivate static let eager = Qwen4ExpRelaxedCounter()
    fileprivate static let bypassProfile = Qwen4ExpRelaxedCounter()
    fileprivate static let bypassObservation = Qwen4ExpRelaxedCounter()
    fileprivate static let bypassShape = Qwen4ExpRelaxedCounter()
    fileprivate static let bypassState = Qwen4ExpRelaxedCounter()
    fileprivate static let bypassFlag = Qwen4ExpRelaxedCounter()

    public static func snapshot() -> Snapshot {
        Snapshot(
            compiled: compiled.load(), eager: eager.load(), bypassProfile: bypassProfile.load(),
            bypassObservation: bypassObservation.load(), bypassShape: bypassShape.load(),
            bypassState: bypassState.load(), bypassFlag: bypassFlag.load())
    }

    public static func reset() {
        for counter in [compiled, eager, bypassProfile, bypassObservation, bypassShape, bypassState, bypassFlag] {
            counter.reset()
        }
    }

    fileprivate static func bypass(_ reason: Qwen4ExpRelaxedCounter) -> MLXArray? {
        reason.increment()
        eager.increment()
        return nil
    }
}

struct Qwen4ExpFeedforwardCompilationState {
    var parameters: [MLXArray] = []
    var modules: [Module] = []
    let suppliesHostRowIndices: Bool

    mutating func append(_ linear: Linear) -> Bool {
        if type(of: linear) == Linear.self {
            parameters.append(linear.weight)
        } else if type(of: linear) == QuantizedLinear.self, let packed = linear as? QuantizedLinear {
            parameters += [packed.weight, packed.scales]
            if let offsets = packed.biases { parameters.append(offsets) }
            if let scale = packed.globalScale { parameters.append(scale) }
        } else {
            return false
        }
        if let bias = linear.bias { parameters.append(bias) }
        modules.append(linear)
        return true
    }

    mutating func append(_ bank: SwitchLinear) -> Bool {
        if type(of: bank) == QuantizedSwitchLinear.self, let packed = bank as? QuantizedSwitchLinear {
            parameters += [packed.weight, packed.scales]
            if let offsets = packed.biases { parameters.append(offsets) }
            if let scales = packed.globalScales { parameters.append(scales) }
        } else if type(of: bank) == SwitchLinear.self {
            parameters.append(bank.weight)
        } else {
            return false
        }
        if case .parameters(let bias)? = bank.items()[unwrapping: "bias"] { parameters.append(bias) }
        modules.append(bank)
        return true
    }
}

extension Qwen4ExpDecoderLayer {
    func feedforwardCompilationState() -> Qwen4ExpFeedforwardCompilationState? {
        let mixer = mlpHyperConnection
        guard !training, let inject = mixer.blockInjectWeight else { return nil }
        var state = Qwen4ExpFeedforwardCompilationState(
            parameters: [mixer.hcNorm.weight], modules: [mixer, mixer.hcNorm],
            suppliesHostRowIndices: mlp.switchMLP.suppliesHostRowIndices)
        for linear in [mixer.inputMixWeightDown, mixer.inputMixWeightUp, inject] {
            guard state.append(linear) else { return nil }
        }
        guard mlp.appendQwen4CompilationState(to: &state), state.modules.allSatisfy({ !$0.training }),
            Set(state.parameters.map(ObjectIdentifier.init)).count == state.parameters.count
        else { return nil }
        return state
    }
}

private final class Qwen4ExpWeakFeedforwardState: Updatable {
    weak var owner: Qwen4ExpDecoderLayer?
    let parameters: [MLXArray]

    init(_ owner: Qwen4ExpDecoderLayer, parameters: [MLXArray]) {
        self.owner = owner
        self.parameters = parameters
    }

    func innerState() -> [MLXArray] {
        precondition(owner != nil, "Qwen4 feedforward trace outlived its decoder")
        return parameters
    }
}

final class Qwen4ExpCompiledFeedforwardCache: CompiledTraceInvalidating {
    // The dispatcher shares policy. Each decoder owns its trace and weight lifetime.
    struct Dispatcher: Sendable {
        func call(layer: Qwen4ExpDecoderLayer, input: MLXArray) -> MLXArray? {
            layer.compiledFeedforward.forward(layer, input)
        }
    }

    static let shared = Dispatcher()

    private struct Entry {
        let generation: UInt64
        let state: Qwen4ExpFeedforwardCompilationState
        let forward: (MLXArray) -> MLXArray

        func matches(_ next: Qwen4ExpFeedforwardCompilationState, generation: UInt64) -> Bool {
            self.generation == generation && state.suppliesHostRowIndices == next.suppliesHostRowIndices
                && state.modules.elementsEqual(next.modules, by: { $0 === $1 })
                && state.parameters.elementsEqual(next.parameters, by: { $0 === $1 })
        }
    }

    static let maximumWidth = 6

    private let lock = NSLock()
    private var entry: Entry?

    static func admitsShape(rows: Int, width: Int) -> Bool {
        (rows == 1 && (1 ... maximumWidth).contains(width))
            || (width == 1 && (2 ... CBv2Qwen4BatchPolicy.maximumCandidateRows).contains(rows))
    }

    var isCompiled: Bool { lock.withLock { entry != nil } }

    func invalidate() {
        let retired = lock.withLock {
            let retired = entry
            entry = nil
            return retired
        }
        withExtendedLifetime(retired) {}
    }

    private func forward(_ layer: Qwen4ExpDecoderLayer, _ input: MLXArray) -> MLXArray? {
        typealias Count = Qwen4ExpCompiledFeedforwardInvocation
        guard Qwen4ExpEnvironment.flags.compiledFeedforward else {
            invalidate()
            return Count.bypass(Count.bypassFlag)
        }
        guard Qwen4ExpDecodeProfile.fineMode() == nil,
            Qwen4ExpDecodeProfile.dumpDirectory == nil || Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        else { return Count.bypass(Count.bypassProfile) }
        guard !CBv2ForwardShapeObservation.isActive else { return Count.bypass(Count.bypassObservation) }
        guard MLXHardwareInfo.isCompiledDecodeSupported, Device.defaultDevice().deviceType == .gpu,
            !layer.training, !Qwen35BatchDecodeProjection.applies(input)
        else { return Count.bypass(Count.bypassState) }
        let mixer = layer.mlpHyperConnection
        guard input.ndim == 3, input.dtype == .bfloat16,
            input.dim(2) == mixer.hcCount * mixer.hiddenSize,
            Self.admitsShape(rows: input.dim(0), width: input.dim(1))
        else { return Count.bypass(Count.bypassShape) }
        guard let state = layer.feedforwardCompilationState() else {
            invalidate()
            return Count.bypass(Count.bypassState)
        }
        let generation = Qwen4ExpEnvironment.generation
        let result: (forward: (MLXArray) -> MLXArray, retired: Entry?) = lock.withLock {
            if let entry, entry.matches(state, generation: generation) { return (entry.forward, nil) }
            let retired = entry
            let weights = Qwen4ExpWeakFeedforwardState(layer, parameters: state.parameters)
            let created = compile(inputs: [weights], shapeless: false) {
                [weak layer] (h: MLXArray) -> MLXArray in
                guard let layer else { preconditionFailure("Qwen4 feedforward trace outlived its decoder") }
                return Qwen4ExpRMSNorm.$isTracingCompiled.withValue(true) {
                    layer.feedforward(h)
                }
            }
            entry = Entry(generation: generation, state: state, forward: created)
            return (created, retired)
        }
        // Both deinit and execution can acquire MLX's eval lock.
        withExtendedLifetime(result.retired) {}
        let output = result.forward(input)
        Count.compiled.increment()
        return output
    }
}
