import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Qwen4ExpFeedforwardCompilationState {
    let parameters: [MLXArray]
    let modules: [Module]

    init?(layer: Qwen4ExpDecoderLayer, modules: [Module]) {
        let roots: [Module] = [layer.mlpHyperConnection, layer.mlp]
        let parameters = roots.flatMap { module in
            module.parameters().flattened().sorted { $0.0 < $1.0 }.map(\.1)
        }
        guard Set(parameters.map(ObjectIdentifier.init)).count == parameters.count else { return nil }
        self.parameters = parameters
        self.modules = modules
    }
}

private final class Qwen4ExpWeakFeedforwardState: Updatable {
    private weak var owner: Qwen4ExpDecoderLayer?
    private let parameters: [MLXArray]

    init(_ owner: Qwen4ExpDecoderLayer, parameters: [MLXArray]) {
        self.owner = owner
        self.parameters = parameters
    }

    func innerState() -> [MLXArray] {
        precondition(owner != nil, "Qwen4 feedforward trace outlived its decoder")
        // MLX updates parameter values in place. A changed module tree installs a new trace.
        return parameters
    }
}

public enum Qwen4ExpCompiledFeedforwardInvocation {
    public struct Snapshot: Sendable, Equatable {
        public let compiled: Int
        public let eager: Int
        public let bypassProfile: Int
        public let bypassObservation: Int
        public let bypassShape: Int
        public let bypassState: Int
        public let bypassFlag: Int
    }

    private static let compiled = Qwen4ExpRelaxedCounter()
    private static let eager = Qwen4ExpRelaxedCounter()
    private static let bypassProfile = Qwen4ExpRelaxedCounter()
    private static let bypassObservation = Qwen4ExpRelaxedCounter()
    private static let bypassShape = Qwen4ExpRelaxedCounter()
    private static let bypassState = Qwen4ExpRelaxedCounter()
    private static let bypassFlag = Qwen4ExpRelaxedCounter()

    enum Bypass {
        case profile, observation, shape, state, flag
    }

    static func recordCompiled() { compiled.increment() }

    static func recordEager(_ reason: Bypass) {
        eager.increment()
        switch reason {
        case .profile: bypassProfile.increment()
        case .observation: bypassObservation.increment()
        case .shape: bypassShape.increment()
        case .state: bypassState.increment()
        case .flag: bypassFlag.increment()
        }
    }

    public static func snapshot() -> Snapshot {
        Snapshot(
            compiled: compiled.load(), eager: eager.load(), bypassProfile: bypassProfile.load(),
            bypassObservation: bypassObservation.load(), bypassShape: bypassShape.load(),
            bypassState: bypassState.load(), bypassFlag: bypassFlag.load())
    }

    public static func resetForTesting() {
        let counters = [compiled, eager, bypassProfile, bypassObservation, bypassShape, bypassState, bypassFlag]
        for counter in counters {
            counter.reset()
        }
    }
}

/// Each decoder owns its trace. The shared entry point has no model or MLX state.
final class Qwen4ExpCompiledFeedforwardCache: CompiledTraceInvalidating {
    static let shared = Dispatch()

    struct Dispatch: Sendable {
        func call(layer: Qwen4ExpDecoderLayer, input: MLXArray) -> MLXArray? {
            typealias Invocation = Qwen4ExpCompiledFeedforwardInvocation
            let environment = Qwen4ExpEnvironment.current
            let cache = layer.compiledFeedforward
            func bypass(_ reason: Invocation.Bypass) -> MLXArray? {
                cache.retire(before: environment.generation)
                Invocation.recordEager(reason)
                return nil
            }

            guard environment.flags.compiledFeedforward else { return bypass(.flag) }
            guard environment.flags.fineProfile == nil,
                !layer.dumpsDecoderStages
            else { return bypass(.profile) }
            guard !CBv2ForwardShapeObservation.isActive else { return bypass(.observation) }
            guard MLXHardwareInfo.isCompiledDecodeSupported,
                Device.defaultDevice().deviceType == .gpu, !layer.training
            else { return bypass(.state) }
            guard input.ndim == 3, input.dtype == .bfloat16,
                input.dim(2) == layer.mlpHyperConnection.hcCount * layer.mlpHyperConnection.hiddenSize,
                Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: input.dim(0), width: input.dim(1))
            else { return bypass(.shape) }
            guard !Qwen35BatchDecodeProjection.applies(input) else { return bypass(.state) }

            // An experimental low Q8 floor can use a cached, padded bank.
            // Keep it outside MLX's temporary parameter-tracer substitution.
            if let floor = environment.flags.affineQ8TokenFloor, floor <= input.dim(1),
                environment.flags.affineQMM, environment.flags.affineInjectPad
            {
                return bypass(.state)
            }

            guard let modules = layer.feedforwardCompilationModules() else {
                cache.invalidate()
                return bypass(.state)
            }
            guard let output = cache.forward(
                owner: layer, input: input, modules: modules, generation: environment.generation)
            else { return bypass(.state) }
            let currentGeneration = Qwen4ExpEnvironment.generation
            guard currentGeneration == environment.generation else {
                cache.retire(before: currentGeneration)
                Invocation.recordEager(.state)
                return nil
            }
            Invocation.recordCompiled()
            return output
        }
    }

    static func admitsShape(rows: Int, width: Int) -> Bool {
        if rows == 1 { return (1 ... 6).contains(width) }
        return width == 1 && (2 ... CBv2Qwen4BatchPolicy.maximumCandidateRows).contains(rows)
    }

    private struct Entry {
        let generation: UInt64
        let state: Qwen4ExpFeedforwardCompilationState
        let forward: (MLXArray) -> MLXArray
    }

    private let lock = NSLock()
    private var entry: Entry?

    func invalidate() {
        let retired = lock.withLock {
            let retired = entry
            entry = nil
            return retired
        }
        withExtendedLifetime(retired) {}
    }

    private func retire(before generation: UInt64) {
        let retired: Entry? = lock.withLock {
            guard let entry, entry.generation < generation else { return nil }
            self.entry = nil
            return entry
        }
        withExtendedLifetime(retired) {}
    }

    private func forward(
        owner: Qwen4ExpDecoderLayer, input: MLXArray, modules: [Module], generation: UInt64
    ) -> MLXArray? {
        let (forward, retired): (((MLXArray) -> MLXArray)?, Entry?) = lock.withLock {
            if let entry, entry.generation > generation { return (nil, nil) }
            if let entry, entry.generation == generation,
                entry.state.modules.count == modules.count,
                zip(entry.state.modules, modules).allSatisfy({ $0 === $1 })
            {
                return (entry.forward, nil)
            }
            let retired = entry
            entry = nil
            guard let state = Qwen4ExpFeedforwardCompilationState(layer: owner, modules: modules)
            else { return (nil, retired) }
            let weights = Qwen4ExpWeakFeedforwardState(owner, parameters: state.parameters)
            let forward = compile(inputs: [weights], shapeless: false) {
                [weak owner] (input: MLXArray) -> MLXArray in
                guard let owner else {
                    preconditionFailure("Qwen4 feedforward trace outlived its decoder")
                }
                return owner.feedforward(input)
            }
            entry = Entry(generation: generation, state: state, forward: forward)
            return (forward, retired)
        }
        // MLX takes its eval lock during both invocation and trace destruction.
        withExtendedLifetime(retired) {}
        guard let forward else { return nil }
        return withExtendedLifetime(owner) { forward(input) }
    }
}

func qwen4SupportsCompiledLinear(_ layer: Linear) -> Bool {
    !layer.training && (type(of: layer) == Linear.self || type(of: layer) == QuantizedLinear.self)
}
