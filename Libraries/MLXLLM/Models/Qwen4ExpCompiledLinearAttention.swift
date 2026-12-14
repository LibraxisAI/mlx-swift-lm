// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// Qwen4ExpCompiledLinearAttention.swift
//
// Per-layer state-bearing `CompiledTrace` wrapping the full Qwen4Exp GDN
// block (`attnHyperConnection + Qwen35GatedDeltaNet + applyHyperInjection`)
// with explicit recurrent `(convState, ssmState)` tensor inputs and outputs.
//
// Admitted shapes (`.bfloat16` on GPU):
//   - Decode: `(B == 1, T in 1...6)` and `(B in 2...maximumCandidateRows, T == 1)`
//   - Rectangular capture-verify: `(B == 1, T in 2...6)`
//
// Kill switch: `DARKBLOOM_QWEN4_COMPILED_GDN=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpCompiledLinearAttentionCache: CompiledTraceInvalidating {
    static let envFlag = "DARKBLOOM_QWEN4_COMPILED_GDN"
    static let maximumWidth = 6

    private struct Signature {
        let generation: UInt64
        let fusedInputModuleID: ObjectIdentifier?
        let stackedVerify: Bool
        let fastRMSNorm: Bool
    }

    private let lock = NSLock()
    private var signature: Signature?

    private let decodeTrace = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { layer in
            Qwen4ExpCompiledLinearAttentionCache.traceStateModules(for: layer)
        }
    ) { layer, arguments in
        Qwen4ExpRMSNorm.$isTracingCompiled.withValue(true) {
            layer.compiledLinearAttentionDecodeBody(
                hidden: arguments[0], convState: arguments[1], ssmState: arguments[2])
        }
    }

    private let captureTrace = CompiledTrace<Qwen4ExpDecoderLayer>(
        state: { layer in
            Qwen4ExpCompiledLinearAttentionCache.traceStateModules(for: layer)
        }
    ) { layer, arguments in
        Qwen4ExpRMSNorm.$isTracingCompiled.withValue(true) {
            layer.compiledLinearAttentionCaptureBody(
                hidden: arguments[0], convState: arguments[1], ssmState: arguments[2])
        }
    }

    private static func traceStateModules(for layer: Qwen4ExpDecoderLayer) -> [Module] {
        var modules: [Module] = [layer.attnHyperConnection]
        if let linearAttn = layer.linearAttn {
            modules.append(linearAttn)
            if let fused = linearAttn.fusedInputProjectionModule {
                modules.append(fused)
            }
        }
        return modules
    }

    static func admitsDecodeShape(rows: Int, width: Int) -> Bool {
        (rows == 1 && (1 ... maximumWidth).contains(width))
            || (width == 1 && (2 ... CBv2Qwen4BatchPolicy.maximumCandidateRows).contains(rows))
    }

    static func admitsCaptureShape(rows: Int, width: Int) -> Bool {
        rows == 1 && (2 ... maximumWidth).contains(width)
    }

    var isCompiled: Bool {
        decodeTrace.isCompiled || captureTrace.isCompiled
    }

    func invalidate() {
        lock.withLock {
            signature = nil
        }
        decodeTrace.invalidate()
        captureTrace.invalidate()
    }

    private func isEligible(
        layer: Qwen4ExpDecoderLayer,
        input: MLXArray,
        captureRecurrentWindow: Bool
    ) -> Bool {
        let flags = Qwen4ExpEnvironment.flags
        guard flags.compiledGDN else {
            invalidate()
            return false
        }
        guard Qwen4ExpDecodeProfile.fineMode() == nil,
            Qwen4ExpDecodeProfile.dumpDirectory == nil
                || Qwen4ExpDecodeProfile.dumpStagesPosition == nil
        else { return false }
        guard !CBv2ForwardShapeObservation.isActive else { return false }
        guard MLXHardwareInfo.isCompiledDecodeSupported,
            Device.defaultDevice().deviceType == .gpu,
            !layer.training,
            !Qwen35BatchDecodeProjection.applies(input),
            let linearAttn = layer.linearAttn,
            !linearAttn.training,
            !layer.attnHyperConnection.training,
            linearAttn.qkNormalization == .qwen4L2,
            layer.attnHyperConnection.blockInjectWeight != nil
        else { return false }
        guard input.ndim == 3, input.dtype == .bfloat16,
            input.dim(2) == layer.attnHyperConnection.hcCount * layer.attnHyperConnection.hiddenSize
        else { return false }
        if captureRecurrentWindow {
            return Self.admitsCaptureShape(rows: input.dim(0), width: input.dim(1))
        }
        return Self.admitsDecodeShape(rows: input.dim(0), width: input.dim(1))
    }

    private func ensureSignature(for linearAttn: Qwen35GatedDeltaNet) {
        let next = Signature(
            generation: Qwen4ExpEnvironment.generation,
            fusedInputModuleID: linearAttn.fusedInputProjectionModule.map(ObjectIdentifier.init),
            stackedVerify: Qwen4ExpGDNStackedVerify.isEnabled(),
            fastRMSNorm: Qwen4ExpEnvironment.flags.fastRMSNorm)
        let shouldInvalidate = lock.withLock { () -> Bool in
            if let current = signature,
                current.generation == next.generation,
                current.fusedInputModuleID == next.fusedInputModuleID,
                current.stackedVerify == next.stackedVerify,
                current.fastRMSNorm == next.fastRMSNorm
            {
                return false
            }
            signature = next
            return true
        }
        if shouldInvalidate {
            decodeTrace.invalidate()
            captureTrace.invalidate()
        }
    }

    func call(
        layer: Qwen4ExpDecoderLayer,
        input: MLXArray,
        modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation],
        captureRecurrentWindow: Bool
    ) -> MLXArray? {
        guard
            isEligible(
                layer: layer, input: input, captureRecurrentWindow: captureRecurrentWindow),
            let linearAttn = layer.linearAttn
        else {
            Qwen4ExpCompiledGDNInvocation.recordEager()
            return nil
        }

        // Materialize fused input projection once outside the trace so the
        // traced body stays strictly non-mutating.
        _ = linearAttn.prepareFusedInputProjection()
        ensureSignature(for: linearAttn)

        let batch = input.dim(0)
        let width = input.dim(1)
        precondition(recurrentState.count == batch, "Qwen4 GDN CBv2 row count mismatch")

        var convRows: [MLXArray] = []
        var ssmRows: [MLXArray] = []
        convRows.reserveCapacity(batch)
        ssmRows.reserveCapacity(batch)
        for evaluation in recurrentState {
            let state = evaluation.inputState(modelLayerIndex: modelLayerIndex)
            convRows.append(
                state?.conv
                    ?? MLXArray.zeros(
                        [1, linearAttn.convKernelSize - 1, linearAttn.convDim],
                        dtype: input.dtype))
            ssmRows.append(
                state?.ssm
                    ?? MLXArray.zeros(
                        [1, linearAttn.numVHeads, linearAttn.headVDim, linearAttn.headKDim],
                        dtype: .float32))
        }
        let convState = convRows.count == 1 ? convRows[0] : concatenated(convRows, axis: 0)
        let ssmState = ssmRows.count == 1 ? ssmRows[0] : concatenated(ssmRows, axis: 0)

        if captureRecurrentWindow {
            let outputs = Qwen4ExpFusions.withCompiledTraceScope {
                captureTrace(layer, [input, convState, ssmState])
            }
            let nextHidden = outputs[0]
            let convStack = outputs[1]
            let ssmStack = outputs[2]
            do {
                try recurrentState[0].stageCaptured(
                    modelLayerIndex: modelLayerIndex,
                    conv: convStack, ssm: ssmStack, positions: width)
            } catch {
                preconditionFailure(
                    "Qwen4 compiled GDN capture stage failed at layer \(modelLayerIndex): \(error)")
            }
            Qwen4ExpCompiledGDNInvocation.recordCompiled()
            return nextHidden
        }

        let outputs = Qwen4ExpFusions.withCompiledTraceScope {
            decodeTrace(layer, [input, convState, ssmState])
        }
        let nextHidden = outputs[0]
        let newConvState = outputs[1]
        let newSsmState = outputs[2]
        for (row, evaluation) in recurrentState.enumerated() {
            do {
                try evaluation.stage(
                    modelLayerIndex: modelLayerIndex,
                    conv: newConvState[row ..< (row + 1)],
                    ssm: newSsmState[row ..< (row + 1)])
            } catch {
                preconditionFailure(
                    "Qwen4 compiled GDN stage failed at layer \(modelLayerIndex): \(error)")
            }
        }
        Qwen4ExpCompiledGDNInvocation.recordCompiled()
        return nextHidden
    }
}
