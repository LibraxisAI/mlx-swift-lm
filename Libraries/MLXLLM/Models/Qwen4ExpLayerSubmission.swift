import Foundation
import MLX
import MLXLMCommon
import os

/// Default native layer scheduling, adapted from the oMLX
/// Qwen4 decoder loop's early layer submission. No model arithmetic changes.
/// Proof scope covers `1...CBv2Qwen4BatchPolicy.maximumCandidateRows` on native
/// paged KV cohorts; unknown caches, embeddings/positions and wide prefill
/// retain old scheduling.
enum Qwen4ExpLayerSubmission {
    static let flag = "DARKBLOOM_QWEN4_LAYER_ASYNC"

    static func enabled() -> Bool { Qwen4ExpEnvironment.flags.layerAsync }

    static func enabled(environment: [String: String]) -> Bool {
        Qwen4ExpFlags(environment: environment).layerAsync
    }

    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache],
        environment: [String: String]
    ) -> Plan? {
        plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, hasEmbeddings: hasEmbeddings,
            hasPositions: hasPositions, caches: caches, flags: Qwen4ExpFlags(environment: environment))
    }

    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache], flags: Qwen4ExpFlags = Qwen4ExpEnvironment.flags
    ) -> Plan? {
        guard flags.layerAsync,
            (1 ... CBv2Qwen4BatchPolicy.maximumCandidateRows).contains(batchSize),
            (1 ... 6).contains(sequenceWidth),
            !hasEmbeddings, !hasPositions, !caches.isEmpty
        else { return nil }
        let native = caches.compactMap { $0 as? PagedLayerCache }
        guard native.count == caches.count,
            native.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
        else { return nil }
        return Plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, caches: native,
            stride: flags.layerAsyncStride)
    }

    struct Plan {
        let batchSize: Int
        let sequenceWidth: Int
        let caches: [PagedLayerCache]
        let stride: Int

        /// Enqueue only the current valid layer. The engine continues to own
        /// final evaluation roots, recurrent commit, page fences and retirement.
        @discardableResult
        func submit(_ hidden: MLXArray, layerIndex: Int = 0) -> Bool {
            guard (layerIndex + 1).isMultiple(of: stride),
                hidden.ndim == 3, hidden.dim(0) == batchSize, hidden.dim(1) == sequenceWidth,
                caches.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault })
            else { return false }
            // Chained decode can reference unfilled host-backed PLE inputs.
            // Drain registered fills, but leave the engine's scope OPEN so
            // later layers can register more. Never submit a stale placeholder.
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            guard caches.allSatisfy({ $0.rows.count == batchSize && !$0.qwen4HasWriteFault }) else {
                return false
            }
            asyncEval(hidden)
            Qwen4ExpLayerSubmissionInvocation.record(
                batchSize: batchSize, width: sequenceWidth, layerIndex: layerIndex)
            return true
        }
    }
}

/// Numeric path witness. It contains no prompt, token, tensor or user content.
public enum Qwen4ExpLayerSubmissionInvocation: Sendable {
    private static let logger = Logger(subsystem: "darkbloom", category: "Qwen4LayerSubmission")
    private static let calls = Qwen4ExpRelaxedCounter()
    private static let counts = (1 ... CBv2Qwen4BatchPolicy.maximumCandidateRows).map { _ in
        Qwen4ExpRelaxedCounter()
    }
    private static let overflowLock = NSLock()
    nonisolated(unsafe) private static var overflow: [Int: Int] = [:]

    static func record(batchSize: Int = 1, width: Int, layerIndex: Int = 0) {
        let total = calls.increment()
        let count: Int
        if (1 ... counts.count).contains(batchSize) {
            count = counts[batchSize - 1].increment()
        } else {
            count = overflowLock.withLock {
                overflow[batchSize, default: 0] += 1
                return overflow[batchSize, default: 0]
            }
        }
        if (total == 1 || count == 1) && Qwen4ExpEnvironment.flags.layerAsyncDiagnostics {
            logger.info(
                "qwen4_layer_async first_submitted_layer=\(layerIndex + 1, privacy: .public) batch=\(batchSize, privacy: .public) width=\(width, privacy: .public)"
            )
        }
    }

    public static func snapshot() -> Int { calls.load() }

    public static func snapshot(batchSize: Int) -> Int {
        if (1 ... counts.count).contains(batchSize) {
            return counts[batchSize - 1].load()
        }
        return overflowLock.withLock { overflow[batchSize, default: 0] }
    }

    public static func snapshotByBatchSize() -> [Int: Int] {
        var result = overflowLock.withLock { overflow }
        for (index, counter) in counts.enumerated() {
            let count = counter.load()
            if count > 0 { result[index + 1] = count }
        }
        return result
    }

    public static func resetForTesting() {
        calls.reset()
        for counter in counts { counter.reset() }
        overflowLock.withLock { overflow.removeAll() }
    }
}
