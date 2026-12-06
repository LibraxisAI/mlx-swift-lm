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
        environment[flag, default: "1"] == "1"
    }

    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache]
    ) -> Plan? {
        plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, hasEmbeddings: hasEmbeddings,
            hasPositions: hasPositions, caches: caches, flags: Qwen4ExpEnvironment.flags)
    }

    static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache], environment: [String: String]
    ) -> Plan? {
        plan(
            batchSize: batchSize, sequenceWidth: sequenceWidth, hasEmbeddings: hasEmbeddings,
            hasPositions: hasPositions, caches: caches, flags: Qwen4ExpFlags(environment: environment))
    }

    private static func plan(
        batchSize: Int, sequenceWidth: Int, hasEmbeddings: Bool, hasPositions: Bool,
        caches: [any CBv2AttendingLayerCache], flags: Qwen4ExpFlags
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
            guard (layerIndex + 1) % stride == 0,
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
    private static let callsByBatchSize = (1 ... CBv2Qwen4BatchPolicy.maximumCandidateRows)
        .map { _ in Qwen4ExpRelaxedCounter() }
    private static let overflow = Qwen4ExpRelaxedCounter()

    private static func counter(batchSize: Int) -> Qwen4ExpRelaxedCounter {
        guard (1 ... callsByBatchSize.count).contains(batchSize) else { return overflow }
        return callsByBatchSize[batchSize - 1]
    }

    static func record(batchSize: Int = 1, width: Int, layerIndex: Int = 0) {
        let total = calls.increment()
        let batchCount = counter(batchSize: batchSize).increment()
        if (total == 1 || batchCount == 1) && Qwen4ExpEnvironment.flags.layerAsyncDiagnostics {
            // Numeric enqueue witness only.
            logger.info(
                "qwen4_layer_async first_submitted_layer=\(layerIndex + 1, privacy: .public) batch=\(batchSize, privacy: .public) width=\(width, privacy: .public)"
            )
        }
    }

    public static func snapshot() -> Int { calls.load() }

    /// Total submitted layers for a supported batch size, or the overflow bucket.
    public static func snapshot(batchSize: Int) -> Int {
        counter(batchSize: batchSize).load()
    }

    /// Submitted layer counts keyed by batch size. Zero denotes the overflow bucket.
    public static func snapshotByBatchSize() -> [Int: Int] {
        var counts: [Int: Int] = [:]
        for (index, counter) in callsByBatchSize.enumerated() {
            let count = counter.load()
            if count != 0 { counts[index + 1] = count }
        }
        let count = overflow.load()
        if count != 0 { counts[0] = count }
        return counts
    }

    /// Reset recorded layer-submission counters for isolated tests.
    public static func resetForTesting() {
        calls.reset()
        callsByBatchSize.forEach { $0.reset() }
        overflow.reset()
    }
}
