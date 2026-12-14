import Foundation
import MLX

/// Immutable snapshot of Qwen4 multirow QSA batch diagnostics.
public struct CBv2Qwen4BatchDiagnosticsSnapshot: Sendable, Equatable {
    public var cohortSteps: Int
    public var maxRowsSeen: Int
    public var writeFaultRollbacks: Int
    public var activeDecodeRows: Int

    public init(
        cohortSteps: Int = 0, maxRowsSeen: Int = 0, writeFaultRollbacks: Int = 0,
        activeDecodeRows: Int = 0
    ) {
        self.cohortSteps = cohortSteps
        self.maxRowsSeen = maxRowsSeen
        self.writeFaultRollbacks = writeFaultRollbacks
        self.activeDecodeRows = activeDecodeRows
    }
}

/// Lock-protected diagnostics for Qwen4 multirow QSA cohort execution.
public final class CBv2Qwen4BatchDiagnostics: @unchecked Sendable {
    public static let shared = CBv2Qwen4BatchDiagnostics()

    private let lock = NSLock()
    private var _cohortSteps = 0
    private var _maxRowsSeen = 0
    private var _writeFaultRollbacks = 0
    private var _activeDecodeRows = 0
    private let telemetry: CBv2RuntimeTelemetryCounters?

    public init(telemetry: CBv2RuntimeTelemetryCounters? = nil) {
        self.telemetry = telemetry
    }

    public var cohortSteps: Int {
        lock.lock()
        defer { lock.unlock() }
        return _cohortSteps
    }

    public var maxRowsSeen: Int {
        lock.lock()
        defer { lock.unlock() }
        return _maxRowsSeen
    }

    public var writeFaultRollbacks: Int {
        lock.lock()
        defer { lock.unlock() }
        return _writeFaultRollbacks
    }

    public var activeDecodeRows: Int {
        lock.lock()
        defer { lock.unlock() }
        return _activeDecodeRows
    }

    public func recordCohortStep(rows: Int) {
        let clampedRows = max(0, rows)
        lock.lock()
        _cohortSteps += 1
        _maxRowsSeen = max(_maxRowsSeen, clampedRows)
        _activeDecodeRows = clampedRows
        lock.unlock()
        telemetry?.recordBatchedQSACohortStep(rows: clampedRows)
    }

    public func recordWriteFaultRollback() {
        lock.lock()
        _writeFaultRollbacks += 1
        _activeDecodeRows = 0
        lock.unlock()
        telemetry?.recordBatchedQSAWriteFaultRollback()
    }

    public func snapshot() -> CBv2Qwen4BatchDiagnosticsSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return CBv2Qwen4BatchDiagnosticsSnapshot(
            cohortSteps: _cohortSteps,
            maxRowsSeen: _maxRowsSeen,
            writeFaultRollbacks: _writeFaultRollbacks,
            activeDecodeRows: _activeDecodeRows)
    }

    public func reset() {
        lock.lock()
        _cohortSteps = 0
        _maxRowsSeen = 0
        _writeFaultRollbacks = 0
        _activeDecodeRows = 0
        lock.unlock()
        telemetry?.reset()
    }

    public static func snapshot() -> CBv2Qwen4BatchDiagnosticsSnapshot {
        shared.snapshot()
    }

    public static func reset() {
        shared.reset()
    }
}

/// Load-time serving policy. Providers install this before backend probes or
/// request admission and derive capacity from the installed capability. An
/// already constructed target must not retain a different process-env choice.
public protocol CBv2Qwen4BatchCapabilityConfiguring: AnyObject {
    var cbv2Qwen4BatchedAttentionEnabled: Bool { get }
    var cbv2Qwen4MaximumBatchRows: Int { get }
    func cbv2ConfigureQwen4BatchedAttention(enabled: Bool) throws
    func cbv2InstallQwen4BatchedAttention(enabled: Bool) throws
}

public enum CBv2Qwen4BatchPolicyError: Error, Equatable {
    case alreadySealed
    case unavailable
}

public enum CBv2Qwen4BatchPolicy {
    /// Decode ceiling for batched QSA. B=5 is 50 MoE assignments at K=10,
    /// below the SwitchGLU 64-assignment sort cliff. B7/B8 (70/80) remain
    /// outside this bound. Server CLI still defaults to `maxConcurrency ?? 4`;
    /// `MLX_SERVER_MAX_CONCURRENCY=5` is the existing opt-in.
    public static let maximumCandidateRows = 5
}

extension CBv2Qwen4BatchCapabilityConfiguring {
    public var cbv2Qwen4MaximumBatchRows: Int {
        cbv2Qwen4BatchedAttentionEnabled ? CBv2Qwen4BatchPolicy.maximumCandidateRows : 1
    }
}

/// QSA decomposes attention after the batched projections. These views borrow
/// the actual sequence owners; they never copy KV, rebind the shared bank, or
/// replace the paged pool's write/read fence chain.
public protocol CBv2Qwen4BatchScopeProviding: CBv2AttendingLayerCache {
    func qwen4BeginBatchScope() -> CBv2Qwen4BatchScope
}

public final class CBv2Qwen4BatchScope {
    public let caches: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache]
    private let rows: [CBv2SequenceKV]
    private let offsets: [Int]
    private let diagnostics: CBv2Qwen4BatchDiagnostics
    private let commit: (Int) -> Void
    private var finished = false

    init(
        rows: [CBv2SequenceKV],
        caches: [any CBv2AttendingLayerCache & CBv2Qwen4GatheredCache],
        diagnostics: CBv2Qwen4BatchDiagnostics = .shared,
        commit: @escaping (Int) -> Void
    ) {
        precondition(rows.count > 1 && rows.count == caches.count)
        self.rows = rows
        self.offsets = rows.map(\.absoluteOffset)
        self.caches = caches
        self.diagnostics = diagnostics
        self.commit = commit
    }

    /// The original bank remains bound to its entire cohort. Advance its
    /// device offsets exactly once after the singleton views wrote each row.
    @discardableResult
    public func finish(length: Int) -> Bool {
        precondition(!finished && length > 0)
        finished = true
        // A paged dtype/write failure deliberately stops later row writes.
        // Leave the parent offsets unchanged and retain the original fault;
        // checkedModelForward will reject the graph and retire the cohort.
        guard !caches.contains(where: { $0.qwen4HasWriteFault }) else {
            diagnostics.recordWriteFaultRollback()
            return false
        }
        precondition(
            zip(rows, offsets).allSatisfy { $0.absoluteOffset == $1 + length },
            "Qwen4 row scope did not advance every KV owner exactly once")
        commit(length)
        diagnostics.recordCohortStep(rows: rows.count)
        return true
    }
}

/// Capacity is not a committed token count. Exact-width legacy/checkpoint
/// sidecars may establish a frontier; a padded bank always needs an explicit
/// one. The count can temporarily exceed KV while a verify window is built.
public enum CBv2Qwen4IndexerFrontier {
    static func evaluationState(_ row: CBv2SequenceKV) -> [MLXArray] {
        guard let row = row as? any CBv2Qwen4IndexerRow else { return [] }
        return [row.qwen4IndexKeys, row.qwen4IndexPositionIds, row.qwen4PooledIndexKeys].compactMap
        { $0 }
    }

    public static func covers(
        _ tokens: Int, count: Int?, keys: MLXArray?, positions: MLXArray?
    ) -> Bool {
        guard tokens >= 0 else { return false }
        if tokens == 0 { return true }
        guard let keys, let positions,
            keys.ndim == 3, positions.ndim == 2 || positions.ndim == 3,
            keys.dim(1) >= tokens, positions.dim(-1) >= tokens
        else { return false }
        if let count {
            return count >= tokens && count <= keys.dim(1) && count <= positions.dim(-1)
        }
        return keys.dim(1) == tokens && positions.dim(-1) == tokens
    }
}
