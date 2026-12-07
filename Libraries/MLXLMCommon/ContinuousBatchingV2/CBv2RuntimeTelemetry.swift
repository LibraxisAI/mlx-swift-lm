// CBv2RuntimeTelemetry.swift
//
// Lock-protected runtime telemetry snapshot and counters for ContinuousBatchingV2.

import Foundation

/// Immutable point-in-time snapshot of ContinuousBatchingV2 runtime counters.
public struct CBv2RuntimeTelemetrySnapshot: Sendable, Equatable {
    public var mtpRounds: Int
    public var mtpDraftedTokens: Int
    public var mtpAcceptedTokens: Int
    public var mtpSelectedDepth: Int
    public var mtpDecodeRowBucket: Int
    public var prefixCacheHits: Int
    public var prefixCacheMisses: Int
    public var prefixCacheSavedTokens: Int
    public var batchedQSACohortSteps: Int
    public var activeDecodeRows: Int

    public init(
        mtpRounds: Int = 0, mtpDraftedTokens: Int = 0, mtpAcceptedTokens: Int = 0,
        mtpSelectedDepth: Int = 0, mtpDecodeRowBucket: Int = 0,
        prefixCacheHits: Int = 0, prefixCacheMisses: Int = 0, prefixCacheSavedTokens: Int = 0,
        batchedQSACohortSteps: Int = 0, activeDecodeRows: Int = 0
    ) {
        self.mtpRounds = mtpRounds
        self.mtpDraftedTokens = mtpDraftedTokens
        self.mtpAcceptedTokens = mtpAcceptedTokens
        self.mtpSelectedDepth = mtpSelectedDepth
        self.mtpDecodeRowBucket = mtpDecodeRowBucket
        self.prefixCacheHits = prefixCacheHits
        self.prefixCacheMisses = prefixCacheMisses
        self.prefixCacheSavedTokens = prefixCacheSavedTokens
        self.batchedQSACohortSteps = batchedQSACohortSteps
        self.activeDecodeRows = activeDecodeRows
    }
}

/// Lock-protected numeric counters feeding ``CBv2RuntimeTelemetrySnapshot``.
/// Never touches MLX arrays or triggers GPU synchronization.
public final class CBv2RuntimeTelemetryCounters: @unchecked Sendable {
    private let lock = NSLock()
    private var mtpRounds = 0
    private var mtpDraftedTokens = 0
    private var mtpAcceptedTokens = 0
    private var mtpSelectedDepth = 0
    private var mtpDecodeRowBucket = 0
    private var mtpSkippedRows: [String: Int] = [:]
    private var prefixCacheHits = 0
    private var prefixCacheMisses = 0
    private var prefixCacheSavedTokens = 0
    private var batchedQSACohortSteps = 0
    private var batchedQSAMaxRowsSeen = 0
    private var batchedQSAWriteFaultRollbacks = 0
    private var activeDecodeRows = 0
    private var hasRecordedActiveDecodeRows = false

    public init() {}

    public func recordMTPDecision(depth: Int, decodeRowBucket: Int) {
        lock.lock()
        mtpSelectedDepth = max(0, depth)
        mtpDecodeRowBucket = max(0, decodeRowBucket)
        lock.unlock()
    }

    public func recordMTPRound(drafted: Int, accepted: Int) {
        guard drafted > 0 else { return }
        let clampedAccepted = min(max(accepted, 0), drafted)
        lock.lock()
        mtpRounds += 1
        mtpDraftedTokens += drafted
        mtpAcceptedTokens += clampedAccepted
        lock.unlock()
    }

    public func recordMTPSkip(reason: String, count: Int = 1) {
        guard !reason.isEmpty, count > 0 else { return }
        lock.lock()
        mtpSkippedRows[reason, default: 0] += count
        lock.unlock()
    }

    public func recordPrefixCacheHit(count: Int = 1) {
        guard count > 0 else { return }
        lock.lock()
        prefixCacheHits += count
        lock.unlock()
    }

    public func recordPrefixCacheMiss(count: Int = 1) {
        guard count > 0 else { return }
        lock.lock()
        prefixCacheMisses += count
        lock.unlock()
    }

    public func recordPrefixCacheSavedTokens(_ tokens: Int) {
        guard tokens > 0 else { return }
        lock.lock()
        prefixCacheSavedTokens += tokens
        lock.unlock()
    }

    public func recordBatchedQSACohortStep(rows: Int) {
        let clampedRows = max(0, rows)
        lock.lock()
        batchedQSACohortSteps += 1
        batchedQSAMaxRowsSeen = max(batchedQSAMaxRowsSeen, clampedRows)
        activeDecodeRows = clampedRows
        hasRecordedActiveDecodeRows = true
        lock.unlock()
    }

    public func recordBatchedQSAWriteFaultRollback() {
        lock.lock()
        batchedQSAWriteFaultRollbacks += 1
        lock.unlock()
    }

    public func setActiveDecodeRows(_ rows: Int) {
        let clampedRows = max(0, rows)
        lock.lock()
        activeDecodeRows = clampedRows
        hasRecordedActiveDecodeRows = true
        lock.unlock()
    }

    public func snapshot() -> CBv2RuntimeTelemetrySnapshot {
        lock.lock()
        defer { lock.unlock() }
        return CBv2RuntimeTelemetrySnapshot(
            mtpRounds: mtpRounds,
            mtpDraftedTokens: mtpDraftedTokens,
            mtpAcceptedTokens: mtpAcceptedTokens,
            mtpSelectedDepth: mtpSelectedDepth,
            mtpDecodeRowBucket: mtpDecodeRowBucket,
            prefixCacheHits: prefixCacheHits,
            prefixCacheMisses: prefixCacheMisses,
            prefixCacheSavedTokens: prefixCacheSavedTokens,
            batchedQSACohortSteps: batchedQSACohortSteps,
            activeDecodeRows: activeDecodeRows)
    }

    public func mtpSkipCountsSnapshot() -> [String: Int] {
        lock.lock()
        defer { lock.unlock() }
        return mtpSkippedRows
    }

    public func reset() {
        lock.lock()
        mtpRounds = 0
        mtpDraftedTokens = 0
        mtpAcceptedTokens = 0
        mtpSelectedDepth = 0
        mtpDecodeRowBucket = 0
        mtpSkippedRows.removeAll(keepingCapacity: false)
        prefixCacheHits = 0
        prefixCacheMisses = 0
        prefixCacheSavedTokens = 0
        batchedQSACohortSteps = 0
        batchedQSAMaxRowsSeen = 0
        batchedQSAWriteFaultRollbacks = 0
        activeDecodeRows = 0
        hasRecordedActiveDecodeRows = false
        lock.unlock()
    }

    func activeDecodeRowsObservation() -> (rows: Int, recorded: Bool) {
        lock.lock()
        defer { lock.unlock() }
        return (activeDecodeRows, hasRecordedActiveDecodeRows)
    }
}

/// Associates one counter store with each live `EngineLoopV2` without adding
/// stored properties to `EngineLoopV2.swift`.
final class CBv2RuntimeTelemetryRegistry: @unchecked Sendable {
    private final class WeakLoopBox {
        weak var loop: EngineLoopV2?
        init(_ loop: EngineLoopV2) {
            self.loop = loop
        }
    }

    static let shared = CBv2RuntimeTelemetryRegistry()

    private let lock = NSLock()
    private var entries: [ObjectIdentifier: (owner: WeakLoopBox, counters: CBv2RuntimeTelemetryCounters)] = [:]

    private init() {}

    func counters(for loop: EngineLoopV2) -> CBv2RuntimeTelemetryCounters {
        let key = ObjectIdentifier(loop)
        lock.lock()
        defer { lock.unlock() }
        if let existing = entries[key], existing.owner.loop === loop {
            return existing.counters
        }
        entries = entries.filter { $0.value.owner.loop != nil }
        let created = CBv2RuntimeTelemetryCounters()
        entries[key] = (WeakLoopBox(loop), created)
        return created
    }

    func existingCounters(for loop: EngineLoopV2) -> CBv2RuntimeTelemetryCounters? {
        let key = ObjectIdentifier(loop)
        lock.lock()
        defer { lock.unlock() }
        guard let existing = entries[key], existing.owner.loop === loop else { return nil }
        return existing.counters
    }
}

extension EngineLoopV2 {
    var runtimeTelemetryCounters: CBv2RuntimeTelemetryCounters {
        CBv2RuntimeTelemetryRegistry.shared.counters(for: self)
    }
}

extension EngineV2 {
    /// Synchronous, lock/atomic based snapshot. MUST NOT touch MLX arrays or force GPU sync.
    public func runtimeTelemetrySnapshot() -> CBv2RuntimeTelemetrySnapshot {
        let mtpMetrics = mtpMetricsSnapshot()

        var prefixHits = 0
        var prefixMisses = 0
        var prefixSavedTokens = 0
        if let hybrid = hybridPrefixCache {
            let hybridSnapshot = hybrid.telemetrySnapshot()
            prefixHits += hybridSnapshot.prefixCacheHits
            prefixMisses += hybridSnapshot.prefixCacheMisses
            prefixSavedTokens += hybridSnapshot.prefixCacheSavedTokens
        }
        if let attention = loopForTesting.prefixCache as? PrefixCacheV2 {
            let stats = attention.stats()
            prefixHits += stats.hits
            prefixMisses += stats.misses
            prefixSavedTokens += stats.tokensSaved
        }
        if let resident = loopForTesting.residentPrefixBackend?.residentPrefixCacheStats {
            prefixHits += resident.hits
            prefixMisses += resident.misses
            prefixSavedTokens += resident.tokensSaved
        }

        let qsa = CBv2Qwen4BatchDiagnostics.snapshot()
        let capacitySnapshot = capacity()
        let loopCounters = CBv2RuntimeTelemetryRegistry.shared.existingCounters(for: loopForTesting)
        let activeDecodeRows: Int
        if capacitySnapshot.activeRequests <= 0 {
            activeDecodeRows = 0
        } else if let observation = loopCounters?.activeDecodeRowsObservation(),
            observation.recorded
        {
            activeDecodeRows = min(observation.rows, capacitySnapshot.activeRequests)
        } else if qsa.activeDecodeRows > 0 {
            activeDecodeRows = min(qsa.activeDecodeRows, capacitySnapshot.activeRequests)
        } else {
            activeDecodeRows = capacitySnapshot.activeRequests
        }

        return CBv2RuntimeTelemetrySnapshot(
            mtpRounds: mtpMetrics?.rounds ?? 0,
            mtpDraftedTokens: mtpMetrics?.draftedTokens ?? 0,
            mtpAcceptedTokens: mtpMetrics?.acceptedTokens ?? 0,
            mtpSelectedDepth: mtpMetrics?.selectedDepth ?? 0,
            mtpDecodeRowBucket: mtpMetrics?.decodeRowBucket ?? 0,
            prefixCacheHits: prefixHits,
            prefixCacheMisses: prefixMisses,
            prefixCacheSavedTokens: prefixSavedTokens,
            batchedQSACohortSteps: qsa.cohortSteps,
            activeDecodeRows: activeDecodeRows)
    }

    /// Per-reason MTP skip counts accumulated by this engine's loop.
    func mtpSkipCountsSnapshot() -> [String: Int] {
        CBv2RuntimeTelemetryRegistry.shared.existingCounters(for: loopForTesting)?
            .mtpSkipCountsSnapshot() ?? [:]
    }
}
