import Foundation
import MLX

/// Tuning parameters for concurrent Whisper window batching and SJF scheduling.
public struct WhisperBatchConfig: Sendable, Equatable {
    /// Maximum windows processed in one batched encoder/decoder pass.
    public var maxBatchSize: Int
    /// Maximum windows pulled at once from a single already-started long request.
    public var maxLongWaveBatchSize: Int
    /// Short wait before firing the first batch from idle so concurrent bursts coalesce.
    public var coalesceDelaySeconds: Double
    /// Consecutive short-only batches a waiting long request may yield before priority boost.
    public var maxShortBypassRounds: Int
    /// Maximum seconds a waiting long request may yield before priority boost.
    public var maxWaitSeconds: Double
    /// Trigger `Memory.clearCache()` after a batch when cached Metal buffers exceed this limit.
    public var cacheClearThresholdBytes: Int

    public init(
        maxBatchSize: Int = 8,
        maxLongWaveBatchSize: Int = 3,
        coalesceDelaySeconds: Double = 0.020,
        maxShortBypassRounds: Int = 3,
        maxWaitSeconds: Double = 6.0,
        cacheClearThresholdBytes: Int = 512 * 1024 * 1024
    ) {
        self.maxBatchSize = max(1, maxBatchSize)
        self.maxLongWaveBatchSize = max(1, min(maxLongWaveBatchSize, self.maxBatchSize))
        self.coalesceDelaySeconds = max(0.0, coalesceDelaySeconds)
        self.maxShortBypassRounds = max(1, maxShortBypassRounds)
        self.maxWaitSeconds = max(0.1, maxWaitSeconds)
        self.cacheClearThresholdBytes = max(0, cacheClearThresholdBytes)
    }

    /// Resolve runtime overrides from `MLX_WHISPER_BATCH_*` environment variables.
    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> WhisperBatchConfig {
        var config = WhisperBatchConfig()
        if let raw = env["MLX_WHISPER_BATCH_MAX_SIZE"].flatMap(Int.init), raw >= 1 {
            config.maxBatchSize = raw
            config.maxLongWaveBatchSize = min(config.maxLongWaveBatchSize, raw)
        }
        if let raw = env["MLX_WHISPER_BATCH_LONG_WAVE"].flatMap(Int.init), raw >= 1 {
            config.maxLongWaveBatchSize = min(raw, config.maxBatchSize)
        }
        if let raw = env["MLX_WHISPER_BATCH_COALESCE_MS"].flatMap(Double.init), raw >= 0 {
            config.coalesceDelaySeconds = raw / 1000.0
        }
        if let raw = env["MLX_WHISPER_BATCH_MAX_BYPASS"].flatMap(Int.init), raw >= 1 {
            config.maxShortBypassRounds = raw
        }
        return config
    }
}

struct WhisperBatchInput: @unchecked Sendable {
    let requestId: UUID
    let windowIndex: Int
    let windowCount: Int
    let samples: [Float]
    let windowStartSeconds: Double
    let windowSeconds: Double
    let isShortRequest: Bool
    let options: WhisperTranscriptionOptions
    let withTimestamps: Bool
    let initialPromptTokens: [Int]
    let hotwordProcessor: WhisperHotwordLogitProcessor?
    var resolvedLanguageId: Int?
    let enqueueSeq: UInt64
    let enqueuedAt: Double
}

struct WhisperWindowOutcome: Sendable {
    let windowIndex: Int
    let windowStartSeconds: Double
    let windowSeconds: Double
    let retainedTokens: [Int]
    let segments: [WhisperSegment]
    let promptTokens: Int
    let generationTokens: Int
    let detectedLanguage: String?
    let resolvedLanguageId: Int?
    let alignment: WhisperAlignmentData?
    let windowMetrics: WhisperDecoding.WindowMetrics?
    let discardedCount: Int
    let tokenDelta: String?
    let cancelled: Bool

    static func cancelled(index: Int, startSeconds: Double, durationSeconds: Double)
        -> WhisperWindowOutcome
    {
        WhisperWindowOutcome(
            windowIndex: index,
            windowStartSeconds: startSeconds,
            windowSeconds: durationSeconds,
            retainedTokens: [],
            segments: [],
            promptTokens: 0,
            generationTokens: 0,
            detectedLanguage: nil,
            resolvedLanguageId: nil,
            alignment: nil,
            windowMetrics: nil,
            discardedCount: 0,
            tokenDelta: nil,
            cancelled: true
        )
    }
}

/// Deterministic shortest-job-first queue with bounded anti-starvation.
struct WhisperBatchQueue {
    private struct RequestMeta {
        var remainingQueued: Int
        var hasStarted: Bool
        var skippedShortRounds: Int
        var oldestEnqueuedAt: Double
        var oldestSeq: UInt64
        var isShort: Bool
    }

    private(set) var items: [WhisperBatchInput] = []
    private var metaByRequest: [UUID: RequestMeta] = [:]

    var isEmpty: Bool { items.isEmpty }
    var count: Int { items.count }

    var hasLongRequest: Bool {
        metaByRequest.values.contains { !$0.isShort && $0.remainingQueued > 0 }
    }

    var shortCount: Int {
        items.reduce(0) { $0 + ($1.isShortRequest ? 1 : 0) }
    }

    mutating func enqueue(_ newItems: [WhisperBatchInput]) {
        guard !newItems.isEmpty else { return }
        for item in newItems {
            items.append(item)
            if var meta = metaByRequest[item.requestId] {
                meta.remainingQueued += 1
                meta.oldestEnqueuedAt = min(meta.oldestEnqueuedAt, item.enqueuedAt)
                meta.oldestSeq = min(meta.oldestSeq, item.enqueueSeq)
                metaByRequest[item.requestId] = meta
            } else {
                metaByRequest[item.requestId] = RequestMeta(
                    remainingQueued: 1,
                    hasStarted: false,
                    skippedShortRounds: 0,
                    oldestEnqueuedAt: item.enqueuedAt,
                    oldestSeq: item.enqueueSeq,
                    isShort: item.isShortRequest
                )
            }
        }
    }

    mutating func remove(requestId: UUID) -> [WhisperBatchInput] {
        var removed: [WhisperBatchInput] = []
        items.removeAll { item in
            if item.requestId == requestId {
                removed.append(item)
                return true
            }
            return false
        }
        metaByRequest.removeValue(forKey: requestId)
        return removed
    }

    mutating func updateLanguageId(requestId: UUID, languageId: Int) {
        for idx in items.indices where items[idx].requestId == requestId {
            if items[idx].resolvedLanguageId == nil {
                items[idx].resolvedLanguageId = languageId
            }
        }
    }

    mutating func popNextBatch(config: WhisperBatchConfig, now: Double) -> [WhisperBatchInput] {
        guard !items.isEmpty else { return [] }

        let starvedLongId = findStarvedLongRequest(config: config, now: now)
        if let starvedLongId {
            return popLongRequestBatch(requestId: starvedLongId, config: config)
        }

        if items.contains(where: \.isShortRequest) {
            var batch: [WhisperBatchInput] = []
            var remaining: [WhisperBatchInput] = []
            remaining.reserveCapacity(items.count)

            let shortCandidates = items.filter(\.isShortRequest)
                .sorted { $0.enqueueSeq < $1.enqueueSeq }
            let selectedSeqs = Set(shortCandidates.prefix(config.maxBatchSize).map(\.enqueueSeq))

            for item in items {
                if item.isShortRequest && selectedSeqs.contains(item.enqueueSeq) {
                    batch.append(item)
                } else {
                    remaining.append(item)
                }
            }
            batch.sort { $0.enqueueSeq < $1.enqueueSeq }
            items = remaining

            for item in batch {
                markDispatched(item)
            }
            // Age every long request that yielded this round to prevent starvation.
            for (reqId, var meta) in metaByRequest where !meta.isShort && meta.remainingQueued > 0 {
                meta.skippedShortRounds += 1
                metaByRequest[reqId] = meta
            }
            return batch
        }

        guard let targetLongId = pickShortestLongRequest() else {
            let one = items.removeFirst()
            markDispatched(one)
            return [one]
        }
        return popLongRequestBatch(requestId: targetLongId, config: config)
    }

    private func findStarvedLongRequest(config: WhisperBatchConfig, now: Double) -> UUID? {
        metaByRequest.compactMap { reqId, meta -> (UUID, Int, Double, UInt64)? in
            guard !meta.isShort, meta.remainingQueued > 0 else { return nil }
            let waited = now - meta.oldestEnqueuedAt
            guard meta.skippedShortRounds >= config.maxShortBypassRounds
                || waited >= config.maxWaitSeconds
            else {
                return nil
            }
            return (reqId, meta.skippedShortRounds, waited, meta.oldestSeq)
        }
        .sorted { lhs, rhs in
            if lhs.1 != rhs.1 { return lhs.1 > rhs.1 }
            if lhs.2 != rhs.2 { return lhs.2 > rhs.2 }
            return lhs.3 < rhs.3
        }
        .first?.0
    }

    private func pickShortestLongRequest() -> UUID? {
        metaByRequest.compactMap { reqId, meta -> (UUID, Int, UInt64)? in
            guard !meta.isShort, meta.remainingQueued > 0 else { return nil }
            return (reqId, meta.remainingQueued, meta.oldestSeq)
        }
        .sorted { lhs, rhs in
            if lhs.1 != rhs.1 { return lhs.1 < rhs.1 }
            return lhs.2 < rhs.2
        }
        .first?.0
    }

    private mutating func popLongRequestBatch(
        requestId: UUID,
        config: WhisperBatchConfig
    ) -> [WhisperBatchInput] {
        guard let meta = metaByRequest[requestId] else { return [] }
        // Run window 0 alone first so auto-detected language propagates and a short clip
        // arriving right after a long upload only waits for one window instead of a full wave.
        let limit = meta.hasStarted ? config.maxLongWaveBatchSize : 1

        var candidates = items.filter { $0.requestId == requestId }
        candidates.sort { $0.windowIndex < $1.windowIndex }
        let chosen = Array(candidates.prefix(limit))
        let chosenIndices = Set(chosen.map(\.windowIndex))

        items.removeAll { $0.requestId == requestId && chosenIndices.contains($0.windowIndex) }
        for item in chosen {
            markDispatched(item)
        }
        if var updated = metaByRequest[requestId] {
            updated.skippedShortRounds = 0
            metaByRequest[requestId] = updated
        }
        return chosen
    }

    private mutating func markDispatched(_ item: WhisperBatchInput) {
        guard var meta = metaByRequest[item.requestId] else { return }
        meta.hasStarted = true
        meta.remainingQueued = max(0, meta.remainingQueued - 1)
        if meta.remainingQueued == 0 {
            metaByRequest.removeValue(forKey: item.requestId)
        } else {
            metaByRequest[item.requestId] = meta
        }
    }
}

protocol WhisperBatchExecuting: AnyObject, Sendable {
    var config: WhisperConfig { get }
    var tokenizer: WhisperTokenizer { get }
    var hasAlignmentHeads: Bool { get }
    func executeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void
    ) throws
    func detectLanguage(pcm16kMono samples: [Float]) throws -> String
    func assembleTokens(_ tokens: [Int]) -> String
    func currentPeakMemoryBytes() -> Int
    func currentCacheMemoryBytes() -> Int
    func releaseMetalCache()
    func unload()
}

/// Event-driven single-worker GPU scheduler owning `WhisperModel` execution.
/// Accepts concurrent submissions without blocking Swift's cooperative thread pool.
final class WhisperBatchScheduler: @unchecked Sendable {
    private final class PendingRequest {
        let id: UUID
        let options: WhisperTranscriptionOptions
        let durationSeconds: Double
        let totalWindows: Int
        let startTime: Double
        let onEvent: (@Sendable (WhisperStreamEvent) -> Void)?
        let continuation: CheckedContinuation<WhisperTranscriptionResult, Error>
        var outcomes: [WhisperWindowOutcome?]
        var completedCount: Int = 0
        var nextEmitIndex: Int = 0
        var resolvedLanguageId: Int?
        var cancelled: Bool = false
        var finished: Bool = false

        init(
            id: UUID,
            options: WhisperTranscriptionOptions,
            durationSeconds: Double,
            totalWindows: Int,
            startTime: Double,
            resolvedLanguageId: Int?,
            onEvent: (@Sendable (WhisperStreamEvent) -> Void)?,
            continuation: CheckedContinuation<WhisperTranscriptionResult, Error>
        ) {
            self.id = id
            self.options = options
            self.durationSeconds = durationSeconds
            self.totalWindows = totalWindows
            self.startTime = startTime
            self.resolvedLanguageId = resolvedLanguageId
            self.onEvent = onEvent
            self.continuation = continuation
            self.outcomes = Array(repeating: nil, count: totalWindows)
        }
    }

    private enum ControlOp {
        case detectLanguage([Float], CheckedContinuation<String, Error>)
        case releaseCache(CheckedContinuation<Void, Never>)
        case unload(CheckedContinuation<Void, Never>)
    }

    private let executor: any WhisperBatchExecuting
    private let batchConfig: WhisperBatchConfig
    private let workerQueue = DispatchQueue(label: "mlx.whisper.batch.gpu", qos: .userInitiated)
    private let lock = NSLock()
    private let clock: @Sendable () -> Double

    private var queue = WhisperBatchQueue()
    private var requests: [UUID: PendingRequest] = [:]
    private var cancelledIds: Set<UUID> = []
    private var controlOps: [ControlOp] = []
    private var nextSeq: UInt64 = 0
    private var workerRunning: Bool = false
    private var coalesceScheduled: Bool = false
    private var coalesceGeneration: UInt64 = 0

    init(
        executor: any WhisperBatchExecuting,
        config: WhisperBatchConfig = .fromEnvironment(),
        clock: @escaping @Sendable () -> Double = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.executor = executor
        self.batchConfig = config
        self.clock = clock
    }

    func transcribe(
        pcm16kMono samples: [Float],
        options: WhisperTranscriptionOptions,
        onEvent: (@Sendable (WhisperStreamEvent) -> Void)? = nil
    ) async throws -> WhisperTranscriptionResult {
        try Task.checkCancellation()
        let startTime = clock()
        let totalSamples = samples.count
        let durationSeconds = Double(totalSamples) / Double(WhisperAudioConfig.sampleRate)

        guard totalSamples > 0 else {
            let empty = WhisperTranscriptionResult(
                text: "",
                segments: [],
                detectedLanguage: options.language,
                durationSeconds: 0,
                promptTokens: 0,
                generationTokens: 0,
                elapsedSeconds: max(0.0, clock() - startTime),
                peakMemoryBytes: 0
            )
            onEvent?(.completed(empty))
            return empty
        }

        let windows = WhisperAudio.splitIntoWindows(samples: samples)
        let isShort = windows.count == 1
        let withTimestamps: Bool
        if isShort {
            withTimestamps = options.withTimestamps
        } else {
            withTimestamps = true
        }
        let tokenizer = executor.tokenizer
        let initialPromptTokens = options.initialPrompt.map { tokenizer.encodePromptText($0) } ?? []
        let hotwordProcessor = WhisperHotwordLogitProcessor(
            tokenizer: tokenizer,
            hotwords: options.hotwords
        )
        let resolvedLangId = tokenizer.resolveLanguage(options.language)
        let requestId = UUID()

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let workItems: [WhisperBatchInput] = windows.enumerated().map { idx, window in
                    let slice =
                        windows.count == 1
                        ? samples
                        : Array(samples[window.startSample ..< window.endSample])
                    let seq = allocateSeq()
                    return WhisperBatchInput(
                        requestId: requestId,
                        windowIndex: window.index,
                        windowCount: windows.count,
                        samples: slice,
                        windowStartSeconds: window.startSeconds,
                        windowSeconds: window.durationSeconds,
                        isShortRequest: isShort,
                        options: options,
                        withTimestamps: withTimestamps,
                        initialPromptTokens: idx == 0 ? initialPromptTokens : [],
                        hotwordProcessor: hotwordProcessor,
                        resolvedLanguageId: resolvedLangId,
                        enqueueSeq: seq,
                        enqueuedAt: startTime
                    )
                }

                let pending = PendingRequest(
                    id: requestId,
                    options: options,
                    durationSeconds: durationSeconds,
                    totalWindows: windows.count,
                    startTime: startTime,
                    resolvedLanguageId: resolvedLangId,
                    onEvent: onEvent,
                    continuation: continuation
                )

                var alreadyCancelled = false
                lock.lock()
                if cancelledIds.remove(requestId) != nil {
                    alreadyCancelled = true
                } else {
                    requests[requestId] = pending
                    queue.enqueue(workItems)
                    scheduleWorkerLocked()
                }
                lock.unlock()

                if alreadyCancelled {
                    continuation.resume(throwing: CancellationError())
                }
            }
        } onCancel: {
            cancel(requestId: requestId)
        }
    }

    func detectLanguage(pcm16kMono samples: [Float]) async throws -> String {
        try Task.checkCancellation()
        return try await withCheckedThrowingContinuation { continuation in
            lock.lock()
            controlOps.append(.detectLanguage(samples, continuation))
            scheduleImmediateWorkerLocked()
            lock.unlock()
        }
    }

    func releaseMetalCache() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            controlOps.append(.releaseCache(continuation))
            scheduleImmediateWorkerLocked()
            lock.unlock()
        }
    }

    func unload() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            controlOps.append(.unload(continuation))
            scheduleImmediateWorkerLocked()
            lock.unlock()
        }
    }

    private func allocateSeq() -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        nextSeq += 1
        return nextSeq
    }

    private func cancel(requestId: UUID) {
        var toResume: CheckedContinuation<WhisperTranscriptionResult, Error>?
        lock.lock()
        if let pending = requests[requestId] {
            pending.cancelled = true
            _ = queue.remove(requestId: requestId)
            if !pending.finished {
                pending.finished = true
                toResume = pending.continuation
                requests.removeValue(forKey: requestId)
            }
        } else {
            cancelledIds.insert(requestId)
        }
        lock.unlock()
        toResume?.resume(throwing: CancellationError())
    }

    private func scheduleImmediateWorkerLocked() {
        coalesceGeneration &+= 1
        coalesceScheduled = false
        guard !workerRunning else { return }
        workerRunning = true
        workerQueue.async { [weak self] in
            self?.drainLoop()
        }
    }

    private func scheduleWorkerLocked() {
        guard !workerRunning else { return }
        let shouldStartImmediately =
            batchConfig.coalesceDelaySeconds <= 0
            || queue.hasLongRequest
            || queue.shortCount >= batchConfig.maxBatchSize
            || !controlOps.isEmpty

        if shouldStartImmediately {
            scheduleImmediateWorkerLocked()
            return
        }

        // Start a single non-resetting coalesce window so a solo clip pays at most one delay.
        guard !coalesceScheduled else { return }
        coalesceScheduled = true
        let generation = coalesceGeneration
        let delay = batchConfig.coalesceDelaySeconds
        workerQueue.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self else { return }
            self.lock.lock()
            guard self.coalesceGeneration == generation, !self.workerRunning else {
                self.lock.unlock()
                return
            }
            self.coalesceScheduled = false
            guard !self.queue.isEmpty || !self.controlOps.isEmpty else {
                self.lock.unlock()
                return
            }
            self.workerRunning = true
            self.lock.unlock()
            self.drainLoop()
        }
    }

    private func drainLoop() {
        while true {
            var nextControl: ControlOp?
            var batch: [WhisperBatchInput] = []

            lock.lock()
            if !controlOps.isEmpty {
                nextControl = controlOps.removeFirst()
            } else {
                batch = queue.popNextBatch(config: batchConfig, now: clock())
                if batch.isEmpty {
                    workerRunning = false
                    lock.unlock()
                    return
                }
            }
            lock.unlock()

            if let nextControl {
                handleControl(nextControl)
                continue
            }

            execute(batch: batch)

            if batchConfig.cacheClearThresholdBytes > 0,
                executor.currentCacheMemoryBytes() > batchConfig.cacheClearThresholdBytes
            {
                executor.releaseMetalCache()
            }
        }
    }

    private func handleControl(_ op: ControlOp) {
        switch op {
        case .detectLanguage(let samples, let continuation):
            do {
                let language = try executor.detectLanguage(pcm16kMono: samples)
                continuation.resume(returning: language)
            } catch {
                continuation.resume(throwing: error)
            }
        case .releaseCache(let continuation):
            executor.releaseMetalCache()
            continuation.resume()
        case .unload(let continuation):
            executor.unload()
            continuation.resume()
        }
    }

    private func execute(batch: [WhisperBatchInput]) {
        do {
            try executor.executeBatch(
                batch,
                isCancelled: { [weak self] requestId in
                    guard let self else { return true }
                    self.lock.lock()
                    defer { self.lock.unlock() }
                    guard let pending = self.requests[requestId] else { return true }
                    return pending.cancelled
                },
                onLanguageDetected: { [weak self] requestId, languageId in
                    guard let self else { return }
                    self.lock.lock()
                    if let pending = self.requests[requestId], pending.resolvedLanguageId == nil {
                        pending.resolvedLanguageId = languageId
                    }
                    self.queue.updateLanguageId(requestId: requestId, languageId: languageId)
                    self.lock.unlock()
                },
                onWindowComplete: { [weak self] slotIndex, outcome in
                    guard let self else { return }
                    let item = batch[slotIndex]
                    self.recordWindowOutcome(requestId: item.requestId, outcome: outcome)
                }
            )
        } catch {
            failRequests(in: batch, error: error)
        }
    }

    private func failRequests(in batch: [WhisperBatchInput], error: Error) {
        let uniqueIds = Set(batch.map(\.requestId))
        var toFail: [CheckedContinuation<WhisperTranscriptionResult, Error>] = []
        lock.lock()
        for reqId in uniqueIds {
            _ = queue.remove(requestId: reqId)
            if let pending = requests.removeValue(forKey: reqId), !pending.finished {
                pending.finished = true
                toFail.append(pending.continuation)
            }
        }
        lock.unlock()
        for cont in toFail {
            cont.resume(throwing: error)
        }
    }

    private func recordWindowOutcome(requestId: UUID, outcome: WhisperWindowOutcome) {
        var readyResult: (PendingRequest, WhisperTranscriptionResult)?
        var streamEvents: (
            (@Sendable (WhisperStreamEvent) -> Void),
            [WhisperStreamEvent]
        )?

        lock.lock()
        guard let pending = requests[requestId], !pending.finished, !pending.cancelled else {
            lock.unlock()
            return
        }
        let idx = outcome.windowIndex
        if idx >= 0 && idx < pending.totalWindows && pending.outcomes[idx] == nil {
            pending.outcomes[idx] = outcome
            pending.completedCount += 1
            if pending.resolvedLanguageId == nil, let langId = outcome.resolvedLanguageId {
                pending.resolvedLanguageId = langId
            }
        }

        if let onEvent = pending.onEvent {
            var events: [WhisperStreamEvent] = []
            while pending.nextEmitIndex < pending.totalWindows,
                let next = pending.outcomes[pending.nextEmitIndex]
            {
                if let delta = next.tokenDelta, !delta.isEmpty {
                    events.append(.token(delta))
                }
                for seg in next.segments {
                    events.append(.segment(seg))
                }
                pending.nextEmitIndex += 1
            }
            if !events.isEmpty {
                streamEvents = (onEvent, events)
            }
        }

        if pending.completedCount == pending.totalWindows {
            pending.finished = true
            requests.removeValue(forKey: requestId)
            let result = assembleResult(for: pending)
            readyResult = (pending, result)
        }
        lock.unlock()

        if let (onEvent, events) = streamEvents {
            for event in events {
                onEvent(event)
            }
        }
        if let (pending, result) = readyResult {
            pending.onEvent?(.completed(result))
            pending.continuation.resume(returning: result)
        }
    }

    private func assembleResult(for pending: PendingRequest) -> WhisperTranscriptionResult {
        var allTokens: [Int] = []
        var allSegments: [WhisperSegment] = []
        var windowMetrics: [WhisperDecoding.WindowMetrics] = []
        var totalPromptTokens = 0
        var totalGenerationTokens = 0
        var totalDiscarded = 0
        var detectedLanguage: String? =
            pending.resolvedLanguageId.flatMap { executor.tokenizer.idToLanguage[$0] }
            ?? pending.options.language
        var singleWindowAlignment: WhisperAlignmentData? = nil

        for outcome in pending.outcomes.compactMap({ $0 }) {
            if detectedLanguage == nil {
                detectedLanguage = outcome.detectedLanguage
            }
            totalPromptTokens += outcome.promptTokens
            totalGenerationTokens += outcome.generationTokens
            totalDiscarded += outcome.discardedCount
            allTokens.append(contentsOf: outcome.retainedTokens)
            allSegments.append(contentsOf: outcome.segments)
            if let metric = outcome.windowMetrics {
                windowMetrics.append(metric)
            }
            if pending.totalWindows == 1, let align = outcome.alignment {
                singleWindowAlignment = align
            }
        }

        let fullText = executor.assembleTokens(allTokens)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if fullText.isEmpty {
            singleWindowAlignment = nil
        }
        let metrics = WhisperDecoding.aggregateDecodeMetrics(
            windows: windowMetrics,
            fullText: fullText
        )
        return WhisperTranscriptionResult(
            text: fullText,
            segments: allSegments,
            detectedLanguage: detectedLanguage,
            durationSeconds: pending.durationSeconds,
            promptTokens: totalPromptTokens,
            generationTokens: totalGenerationTokens,
            elapsedSeconds: max(0.0, clock() - pending.startTime),
            peakMemoryBytes: executor.currentPeakMemoryBytes(),
            alignment: singleWindowAlignment,
            noSpeechProb: metrics.noSpeechProb.map(Double.init),
            avgLogprob: metrics.avgLogprob.map(Double.init),
            compressionRatio: metrics.compressionRatio.map(Double.init),
            discardedHallucinationSegments: totalDiscarded,
            speechGroups: allSegments.isEmpty ? 0 : 1
        )
    }
}
