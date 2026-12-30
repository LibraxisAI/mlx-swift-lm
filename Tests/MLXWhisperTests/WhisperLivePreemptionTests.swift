import Foundation
import MLX
import Testing

@testable import MLXWhisper

@Suite("MLXWhisper live dictation preemption and cooperative yields")
struct WhisperLivePreemptionTests {
    // MARK: - 1. Duration Classification, Timestamps, Env Config & Background Coalescing

    @Test("Duration thresholds classify live vs chunk vs multi-window and preserve timestamps")
    func durationClassificationAndBackgroundCoalescing() async throws {
        let envConfig = WhisperBatchConfig.fromEnvironment([
            "MLX_WHISPER_BATCH_MAX_SIZE": "6",
            "MLX_WHISPER_BATCH_LIVE_MAX_SECONDS": "9.5",
            "MLX_WHISPER_BATCH_ENCODER_MICRO_BATCH": "9",
            "MLX_WHISPER_BATCH_YIELD_STRIDE": "3",
            "MLX_WHISPER_BATCH_MAX_LIVE_YIELD_BURST": "0",
            "MLX_WHISPER_BATCH_MAX_YIELDS_PER_BATCH": "0",
            "MLX_WHISPER_BATCH_MAX_PREEMPT_WAIT_MS": "2500",
        ])
        #expect(envConfig.maxBatchSize == 6)
        #expect(envConfig.livePriorityMaxSeconds == 9.5)
        #expect(envConfig.backgroundEncoderMicroBatchSize == 6)
        #expect(envConfig.yieldStride == 3)
        #expect(envConfig.maxLiveYieldBurst == 0)
        #expect(envConfig.maxYieldsPerBatch == 0)
        #expect(envConfig.maxPreemptWaitSeconds == 2.5)

        let nanConfig = WhisperBatchConfig(
            livePriorityMaxSeconds: .nan,
            maxLiveYieldBurst: -3,
            maxYieldsPerBatch: -1,
            maxPreemptWaitSeconds: .infinity
        )
        #expect(nanConfig.livePriorityMaxSeconds == 0.0)
        #expect(nanConfig.maxLiveYieldBurst == 0)
        #expect(nanConfig.maxPreemptWaitSeconds == 0.0)
        #expect(nanConfig.maxYieldsPerBatch == 0)

        let tok = try SyntheticWhisperFixture.makeTokenizer()
        let executor = SyntheticBatchExecutor(tokenizer: tok)
        let scheduler = WhisperBatchScheduler(
            executor: executor,
            config: WhisperBatchConfig(
                maxBatchSize: 8,
                maxLongWaveBatchSize: 3,
                coalesceDelaySeconds: 0.0,
                livePriorityMaxSeconds: 12.0
            )
        )

        let cases:
            [(samples: Int, withTimestamps: Bool, isLive: Bool, windows: Int, expectedTs: Bool)] = [
                (16_000 * 6, true, true, 1, true),
                (16_000 * 12, true, true, 1, true),
                (16_000 * 12 + 16, true, false, 1, true),
                (16_000 * 15, true, false, 1, true),
                (16_000 * 28, true, false, 1, true),
                (16_000 * 28, false, false, 1, false),
                (16_000 * 31, false, false, 2, true),
            ]

        for testCase in cases {
            executor.resetRecords()
            let pcm = [Float](repeating: 0.05, count: testCase.samples)
            _ = try await scheduler.transcribe(
                pcm16kMono: pcm,
                options: .init(language: "pl", withTimestamps: testCase.withTimestamps)
            )
            let items = executor.recordedItems
            #expect(items.count == testCase.windows)
            #expect(items.allSatisfy { $0.isShortRequest == testCase.isLive })
            #expect(items.allSatisfy { $0.windowCount == testCase.windows })
            #expect(items.allSatisfy { $0.withTimestamps == testCase.expectedTs })
        }

        // Concurrent single-window background bursts coalesce into one batch.
        let coalesceExecutor = SyntheticBatchExecutor(tokenizer: tok)
        let coalesceScheduler = WhisperBatchScheduler(
            executor: coalesceExecutor,
            config: WhisperBatchConfig(
                maxBatchSize: 8,
                maxLongWaveBatchSize: 3,
                coalesceDelaySeconds: 0.060,
                livePriorityMaxSeconds: 12.0
            )
        )

        let pcm15 = [Float](repeating: 0.05, count: 16_000 * 15)
        async let c1 = coalesceScheduler.transcribe(
            pcm16kMono: pcm15, options: .init(language: "pl"))
        async let c2 = coalesceScheduler.transcribe(
            pcm16kMono: pcm15, options: .init(language: "pl"))
        async let c3 = coalesceScheduler.transcribe(
            pcm16kMono: pcm15, options: .init(language: "pl"))
        async let c4 = coalesceScheduler.transcribe(
            pcm16kMono: pcm15, options: .init(language: "pl"))
        async let c5 = coalesceScheduler.transcribe(
            pcm16kMono: pcm15, options: .init(language: "pl"))
        let results15 = try await [c1, c2, c3, c4, c5]
        #expect(results15.count == 5)
        #expect(coalesceExecutor.recordedBatchSizes.contains(5))

        coalesceExecutor.resetRecords()
        let pcm28 = [Float](repeating: 0.05, count: 16_000 * 28)
        async let b1 = coalesceScheduler.transcribe(
            pcm16kMono: pcm28, options: .init(language: "pl"))
        async let b2 = coalesceScheduler.transcribe(
            pcm16kMono: pcm28, options: .init(language: "pl"))
        async let b3 = coalesceScheduler.transcribe(
            pcm16kMono: pcm28, options: .init(language: "pl"))
        async let b4 = coalesceScheduler.transcribe(
            pcm16kMono: pcm28, options: .init(language: "pl"))
        let results28 = try await [b1, b2, b3, b4]
        #expect(results28.count == 4)
        #expect(coalesceExecutor.recordedBatchSizes.contains(4))
    }

    // MARK: - 2. Solo 1x28s & 4x28s Preemption Without Coalesce Delay

    @Test("Live clip preempts running 1x28s, running 4x28s, and idle-coalescing 28s without delay")
    func livePreemptsSoloAndMultiChunkBackgroundWithoutCoalesceDelay() async throws {
        let tok = try SyntheticWhisperFixture.makeTokenizer()
        let pcm28 = [Float](repeating: 0.05, count: 16_000 * 28)
        let pcm6 = [Float](repeating: 0.05, count: 16_000 * 6)

        for bgCount in [1, 4] {
            let bgStarted = PreemptionSignal()
            let state = PreemptionRecorder()
            let executor = SyntheticBatchExecutor(
                tokenizer: tok,
                onExecute: { items, yieldControl, _ in
                    let isLive = items.allSatisfy(\.isShortRequest)
                    if !isLive {
                        state.record("bg:start:\(items.count)")
                        state.setSawYieldControl(yieldControl != nil)
                        bgStarted.signal()
                        guard let yieldControl else {
                            Issue.record("Expected yieldControl on \(bgCount)x28s background batch")
                            return
                        }
                        let deadline = ProcessInfo.processInfo.systemUptime + 2.0
                        while !yieldControl.shouldYield()
                            && ProcessInfo.processInfo.systemUptime < deadline
                        {
                            Thread.sleep(forTimeInterval: 0.002)
                        }
                        state.setSawShouldYield(yieldControl.shouldYield())
                        yieldControl.yieldNow()
                        state.record("bg:end")
                    } else {
                        state.record("live:start")
                        state.record("live:end")
                    }
                }
            )
            let scheduler = WhisperBatchScheduler(
                executor: executor,
                config: WhisperBatchConfig(
                    maxBatchSize: 8,
                    coalesceDelaySeconds: 0.500,
                    livePriorityMaxSeconds: 12.0,
                    maxLiveYieldBurst: 2,
                    maxYieldsPerBatch: 8,
                    maxPreemptWaitSeconds: 6.0
                )
            )

            let bgTasks = (0 ..< bgCount).map { _ in
                Task {
                    try await scheduler.transcribe(
                        pcm16kMono: pcm28, options: .init(language: "pl"))
                }
            }
            await bgStarted.wait()

            let liveStart = ProcessInfo.processInfo.systemUptime
            let liveResult = try await scheduler.transcribe(
                pcm16kMono: pcm6,
                options: .init(language: "pl")
            )
            let liveElapsed = ProcessInfo.processInfo.systemUptime - liveStart

            for task in bgTasks {
                _ = try await task.value
            }

            #expect(liveResult.text == "ok")
            #expect(state.sawYieldControl)
            #expect(state.sawShouldYield)
            #expect(liveElapsed < 0.250)
            #expect(state.events == ["bg:start:\(bgCount)", "live:start", "live:end", "bg:end"])
        }

        // Live clip arriving while 1x28s sits in the idle 500ms coalesce timer bypasses the wait.
        let idleState = PreemptionRecorder()
        let idleExecutor = SyntheticBatchExecutor(
            tokenizer: tok,
            onExecute: { items, _, _ in
                if items.allSatisfy(\.isShortRequest) {
                    idleState.record("live:start")
                    idleState.record("live:end")
                } else {
                    idleState.record("bg:start")
                    idleState.record("bg:end")
                }
            }
        )
        let idleScheduler = WhisperBatchScheduler(
            executor: idleExecutor,
            config: WhisperBatchConfig(
                maxBatchSize: 8,
                coalesceDelaySeconds: 0.500,
                livePriorityMaxSeconds: 12.0
            )
        )
        let bgTask = Task {
            try await idleScheduler.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
        }
        try await Task.sleep(for: .milliseconds(20))
        let liveStart = ProcessInfo.processInfo.systemUptime
        _ = try await idleScheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
        let liveElapsed = ProcessInfo.processInfo.systemUptime - liveStart
        _ = try await bgTask.value

        #expect(liveElapsed < 0.250)
        #expect(idleState.events == ["live:start", "live:end", "bg:start", "bg:end"])
    }

    // MARK: - 3. Burst Cap, Yield Budget, Fake Clock, Cancelled Live & Anti-Starvation

    @Test("Enforces burst cap, yield credit rules, fake-clock wait budget, and anti-starvation")
    func burstCapYieldBudgetFakeClockCancelledLiveAndAntiStarvation() async throws {
        let tok = try SyntheticWhisperFixture.makeTokenizer()
        let pcm28 = [Float](repeating: 0.05, count: 16_000 * 28)
        let pcm6 = [Float](repeating: 0.05, count: 16_000 * 6)

        // 3a + 3b: burst cap = 2 with 3 queued live clips, and maxYieldsPerBatch = 1.
        do {
            let bgStarted = PreemptionSignal()
            let proceed = DispatchSemaphore(value: 0)
            let state = PreemptionRecorder()
            let executor = SyntheticBatchExecutor(
                tokenizer: tok,
                onExecute: { items, yieldControl, _ in
                    if !items.allSatisfy(\.isShortRequest) {
                        bgStarted.signal()
                        proceed.wait()
                        guard let yieldControl else {
                            Issue.record("Expected yieldControl on background batch")
                            return
                        }
                        yieldControl.yieldNow()
                        state.record("bg:afterYield")
                        state.setAfterFirstYield(yieldControl.shouldYield())
                    } else {
                        state.record("live")
                    }
                }
            )
            let scheduler = WhisperBatchScheduler(
                executor: executor,
                config: WhisperBatchConfig(
                    maxBatchSize: 1,
                    coalesceDelaySeconds: 0.0,
                    maxLiveYieldBurst: 2,
                    maxYieldsPerBatch: 1,
                    maxPreemptWaitSeconds: 6.0
                )
            )
            let bgTask = Task {
                try await scheduler.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
            }
            await bgStarted.wait()

            let liveTasks = (0 ..< 3).map { _ in
                Task {
                    try await scheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
                }
            }
            try await Task.sleep(for: .milliseconds(30))
            proceed.signal()

            _ = try await bgTask.value
            for task in liveTasks {
                _ = try await task.value
            }
            // Burst cap serves at most 2 live batches during the single pause; the 3rd runs after.
            #expect(state.events == ["live", "live", "bg:afterYield", "live"])
            #expect(state.afterFirstYield == false)
        }

        // 3c: Cancelled live request before popLiveBatch does NOT burn a yield credit.
        do {
            let bgStarted = PreemptionSignal()
            let sawLiveQueued = PreemptionSignal()
            let emptyYieldDone = PreemptionSignal()
            let state = PreemptionRecorder()
            let executor = SyntheticBatchExecutor(
                tokenizer: tok,
                onExecute: { items, yieldControl, _ in
                    if !items.allSatisfy(\.isShortRequest) {
                        bgStarted.signal()
                        guard let yieldControl else {
                            Issue.record("Expected yieldControl on background batch")
                            return
                        }
                        let deadline1 = ProcessInfo.processInfo.systemUptime + 2.0
                        while !yieldControl.shouldYield()
                            && ProcessInfo.processInfo.systemUptime < deadline1
                        {
                            Thread.sleep(forTimeInterval: 0.002)
                        }
                        state.setSawShouldYield(yieldControl.shouldYield())
                        sawLiveQueued.signal()
                        // Wait until the cancelled task removes itself, then call yieldNow().
                        let cancelDeadline = ProcessInfo.processInfo.systemUptime + 2.0
                        while yieldControl.shouldYield()
                            && ProcessInfo.processInfo.systemUptime < cancelDeadline
                        {
                            Thread.sleep(forTimeInterval: 0.002)
                        }
                        yieldControl.yieldNow()
                        // Signal only after the empty yieldNow() returns so realLive
                        // cannot race in and be served by the first yieldNow().
                        emptyYieldDone.signal()
                        // Now wait for the real live request; the 1 yield credit must remain intact.
                        let deadline2 = ProcessInfo.processInfo.systemUptime + 2.0
                        while !yieldControl.shouldYield()
                            && ProcessInfo.processInfo.systemUptime < deadline2
                        {
                            Thread.sleep(forTimeInterval: 0.002)
                        }
                        state.setSawSecondLiveReady(yieldControl.shouldYield())
                        yieldControl.yieldNow()
                        state.setAfterFirstYield(yieldControl.shouldYield())
                    } else {
                        state.record("live")
                    }
                }
            )
            let scheduler = WhisperBatchScheduler(
                executor: executor,
                config: WhisperBatchConfig(
                    maxBatchSize: 1,
                    coalesceDelaySeconds: 0.0,
                    maxLiveYieldBurst: 1,
                    maxYieldsPerBatch: 1,
                    maxPreemptWaitSeconds: 6.0
                )
            )
            let bgTask = Task {
                try await scheduler.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
            }
            await bgStarted.wait()

            let cancelledLive = Task {
                try await scheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
            }
            await sawLiveQueued.wait()
            cancelledLive.cancel()
            do {
                _ = try await cancelledLive.value
                Issue.record("Expected cancelledLive to throw CancellationError")
            } catch is CancellationError {
                // expected
            }

            await emptyYieldDone.wait()
            #expect(state.events.isEmpty)

            let realLive = Task {
                try await scheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
            }
            _ = try await realLive.value
            _ = try await bgTask.value

            #expect(state.sawShouldYield)
            #expect(state.sawSecondLiveReady)
            #expect(state.afterFirstYield == false)
            #expect(state.events == ["live"])
        }

        // 3d: Fake-clock maxPreemptWaitSeconds stops burst at 1 and blocks further yields.
        do {
            let fakeClock = FakeClock(initial: 100.0)
            let bgStarted = PreemptionSignal()
            let proceed = DispatchSemaphore(value: 0)
            let state = PreemptionRecorder()
            let executor = SyntheticBatchExecutor(
                tokenizer: tok,
                onExecute: { items, yieldControl, _ in
                    if !items.allSatisfy(\.isShortRequest) {
                        bgStarted.signal()
                        proceed.wait()
                        guard let yieldControl else {
                            Issue.record("Expected yieldControl on background batch")
                            return
                        }
                        yieldControl.yieldNow()
                        state.record("bg:afterYield")
                        state.setAfterFirstYield(yieldControl.shouldYield())
                    } else {
                        state.record("live")
                        fakeClock.advance(by: 2.0)
                    }
                }
            )
            let scheduler = WhisperBatchScheduler(
                executor: executor,
                config: WhisperBatchConfig(
                    maxBatchSize: 1,
                    coalesceDelaySeconds: 0.0,
                    maxLiveYieldBurst: 2,
                    maxYieldsPerBatch: 8,
                    maxPreemptWaitSeconds: 2.0
                ),
                clock: { fakeClock.now() }
            )
            let bgTask = Task {
                try await scheduler.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
            }
            await bgStarted.wait()

            let live1 = Task {
                try await scheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
            }
            let live2 = Task {
                try await scheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
            }
            try await Task.sleep(for: .milliseconds(30))
            proceed.signal()

            _ = try await bgTask.value
            _ = try await live1.value
            _ = try await live2.value

            #expect(state.events == ["live", "bg:afterYield", "live"])
            #expect(state.afterFirstYield == false)
        }

        // 3e: Queue anti-starvation prioritizes starved chunk even past maxBatchSize, and
        // scheduler executes anti-starvation batches with yieldControl == nil.
        do {
            var queue = WhisperBatchQueue()
            let config = WhisperBatchConfig(
                maxBatchSize: 4,
                coalesceDelaySeconds: 0.0,
                maxShortBypassRounds: 3,
                maxWaitSeconds: 5.0
            )
            var starvedChunkId = UUID()
            for idx in 0 ..< 10 {
                let reqId = UUID()
                if idx == 9 { starvedChunkId = reqId }
                queue.enqueue([
                    WhisperBatchInput(
                        requestId: reqId,
                        windowIndex: 0,
                        windowCount: 1,
                        samples: [0.0],
                        windowStartSeconds: 0.0,
                        windowSeconds: 28.0,
                        isShortRequest: false,
                        options: .init(),
                        withTimestamps: true,
                        initialPromptTokens: [],
                        hotwordProcessor: nil,
                        resolvedLanguageId: 34,
                        enqueueSeq: UInt64(idx + 1),
                        enqueuedAt: idx == 9 ? 0.0 : 10.0
                    )
                ])
            }
            let decision = queue.popNextBatchDecision(config: config, now: 10.0)
            #expect(decision.isAntiStarvation)
            #expect(!decision.isLive)
            #expect(decision.items.count == 4)
            #expect(decision.items.contains { $0.requestId == starvedChunkId })

            let firstLiveStarted = PreemptionSignal()
            let firstLiveRelease = DispatchSemaphore(value: 0)
            let state = PreemptionRecorder()
            let antiStarveExecutor = SyntheticBatchExecutor(
                tokenizer: tok,
                onExecute: { items, yieldControl, _ in
                    if items.allSatisfy(\.isShortRequest) {
                        let count = state.incrementLive()
                        if count == 1 {
                            firstLiveStarted.signal()
                            firstLiveRelease.wait()
                        }
                    } else {
                        state.setSawYieldControl(yieldControl != nil)
                    }
                }
            )
            let antiStarveClock = FakeClock(initial: 0.0)
            let antiStarveScheduler = WhisperBatchScheduler(
                executor: antiStarveExecutor,
                config: WhisperBatchConfig(
                    maxBatchSize: 1,
                    coalesceDelaySeconds: 0.0,
                    maxShortBypassRounds: 3,
                    maxWaitSeconds: 60.0
                ),
                clock: { antiStarveClock.now() }
            )
            let l1 = Task {
                try await antiStarveScheduler.transcribe(
                    pcm16kMono: pcm6, options: .init(language: "pl"))
            }
            await firstLiveStarted.wait()
            let bg = Task {
                try await antiStarveScheduler.transcribe(
                    pcm16kMono: pcm28, options: .init(language: "pl"))
            }
            try await Task.sleep(for: .milliseconds(20))
            antiStarveClock.advance(by: 61.0)
            let l2 = Task {
                try await antiStarveScheduler.transcribe(
                    pcm16kMono: pcm6, options: .init(language: "pl"))
            }
            try await Task.sleep(for: .milliseconds(20))
            firstLiveRelease.signal()

            _ = try await l1.value
            _ = try await l2.value
            _ = try await bg.value
            #expect(state.sawYieldControl == false)
        }

        // 3f: Zero yield limits disable yieldControl completely.
        let disabledConfigs = [
            WhisperBatchConfig(coalesceDelaySeconds: 0.0, maxYieldsPerBatch: 0),
            WhisperBatchConfig(coalesceDelaySeconds: 0.0, maxLiveYieldBurst: 0),
            WhisperBatchConfig(coalesceDelaySeconds: 0.0, maxPreemptWaitSeconds: 0.0),
        ]
        for cfg in disabledConfigs {
            let state = PreemptionRecorder()
            let exec = SyntheticBatchExecutor(
                tokenizer: tok,
                onExecute: { _, yieldControl, _ in
                    state.setSawYieldControl(yieldControl != nil)
                }
            )
            let sched = WhisperBatchScheduler(executor: exec, config: cfg)
            _ = try await sched.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
            #expect(state.sawYieldControl == false)
        }
    }

    // MARK: - 4. Deferred Control Ops & Cache Clear

    @Test("Defers unload, releaseMetalCache, and threshold cache clear until yieldDepth == 0")
    func controlOpsAndCacheClearDeferredUntilYieldDepthZero() async throws {
        let tok = try SyntheticWhisperFixture.makeTokenizer()
        let bgStarted = PreemptionSignal()
        let state = PreemptionRecorder()
        let executor = SyntheticBatchExecutor(
            tokenizer: tok,
            cacheMemoryBytes: 500,
            onControl: { op in
                state.record(op)
            },
            onExecute: { items, yieldControl, exec in
                if !items.allSatisfy(\.isShortRequest) {
                    state.record("bg:start")
                    bgStarted.signal()
                    guard let yieldControl else {
                        Issue.record("Expected yieldControl on background batch")
                        return
                    }
                    let deadline = ProcessInfo.processInfo.systemUptime + 2.0
                    while !yieldControl.shouldYield()
                        && ProcessInfo.processInfo.systemUptime < deadline
                    {
                        Thread.sleep(forTimeInterval: 0.002)
                    }
                    // Allow unload/releaseMetalCache tasks to enqueue into controlOps.
                    Thread.sleep(forTimeInterval: 0.030)
                    yieldControl.yieldNow()
                    state.record("bg:end")
                } else {
                    state.record("live:start")
                    state.setUnloadCountDuringLive(exec.unloadCount)
                    state.setCacheClearCountDuringLive(exec.cacheClearCount)
                    state.record("live:end")
                }
            }
        )
        let scheduler = WhisperBatchScheduler(
            executor: executor,
            config: WhisperBatchConfig(
                maxBatchSize: 1,
                coalesceDelaySeconds: 0.0,
                cacheClearThresholdBytes: 100
            )
        )
        let pcm28 = [Float](repeating: 0.05, count: 16_000 * 28)
        let pcm6 = [Float](repeating: 0.05, count: 16_000 * 6)

        let bgTask = Task {
            try await scheduler.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
        }
        await bgStarted.wait()

        let liveTask = Task {
            try await scheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
        }
        let unloadTask = Task { await scheduler.unload() }
        let clearTask = Task { await scheduler.releaseMetalCache() }

        _ = try await liveTask.value
        _ = try await bgTask.value
        await unloadTask.value
        await clearTask.value

        #expect(state.unloadCountDuringLive == 0)
        #expect(state.cacheClearCountDuringLive == 0)
        let events = state.events
        let liveEndIdx = try #require(events.firstIndex(of: "live:end"))
        let bgEndIdx = try #require(events.firstIndex(of: "bg:end"))
        let firstClearIdx = try #require(events.firstIndex(of: "cacheClear"))
        let unloadIdx = try #require(events.firstIndex(of: "unload"))
        #expect(liveEndIdx < bgEndIdx)
        #expect(bgEndIdx < firstClearIdx)
        #expect(bgEndIdx < unloadIdx)
    }

    // MARK: - 5. Live-vs-Live Non-Preemption & yieldDepth <= 1

    @Test("Live batches never yield to other live batches and yieldDepth stays <= 1")
    func liveVsLiveNonPreemptionAndYieldDepthGuard() async throws {
        let tok = try SyntheticWhisperFixture.makeTokenizer()
        let pcm6 = [Float](repeating: 0.05, count: 16_000 * 6)
        let pcm28 = [Float](repeating: 0.05, count: 16_000 * 28)

        // Live vs live.
        let firstStarted = PreemptionSignal()
        let releaseFirst = DispatchSemaphore(value: 0)
        let state = PreemptionRecorder()
        let liveSchedulerBox = SchedulerBox()
        let liveExecutor = SyntheticBatchExecutor(
            tokenizer: tok,
            onExecute: { items, yieldControl, _ in
                if items.allSatisfy(\.isShortRequest) {
                    let count = state.incrementLive()
                    state.setSawYieldControl(yieldControl != nil)
                    if count == 1 {
                        firstStarted.signal()
                        releaseFirst.wait()
                        state.setNestedShouldYield(
                            liveSchedulerBox.scheduler?.shouldYieldForLive() ?? true)
                    }
                }
            }
        )
        let liveScheduler = WhisperBatchScheduler(
            executor: liveExecutor,
            config: WhisperBatchConfig(maxBatchSize: 1, coalesceDelaySeconds: 0.0)
        )
        liveSchedulerBox.scheduler = liveScheduler

        let l1 = Task {
            try await liveScheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
        }
        await firstStarted.wait()
        let l2 = Task {
            try await liveScheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
        }
        try await Task.sleep(for: .milliseconds(25))
        releaseFirst.signal()
        _ = try await l1.value
        _ = try await l2.value

        #expect(state.sawYieldControl == false)
        #expect(state.nestedShouldYield == false)

        // Nested live batch during yieldDepth == 1 cannot re-enter yielding.
        let bgStarted = PreemptionSignal()
        let nestedState = PreemptionRecorder()
        let nestedBox = SchedulerBox()
        let nestedExecutor = SyntheticBatchExecutor(
            tokenizer: tok,
            onExecute: { items, yieldControl, _ in
                if !items.allSatisfy(\.isShortRequest) {
                    bgStarted.signal()
                    guard let yieldControl else {
                        Issue.record("Expected yieldControl on background batch")
                        return
                    }
                    let deadline = ProcessInfo.processInfo.systemUptime + 2.0
                    while !yieldControl.shouldYield()
                        && ProcessInfo.processInfo.systemUptime < deadline
                    {
                        Thread.sleep(forTimeInterval: 0.002)
                    }
                    yieldControl.yieldNow()
                } else {
                    nestedState.setSawYieldControl(yieldControl != nil)
                    nestedState.setNestedShouldYield(
                        nestedBox.scheduler?.shouldYieldForLive() ?? true
                    )
                }
            }
        )
        let nestedScheduler = WhisperBatchScheduler(
            executor: nestedExecutor,
            config: WhisperBatchConfig(
                maxBatchSize: 1,
                coalesceDelaySeconds: 0.0,
                maxLiveYieldBurst: 1
            )
        )
        nestedBox.scheduler = nestedScheduler

        let bg = Task {
            try await nestedScheduler.transcribe(pcm16kMono: pcm28, options: .init(language: "pl"))
        }
        await bgStarted.wait()
        let liveA = Task {
            try await nestedScheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
        }
        let liveB = Task {
            try await nestedScheduler.transcribe(pcm16kMono: pcm6, options: .init(language: "pl"))
        }
        _ = try await liveA.value
        _ = try await liveB.value
        _ = try await bg.value

        #expect(nestedState.sawYieldControl == false)
        #expect(nestedState.nestedShouldYield == false)
    }

    // MARK: - 6. Cancellation While Paused Emits Single .cancelled Per Slot

    @Test("Cancelling one or all slots at encoder and decode yield boundaries emits once")
    func cancellationWhilePausedEmitsSingleCancelledPerSlot() throws {
        let model = try SyntheticWhisperFixture.makeTinyModel()
        let baseOptions = WhisperTranscriptionOptions(
            language: "pl",
            withTimestamps: false,
            temperature: 0.0,
            maxTokensPerWindow: 6,
            noSpeechThreshold: nil,
            logprobThreshold: nil,
            compressionRatioThreshold: nil,
            temperatureSchedule: [0.0]
        )

        // 6a: Cancel slot 0 while paused after encoder micro-batch 0; slot 1 completes normally.
        do {
            let items = [
                SyntheticWhisperFixture.makeBatchInput(
                    requestId: UUID(),
                    samples: SyntheticWhisperFixture.sineSamples(frequency: 330, seconds: 1.0),
                    options: baseOptions
                ),
                SyntheticWhisperFixture.makeBatchInput(
                    requestId: UUID(),
                    samples: SyntheticWhisperFixture.sineSamples(frequency: 550, seconds: 1.0),
                    options: baseOptions
                ),
            ]
            var cancelled: Set<UUID> = []
            var outcomesBySlot: [Int: [WhisperWindowOutcome]] = [:]
            var pauses = 0
            let control = WhisperBatchYieldControl(
                encoderMicroBatchSize: 1,
                yieldStride: 1,
                shouldYield: { pauses == 0 },
                yieldNow: {
                    pauses += 1
                    cancelled.insert(items[0].requestId)
                },
                releaseCrossKVMinLayers: 0
            )
            model.transcribeBatch(
                items,
                isCancelled: { cancelled.contains($0) },
                onLanguageDetected: { _, _ in },
                onWindowComplete: { slot, outcome in
                    outcomesBySlot[slot, default: []].append(outcome)
                },
                yieldControl: control
            )
            #expect(outcomesBySlot[0]?.count == 1)
            #expect(outcomesBySlot[0]?[0].cancelled == true)
            #expect(outcomesBySlot[1]?.count == 1)
            #expect(outcomesBySlot[1]?[0].cancelled == false)
            #expect(outcomesBySlot[1]?[0].retainedTokens.count == 6)
        }

        // 6b: Cancel all slots while paused during decode; each slot emits .cancelled exactly once.
        do {
            let items = [
                SyntheticWhisperFixture.makeBatchInput(
                    requestId: UUID(),
                    samples: SyntheticWhisperFixture.sineSamples(frequency: 440, seconds: 1.0),
                    options: baseOptions
                ),
                SyntheticWhisperFixture.makeBatchInput(
                    requestId: UUID(),
                    samples: SyntheticWhisperFixture.sineSamples(frequency: 660, seconds: 1.0),
                    options: baseOptions
                ),
            ]
            var cancelled: Set<UUID> = []
            var outcomesBySlot: [Int: [WhisperWindowOutcome]] = [:]
            var checks = 0
            let control = WhisperBatchYieldControl(
                encoderMicroBatchSize: 2,
                yieldStride: 1,
                shouldYield: {
                    checks += 1
                    return checks == 2  // Check 1 = after encoder; check 2 = after decode step 0.
                },
                yieldNow: {
                    cancelled.insert(items[0].requestId)
                    cancelled.insert(items[1].requestId)
                },
                releaseCrossKVMinLayers: 0
            )
            model.transcribeBatch(
                items,
                isCancelled: { cancelled.contains($0) },
                onLanguageDetected: { _, _ in },
                onWindowComplete: { slot, outcome in
                    outcomesBySlot[slot, default: []].append(outcome)
                },
                yieldControl: control
            )
            #expect(outcomesBySlot[0]?.count == 1)
            #expect(outcomesBySlot[0]?[0].cancelled == true)
            #expect(outcomesBySlot[1]?.count == 1)
            #expect(outcomesBySlot[1]?[0].cancelled == true)
        }

        // 6c: Pre-cancel slot 0 before encoder micro-batch 1 runs; slot 1 completes normally.
        do {
            let items = [
                SyntheticWhisperFixture.makeBatchInput(
                    requestId: UUID(),
                    samples: SyntheticWhisperFixture.sineSamples(frequency: 300, seconds: 1.0),
                    options: baseOptions
                ),
                SyntheticWhisperFixture.makeBatchInput(
                    requestId: UUID(),
                    samples: SyntheticWhisperFixture.sineSamples(frequency: 500, seconds: 1.0),
                    options: baseOptions
                ),
            ]
            let cancelled: Set<UUID> = [items[0].requestId]
            var outcomesBySlot: [Int: [WhisperWindowOutcome]] = [:]
            let control = WhisperBatchYieldControl(
                encoderMicroBatchSize: 1,
                yieldStride: 1,
                shouldYield: { false },
                yieldNow: {},
                releaseCrossKVMinLayers: 0
            )
            model.transcribeBatch(
                items,
                isCancelled: { cancelled.contains($0) },
                onLanguageDetected: { _, _ in },
                onWindowComplete: { slot, outcome in
                    outcomesBySlot[slot, default: []].append(outcome)
                },
                yieldControl: control
            )
            #expect(outcomesBySlot[0]?.count == 1)
            #expect(outcomesBySlot[0]?[0].cancelled == true)
            #expect(outcomesBySlot[1]?.count == 1)
            #expect(outcomesBySlot[1]?[0].cancelled == false)
            #expect(outcomesBySlot[1]?[0].retainedTokens.count == 6)
        }
    }

    // MARK: - 7. Tiny Synthetic WhisperModel Exact Greedy Parity

    @Test(
        "Tiny synthetic WhisperModel matches baseline exactly under forced yield and cross-KV rebuild"
    )
    func tinySyntheticModelParityWithForcedYield() throws {
        let model = try SyntheticWhisperFixture.makeTinyModel()
        let optsPl = WhisperTranscriptionOptions(
            language: "pl",
            withTimestamps: false,
            temperature: 0.0,
            maxTokensPerWindow: 6,
            noSpeechThreshold: nil,
            logprobThreshold: nil,
            compressionRatioThreshold: nil,
            temperatureSchedule: [0.0]
        )
        let optsEn = WhisperTranscriptionOptions(
            language: "en",
            withTimestamps: false,
            temperature: 0.0,
            maxTokensPerWindow: 6,
            noSpeechThreshold: nil,
            logprobThreshold: nil,
            compressionRatioThreshold: nil,
            temperatureSchedule: [0.0]
        )

        // Heterogeneous prompt lengths exercise left-padded prefill, decodePadMask, and cross-KV rebuild.
        let items = [
            SyntheticWhisperFixture.makeBatchInput(
                requestId: UUID(),
                samples: SyntheticWhisperFixture.sineSamples(frequency: 330, seconds: 1.0),
                options: optsPl,
                initialPromptTokens: [1, 2, 3],
                resolvedLanguageId: 34
            ),
            SyntheticWhisperFixture.makeBatchInput(
                requestId: UUID(),
                samples: SyntheticWhisperFixture.sineSamples(frequency: 440, seconds: 1.5),
                options: optsPl,
                resolvedLanguageId: 34
            ),
            SyntheticWhisperFixture.makeBatchInput(
                requestId: UUID(),
                samples: SyntheticWhisperFixture.sineSamples(frequency: 550, seconds: 2.0),
                options: optsEn,
                resolvedLanguageId: 35
            ),
        ]

        var baseline: [Int: WhisperWindowOutcome] = [:]
        model.transcribeBatch(
            items,
            isCancelled: { _ in false },
            onLanguageDetected: { _, _ in },
            onWindowComplete: { slot, outcome in baseline[slot] = outcome },
            yieldControl: nil
        )

        var yielded: [Int: WhisperWindowOutcome] = [:]
        var shouldYieldCount = 0
        var yieldNowCount = 0
        let control = WhisperBatchYieldControl(
            encoderMicroBatchSize: 1,
            yieldStride: 1,
            shouldYield: {
                shouldYieldCount += 1
                return true
            },
            yieldNow: {
                yieldNowCount += 1
            },
            releaseCrossKVMinLayers: 0
        )
        model.transcribeBatch(
            items,
            isCancelled: { _ in false },
            onLanguageDetected: { _, _ in },
            onWindowComplete: { slot, outcome in yielded[slot] = outcome },
            yieldControl: control
        )

        #expect(baseline.count == 3)
        #expect(yielded.count == 3)
        #expect(shouldYieldCount >= 8)
        #expect(yieldNowCount >= 8)
        for slot in 0 ..< 3 {
            let expected = try #require(baseline[slot])
            let actual = try #require(yielded[slot])
            #expect(!expected.cancelled)
            #expect(!actual.cancelled)
            #expect(expected.retainedTokens.count == 6)
            #expect(actual.retainedTokens == expected.retainedTokens)
            #expect(actual.promptTokens == expected.promptTokens)
            #expect(actual.generationTokens == expected.generationTokens)
        }
    }
}

// MARK: - Synthetic Zero-HF Fixtures & Test Doubles

private enum SyntheticWhisperFixture {
    static func makeConfig() -> WhisperConfig {
        WhisperConfig(
            vocabSize: 64,
            numMelBins: 16,
            dModel: 16,
            encoderLayers: 1,
            encoderAttentionHeads: 2,
            encoderFfnDim: 32,
            maxSourcePositions: 1500,
            decoderLayers: 2,
            decoderAttentionHeads: 2,
            decoderFfnDim: 32,
            maxTargetPositions: 64,
            bosTokenId: 32,
            eosTokenId: 32,
            padTokenId: 32,
            decoderStartTokenId: 33
        )
    }

    static func makeGenerationConfig() throws -> WhisperGenerationConfig {
        let json = """
            {
              "is_multilingual": true,
              "decoder_start_token_id": 33,
              "bos_token_id": 32,
              "eos_token_id": 32,
              "pad_token_id": 32,
              "no_timestamps_token_id": 38,
              "prev_sot_token_id": 31,
              "suppress_tokens": [31, 32, 33, 34, 35, 36, 37, 38],
              "begin_suppress_tokens": [32],
              "lang_to_id": { "<|pl|>": 34, "<|en|>": 35 },
              "task_to_id": { "transcribe": 36 }
            }
            """
        return try JSONDecoder().decode(WhisperGenerationConfig.self, from: Data(json.utf8))
    }

    static func makeTokenizer() throws -> WhisperTokenizer {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlx-whisper-synth-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        var vocab: [String: Int] = [" ": 0]
        for (offset, scalar) in (97 ... 122).enumerated() {
            vocab[String(UnicodeScalar(scalar)!)] = offset + 1
        }
        vocab["0"] = 27
        vocab["1"] = 28
        vocab["2"] = 29
        vocab["3"] = 30

        let specials: [(Int, String)] = [
            (31, "<|startofprev|>"),
            (32, "<|endoftext|>"),
            (33, "<|startoftranscript|>"),
            (34, "<|pl|>"),
            (35, "<|en|>"),
            (36, "<|transcribe|>"),
            (37, "<|nospeech|>"),
            (38, "<|notimestamps|>"),
            (39, "<|0.00|>"),
        ]
        let addedTokens: [[String: Any]] = specials.map { id, content in
            [
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            ]
        }
        let tokenizerJSON: [String: Any] = [
            "model": [
                "type": "BPE",
                "vocab": vocab,
                "merges": [String](),
            ],
            "decoder": ["type": "Fuse"],
            "added_tokens": addedTokens,
        ]
        let bytes = try JSONSerialization.data(withJSONObject: tokenizerJSON)
        try bytes.write(to: dir.appendingPathComponent("tokenizer.json"))

        let cfg = makeConfig()
        let genCfg = try makeGenerationConfig()
        return try WhisperTokenizer(modelDirectory: dir, baseConfig: cfg, generationConfig: genCfg)
    }

    static func makeTinyModel() throws -> WhisperModel {
        MLXRandom.seed(123)
        let cfg = makeConfig()
        let genCfg = try makeGenerationConfig()
        let tok = try makeTokenizer()
        let melFilters = MLXArray(WhisperMelFilters.computeSlaneyFilterbank(nMels: cfg.numMelBins))
            .reshaped([cfg.numMelBins, WhisperAudioConfig.nFft / 2 + 1])
        let model = WhisperModel(
            config: cfg,
            generationConfig: genCfg,
            tokenizer: tok,
            alignmentHeads: [],
            modelMetadata: WhisperModelMetadata(modelId: "tiny-synthetic"),
            melFilters: melFilters
        )
        eval(model.parameters().flattened().map(\.1))
        return model
    }

    static func sineSamples(frequency: Double, seconds: Double) -> [Float] {
        let count = Int(Double(WhisperAudioConfig.sampleRate) * seconds)
        let sr = Double(WhisperAudioConfig.sampleRate)
        return (0 ..< count).map { i in Float(0.25 * sin(2.0 * .pi * frequency * Double(i) / sr)) }
    }

    static func makeBatchInput(
        requestId: UUID,
        samples: [Float],
        options: WhisperTranscriptionOptions,
        initialPromptTokens: [Int] = [],
        resolvedLanguageId: Int? = 34
    ) -> WhisperBatchInput {
        WhisperBatchInput(
            requestId: requestId,
            windowIndex: 0,
            windowCount: 1,
            samples: samples,
            windowStartSeconds: 0.0,
            windowSeconds: Double(samples.count) / Double(WhisperAudioConfig.sampleRate),
            isShortRequest: false,
            options: options,
            withTimestamps: options.withTimestamps,
            initialPromptTokens: initialPromptTokens,
            hotwordProcessor: nil,
            resolvedLanguageId: resolvedLanguageId,
            enqueueSeq: 1,
            enqueuedAt: 0.0
        )
    }
}

private final class SchedulerBox: @unchecked Sendable {
    var scheduler: WhisperBatchScheduler?
}

private final class FakeClock: @unchecked Sendable {
    private let lock = NSLock()
    private var current: Double

    init(initial: Double) {
        self.current = initial
    }

    func now() -> Double {
        lock.lock()
        defer { lock.unlock() }
        return current
    }

    func advance(by delta: Double) {
        lock.lock()
        current += delta
        lock.unlock()
    }
}

private final class PreemptionSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var signaled = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func signal() {
        lock.lock()
        signaled = true
        let pending = waiters
        waiters.removeAll()
        lock.unlock()
        for waiter in pending {
            waiter.resume()
        }
    }

    func wait() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            if signaled {
                lock.unlock()
                continuation.resume()
                return
            }
            waiters.append(continuation)
            lock.unlock()
        }
    }
}

private final class PreemptionRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var _events: [String] = []
    private var _sawYieldControl = false
    private var _sawShouldYield = false
    private var _sawSecondLiveReady = false
    private var _afterFirstYield = true
    private var _nestedShouldYield = false
    private var _unloadCountDuringLive = -1
    private var _cacheClearCountDuringLive = -1
    private var liveCount = 0

    var events: [String] {
        lock.lock()
        defer { lock.unlock() }
        return _events
    }

    var sawYieldControl: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _sawYieldControl
    }

    var sawShouldYield: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _sawShouldYield
    }

    var sawSecondLiveReady: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _sawSecondLiveReady
    }

    var afterFirstYield: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _afterFirstYield
    }

    var nestedShouldYield: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _nestedShouldYield
    }

    var unloadCountDuringLive: Int {
        lock.lock()
        defer { lock.unlock() }
        return _unloadCountDuringLive
    }

    var cacheClearCountDuringLive: Int {
        lock.lock()
        defer { lock.unlock() }
        return _cacheClearCountDuringLive
    }

    func record(_ event: String) {
        lock.lock()
        _events.append(event)
        lock.unlock()
    }

    func setSawYieldControl(_ value: Bool) {
        lock.lock()
        _sawYieldControl = value
        lock.unlock()
    }

    func setSawShouldYield(_ value: Bool) {
        lock.lock()
        _sawShouldYield = value
        lock.unlock()
    }

    func setSawSecondLiveReady(_ value: Bool) {
        lock.lock()
        _sawSecondLiveReady = value
        lock.unlock()
    }

    func setAfterFirstYield(_ value: Bool) {
        lock.lock()
        _afterFirstYield = value
        lock.unlock()
    }

    func setNestedShouldYield(_ value: Bool) {
        lock.lock()
        _nestedShouldYield = value
        lock.unlock()
    }

    func setUnloadCountDuringLive(_ value: Int) {
        lock.lock()
        _unloadCountDuringLive = value
        lock.unlock()
    }

    func setCacheClearCountDuringLive(_ value: Int) {
        lock.lock()
        _cacheClearCountDuringLive = value
        lock.unlock()
    }

    func incrementLive() -> Int {
        lock.lock()
        defer { lock.unlock() }
        liveCount += 1
        return liveCount
    }
}

private final class SyntheticBatchExecutor: WhisperBatchExecuting, @unchecked Sendable {
    let config: WhisperConfig
    let tokenizer: WhisperTokenizer
    let hasAlignmentHeads = false
    private let lock = NSLock()
    private var _cacheMemoryBytes: Int
    private var _cacheClearCount = 0
    private var _unloadCount = 0
    private var _recordedBatchSizes: [Int] = []
    private var _recordedItems: [WhisperBatchInput] = []
    private let onControl: ((String) -> Void)?
    private let onExecute:
        (([WhisperBatchInput], WhisperBatchYieldControl?, SyntheticBatchExecutor) -> Void)?

    var cacheClearCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _cacheClearCount
    }

    var unloadCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _unloadCount
    }

    var recordedBatchSizes: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return _recordedBatchSizes
    }

    var recordedItems: [WhisperBatchInput] {
        lock.lock()
        defer { lock.unlock() }
        return _recordedItems
    }

    func resetRecords() {
        lock.lock()
        _recordedBatchSizes.removeAll()
        _recordedItems.removeAll()
        lock.unlock()
    }

    init(
        tokenizer: WhisperTokenizer,
        cacheMemoryBytes: Int = 0,
        onControl: ((String) -> Void)? = nil,
        onExecute: (
            ([WhisperBatchInput], WhisperBatchYieldControl?, SyntheticBatchExecutor) -> Void
        )? = nil
    ) {
        self.config = SyntheticWhisperFixture.makeConfig()
        self.tokenizer = tokenizer
        self._cacheMemoryBytes = cacheMemoryBytes
        self.onControl = onControl
        self.onExecute = onExecute
    }

    func executeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void
    ) throws {
        try executeBatch(
            items,
            isCancelled: isCancelled,
            onLanguageDetected: onLanguageDetected,
            onWindowComplete: onWindowComplete,
            yieldControl: nil
        )
    }

    func executeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void,
        yieldControl: WhisperBatchYieldControl?
    ) throws {
        lock.lock()
        _recordedBatchSizes.append(items.count)
        _recordedItems.append(contentsOf: items)
        lock.unlock()

        onExecute?(items, yieldControl, self)

        for (idx, item) in items.enumerated() {
            if isCancelled(item.requestId) {
                onWindowComplete(
                    idx,
                    .cancelled(
                        index: item.windowIndex,
                        startSeconds: item.windowStartSeconds,
                        durationSeconds: item.windowSeconds
                    )
                )
                continue
            }
            let resolved = item.resolvedLanguageId ?? 34
            if item.resolvedLanguageId == nil {
                onLanguageDetected(item.requestId, resolved)
            }
            onWindowComplete(
                idx,
                WhisperWindowOutcome(
                    windowIndex: item.windowIndex,
                    windowStartSeconds: item.windowStartSeconds,
                    windowSeconds: item.windowSeconds,
                    retainedTokens: [1],
                    segments: [
                        WhisperSegment(
                            start: item.windowStartSeconds,
                            end: item.windowStartSeconds + 1.0,
                            text: "w\(item.windowIndex)"
                        )
                    ],
                    promptTokens: 4,
                    generationTokens: 1,
                    detectedLanguage: tokenizer.idToLanguage[resolved],
                    resolvedLanguageId: resolved,
                    alignment: nil,
                    windowMetrics: .init(
                        noSpeechProb: 0.01,
                        avgLogprob: -0.1,
                        compressionRatio: 1.0,
                        tokenCount: 1
                    ),
                    discardedCount: 0,
                    tokenDelta: "ok",
                    cancelled: false
                )
            )
        }
    }

    func detectLanguage(pcm16kMono samples: [Float]) throws -> String { "pl" }

    func assembleTokens(_ tokens: [Int]) -> String { "ok" }

    func currentPeakMemoryBytes() -> Int { 123_456 }

    func currentCacheMemoryBytes() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return _cacheMemoryBytes
    }

    func releaseMetalCache() {
        lock.lock()
        _cacheClearCount += 1
        lock.unlock()
        onControl?("cacheClear")
    }

    func unload() {
        lock.lock()
        _unloadCount += 1
        lock.unlock()
        onControl?("unload")
    }
}
