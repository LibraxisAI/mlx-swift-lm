import Foundation
import MLX
import Testing

@testable import MLXWhisper

@Suite("MLXWhisper batching, windowing, and SJF scheduling")
struct WhisperBatchingTests {
    // MARK: - Window Splitting & Per-Sample Mel Spectrogram

    @Test("splitIntoWindows handles empty, short, uniform 180s, and silence valleys")
    func splitIntoWindowsBehavior() {
        #expect(WhisperAudio.splitIntoWindows(samples: []).isEmpty)

        let short = [Float](repeating: 0.1, count: 16_000 * 15)
        let shortWindows = WhisperAudio.splitIntoWindows(samples: short)
        #expect(shortWindows.count == 1)
        #expect(shortWindows[0].index == 0)
        #expect(shortWindows[0].startSample == 0)
        #expect(shortWindows[0].endSample == short.count)

        // Uniform 180 s signal should split cleanly into 6 exact 30 s windows.
        let uniform = [Float](repeating: 0.2, count: 16_000 * 180)
        let uniformWindows = WhisperAudio.splitIntoWindows(samples: uniform)
        #expect(uniformWindows.count == 6)
        for (idx, w) in uniformWindows.enumerated() {
            #expect(w.index == idx)
            #expect(w.sampleCount == 16_000 * 30)
        }

        // Speech-like 180 s signal with explicit 0.4 s silence valleys inside [25 s, 30 s] of each chunk.
        let sr = WhisperAudioConfig.sampleRate
        var signal = [Float](repeating: 0.4, count: sr * 180)
        let valleyCenters = [26.5, 54.0, 82.0, 110.0, 138.0, 166.0]
        for center in valleyCenters {
            let start = Int((center - 0.2) * Double(sr))
            let end = Int((center + 0.2) * Double(sr))
            for i in start ..< end {
                signal[i] = 0.0
            }
        }
        let valleyWindows = WhisperAudio.splitIntoWindows(samples: signal)
        #expect(valleyWindows.first?.startSample == 0)
        #expect(valleyWindows.last?.endSample == signal.count)
        for i in 0 ..< valleyWindows.count {
            let w = valleyWindows[i]
            #expect(w.sampleCount > 0)
            #expect(w.sampleCount <= WhisperAudioConfig.chunkLengthSamples)
            if i + 1 < valleyWindows.count {
                #expect(w.endSample == valleyWindows[i + 1].startSample)
                // Every interior boundary must land inside the quiet valley (sample amplitude ~0).
                let cutSample = signal[w.endSample]
                #expect(abs(cutSample) < 1e-6, "split \(i) at \(Double(w.endSample)/Double(sr))s missed valley")
            }
        }
    }

    @Test("encoderFeaturesBatch isolates per-sample logSpec.max() dynamic floor")
    func encoderFeaturesBatchIsolatesDynamicRange() {
        let nMels = 80
        let melFilters = MLXArray(WhisperMelFilters.computeSlaneyFilterbank(nMels: nMels))
            .reshaped([nMels, WhisperAudioConfig.nFft / 2 + 1])
        let hann = WhisperAudio.makeHannWindow()

        let sr = Double(WhisperAudioConfig.sampleRate)
        let loud = (0 ..< 16_000 * 3).map { i in Float(1.0 * sin(2.0 * .pi * 440.0 * Double(i) / sr)) }
        let quiet = (0 ..< 16_000 * 5).map { i in Float(0.001 * sin(2.0 * .pi * 880.0 * Double(i) / sr)) }
        let loudArr = MLXArray(loud)
        let quietArr = MLXArray(quiet)

        let batched = WhisperAudio.encoderFeaturesBatch(
            audios: [loudArr, quietArr], melFilters: melFilters, window: hann)
        let solo0 = WhisperAudio.encoderFeatures(audio: loudArr, melFilters: melFilters, window: hann)
        let solo1 = WhisperAudio.encoderFeatures(audio: quietArr, melFilters: melFilters, window: hann)
        eval(batched, solo0, solo1)

        #expect(batched.shape == [2, WhisperAudioConfig.nFrames, nMels])
        let diff0 = MLX.max(MLX.abs(batched[0 ..< 1] - solo0)).item(Float.self)
        let diff1 = MLX.max(MLX.abs(batched[1 ..< 2] - solo1)).item(Float.self)
        #expect(diff0 < 1e-5, "slot 0 mel mismatch: \(diff0)")
        #expect(diff1 < 1e-5, "slot 1 mel mismatch (dynamic floor leaked?): \(diff1)")
    }

    // MARK: - Batched Encoder & Left-Padded Decoder Parity

    @Test("Batched WhisperEncoder and left-padded WhisperDecoder match solo across compaction")
    func batchedEncoderDecoderMatchesSolo() {
        let cfg = WhisperConfig(
            vocabSize: 64,
            numMelBins: 16,
            dModel: 32,
            encoderLayers: 2,
            encoderAttentionHeads: 4,
            encoderFfnDim: 64,
            maxSourcePositions: 120,
            decoderLayers: 2,
            decoderAttentionHeads: 4,
            decoderFfnDim: 64,
            maxTargetPositions: 64
        )
        let encoder = WhisperEncoder(config: cfg)
        let decoder = WhisperDecoder(config: cfg)

        // Encoder parity: B=4 vs 4x B=1 on Float32.
        MLXRandom.seed(42)
        let features = MLXRandom.normal([4, 240, 16]).asType(.float32)
        let encBatch = encoder(features)
        eval(encBatch)
        for b in 0 ..< 4 {
            let encSolo = encoder(features[b ..< (b + 1)])
            eval(encSolo)
            let diff = MLX.max(MLX.abs(encBatch[b ..< (b + 1)] - encSolo)).item(Float.self)
            #expect(diff < 1e-4, "encoder mismatch on slot \(b): \(diff)")
        }

        // Heterogeneous prompt lengths + left-padding + compaction parity in Float32 & Float16.
        let prompts: [[Int]] = [
            [10, 11],
            [10, 12, 13, 14, 15],
            [10],
            [10, 16, 17, 18, 19, 20, 21],
        ]
        let nextTokenMatrix: [[Int]] = [
            [30, 31, 32, 33],
            [40, 41, 42, 43],
            [50, 51, 52, 53],
            [60, 61, 62, 63],
        ]

        for dtype: DType in [.float32, .float16] {
            let encCast = encBatch.asType(dtype)
            let tol: Float = dtype == .float16 ? 5e-2 : 1e-4

            // Compute solo reference logits for all 4 slots over prefill + 4 decode steps.
            var soloPrefill: [MLXArray] = []
            var soloSteps: [[MLXArray]] = []
            for b in 0 ..< 4 {
                var caches = (0 ..< cfg.decoderLayers).map { _ in WhisperLayerCache() }
                let promptArr = MLXArray(prompts[b].map(Int32.init)).expandedDimensions(axis: 0)
                var h = decoder(
                    tokens: promptArr,
                    startPosition: 0,
                    encoderHidden: encCast[b ..< (b + 1)],
                    caches: &caches
                )
                soloPrefill.append(decoder.projectToVocab(h[0..., -1, 0...]).asType(.float32))
                var stepLogits: [MLXArray] = []
                for step in 0 ..< 4 {
                    let tok = MLXArray([Int32(nextTokenMatrix[b][step])]).reshaped([1, 1])
                    h = decoder(
                        tokens: tok,
                        startPosition: prompts[b].count + step,
                        encoderHidden: encCast[b ..< (b + 1)],
                        caches: &caches
                    )
                    stepLogits.append(decoder.projectToVocab(h[0..., -1, 0...]).asType(.float32))
                }
                soloSteps.append(stepLogits)
            }

            // Batched left-padded prefill + autoregressive decode, compacting slots 1 & 3 after step 1.
            let maxLen = prompts.map(\.count).max()!
            var padLengths = prompts.map { maxLen - $0.count }
            var promptLengths = prompts.map(\.count)
            var activeOrig = [0, 1, 2, 3]
            var flatPrompt = [Int32](repeating: 0, count: 4 * maxLen)
            var flatPos = [Int32](repeating: 0, count: 4 * maxLen)
            for b in 0 ..< 4 {
                let pad = padLengths[b]
                for j in 0 ..< prompts[b].count {
                    flatPrompt[b * maxLen + pad + j] = Int32(prompts[b][j])
                    flatPos[b * maxLen + pad + j] = Int32(j)
                }
            }
            var caches = (0 ..< cfg.decoderLayers).map { _ in WhisperLayerCache() }
            var stepEnc = encCast
            let prefillMask = WhisperDecoder.leftPaddedPrefillMask(
                padLengths: padLengths, maxLen: maxLen, dtype: dtype)
            var h = decoder(
                tokens: MLXArray(flatPrompt).reshaped([4, maxLen]),
                positions: MLXArray(flatPos).reshaped([4, maxLen]),
                encoderHidden: stepEnc,
                selfMask: .array(prefillMask),
                maxCacheLength: cfg.maxTargetPositions,
                caches: &caches
            )
            let batchPrefill = decoder.projectToVocab(h[0..., maxLen - 1, 0...]).asType(.float32)
            eval(batchPrefill)
            for b in 0 ..< 4 {
                let diff = MLX.max(MLX.abs(batchPrefill[b ..< (b + 1)] - soloPrefill[b])).item(
                    Float.self)
                #expect(diff < tol, "[\(dtype)] prefill mismatch slot \(b): \(diff)")
            }

            var decodeMask = WhisperDecoder.leftPaddedDecodeMask(
                padLengths: padLengths, maxTotalLen: cfg.maxTargetPositions, dtype: dtype)

            for step in 0 ..< 4 {
                if step == 2 {
                    // Compact out slots 1 and 3, keeping original indices 0 and 2.
                    let keep = MLXArray([Int32(0), Int32(2)])
                    activeOrig = [activeOrig[0], activeOrig[2]]
                    padLengths = [padLengths[0], padLengths[2]]
                    promptLengths = [promptLengths[0], promptLengths[2]]
                    stepEnc = stepEnc[keep]
                    decodeMask = decodeMask[keep]
                    for l in caches.indices {
                        caches[l].selfKeys = caches[l].selfKeys?[keep]
                        caches[l].selfValues = caches[l].selfValues?[keep]
                        caches[l].crossKeys = caches[l].crossKeys?[keep]
                        caches[l].crossValues = caches[l].crossValues?[keep]
                    }
                }
                let count = activeOrig.count
                let toks = MLXArray(activeOrig.map { Int32(nextTokenMatrix[$0][step]) })
                    .reshaped([count, 1])
                let poss = MLXArray((0 ..< count).map { Int32(promptLengths[$0] + step) })
                    .reshaped([count, 1])
                let totalLen = maxLen + step + 1
                h = decoder(
                    tokens: toks,
                    positions: poss,
                    encoderHidden: stepEnc,
                    selfMask: .array(decodeMask[0..., 0..., 0..., 0 ..< totalLen]),
                    maxCacheLength: cfg.maxTargetPositions,
                    caches: &caches
                )
                let batchLogits = decoder.projectToVocab(h[0..., -1, 0...]).asType(.float32)
                eval(batchLogits)
                for local in 0 ..< count {
                    let orig = activeOrig[local]
                    let diff = MLX.max(
                        MLX.abs(batchLogits[local ..< (local + 1)] - soloSteps[orig][step])
                    ).item(Float.self)
                    #expect(
                        diff < tol,
                        "[\(dtype)] step \(step) mismatch orig slot \(orig): \(diff)"
                    )
                }
            }
        }
    }

    // MARK: - SJF Queue Policy

    @Test("WhisperBatchQueue prioritizes short jobs, splits lone long W0, and prevents starvation")
    func sjfQueuePolicy() {
        var queue = WhisperBatchQueue()
        let config = WhisperBatchConfig(
            maxBatchSize: 8,
            maxLongWaveBatchSize: 3,
            coalesceDelaySeconds: 0.0,
            maxShortBypassRounds: 2,
            maxWaitSeconds: 10.0
        )

        let longId = UUID()
        let short1 = UUID()
        let short2 = UUID()
        let short3 = UUID()

        var seq: UInt64 = 0
        func makeItem(
            reqId: UUID, windowIndex: Int, windowCount: Int, enqueuedAt: Double
        ) -> WhisperBatchInput {
            seq += 1
            return WhisperBatchInput(
                requestId: reqId,
                windowIndex: windowIndex,
                windowCount: windowCount,
                samples: [0.0],
                windowStartSeconds: Double(windowIndex) * 30.0,
                windowSeconds: 30.0,
                isShortRequest: windowCount == 1,
                options: .init(),
                withTimestamps: true,
                initialPromptTokens: [],
                hotwordProcessor: nil,
                resolvedLanguageId: nil,
                enqueueSeq: seq,
                enqueuedAt: enqueuedAt
            )
        }

        // Long 6-window request arrives first; only W0 runs initially!
        queue.enqueue((0 ..< 6).map { makeItem(reqId: longId, windowIndex: $0, windowCount: 6, enqueuedAt: 0.0) })
        let wave0 = queue.popNextBatch(config: config, now: 0.0)
        #expect(wave0.count == 1)
        #expect(wave0[0].requestId == longId)
        #expect(wave0[0].windowIndex == 0)

        // Language detected on W0 propagates to queued windows 1..5.
        queue.updateLanguageId(requestId: longId, languageId: 50269)
        #expect(queue.items.allSatisfy { $0.resolvedLanguageId == 50269 })

        // Short request arrives while long W1..W5 are queued -> jumps straight to the front!
        queue.enqueue([makeItem(reqId: short1, windowIndex: 0, windowCount: 1, enqueuedAt: 0.2)])
        let wave1 = queue.popNextBatch(config: config, now: 1.0)
        #expect(wave1.map(\.requestId) == [short1])

        // Another short request arrives (round 2 bypass).
        queue.enqueue([makeItem(reqId: short2, windowIndex: 0, windowCount: 1, enqueuedAt: 1.1)])
        let wave2 = queue.popNextBatch(config: config, now: 1.5)
        #expect(wave2.map(\.requestId) == [short2])

        // Third short request arrives, but long has yielded 2 rounds == maxShortBypassRounds -> anti-starvation triggers!
        queue.enqueue([makeItem(reqId: short3, windowIndex: 0, windowCount: 1, enqueuedAt: 1.6)])
        let wave3 = queue.popNextBatch(config: config, now: 2.0)
        #expect(wave3.count == 3)
        #expect(wave3.allSatisfy { $0.requestId == longId })
        #expect(wave3.map(\.windowIndex) == [1, 2, 3])

        // Short request goes next again after anti-starvation served the long request.
        let wave4 = queue.popNextBatch(config: config, now: 3.0)
        #expect(wave4.map(\.requestId) == [short3])

        // Remaining long windows drain last.
        let wave5 = queue.popNextBatch(config: config, now: 4.0)
        #expect(wave5.map(\.windowIndex) == [4, 5])
        #expect(queue.isEmpty)
    }

    @Test("WhisperBatchQueue cancellation removes only target request")
    func queueCancellationIsIsolated() {
        var queue = WhisperBatchQueue()
        let reqA = UUID()
        let reqB = UUID()
        func item(_ req: UUID, _ idx: Int, _ seq: UInt64) -> WhisperBatchInput {
            WhisperBatchInput(
                requestId: req, windowIndex: idx, windowCount: 2, samples: [0.0],
                windowStartSeconds: Double(idx) * 30.0, windowSeconds: 30.0,
                isShortRequest: false, options: .init(), withTimestamps: true,
                initialPromptTokens: [], hotwordProcessor: nil, resolvedLanguageId: 50269,
                enqueueSeq: seq, enqueuedAt: 0.0
            )
        }
        queue.enqueue([item(reqA, 0, 1), item(reqA, 1, 2), item(reqB, 0, 3), item(reqB, 1, 4)])
        let removed = queue.remove(requestId: reqA)
        #expect(removed.count == 2)
        #expect(queue.count == 2)
        #expect(queue.items.allSatisfy { $0.requestId == reqB })
    }

    // MARK: - Scheduler End-to-End Concurrency & Reassembly

    @Test("WhisperBatchScheduler coalesces concurrent short calls and clears cache only above threshold")
    func schedulerCoalescingAndCacheThreshold() async throws {
        guard let executor = FakeBatchExecutor(
            config: WhisperConfig(vocabSize: 51866),
            cacheMemoryBytes: 100 * 1024 * 1024
        ) else { return }
        let scheduler = WhisperBatchScheduler(
            executor: executor,
            config: WhisperBatchConfig(
                maxBatchSize: 8,
                maxLongWaveBatchSize: 3,
                coalesceDelaySeconds: 0.040,
                cacheClearThresholdBytes: 512 * 1024 * 1024
            )
        )
        let pcm = [Float](repeating: 0.1, count: 16_000 * 2)

        async let r1 = scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "pl"))
        async let r2 = scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "en"))
        async let r3 = scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "pl"))
        async let r4 = scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "de"))
        async let r5 = scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "pl"))
        let results = try await [r1, r2, r3, r4, r5]

        #expect(results.count == 5)
        #expect(results.map(\.detectedLanguage) == ["pl", "en", "pl", "de", "pl"])
        #expect(executor.recordedBatchSizes.contains(5))
        #expect(executor.cacheClearCount == 0)

        // Crossing threshold triggers cache clear after the next batch.
        executor.setCacheMemoryBytes(700 * 1024 * 1024)
        _ = try await scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "pl"))
        #expect(executor.cacheClearCount == 1)
    }

    @Test("WhisperBatchScheduler reassembles multi-window results with propagated language and offsets")
    func schedulerReassemblesLongRequestAndPropagatesLanguage() async throws {
        guard let executor = FakeBatchExecutor(config: WhisperConfig(vocabSize: 51866)) else {
            return
        }
        let scheduler = WhisperBatchScheduler(
            executor: executor,
            config: WhisperBatchConfig(
                maxBatchSize: 8,
                maxLongWaveBatchSize: 3,
                coalesceDelaySeconds: 0.0
            )
        )
        let longPCM = [Float](repeating: 0.1, count: 16_000 * 90)  // 3 windows
        let result = try await scheduler.transcribe(pcm16kMono: longPCM, options: .init(language: nil))

        #expect(result.detectedLanguage == "pl")
        #expect(result.segments.count == 3)
        #expect(abs(result.segments[0].start - 0.0) < 1e-6)
        #expect(abs(result.segments[1].start - 30.0) < 1e-6)
        #expect(abs(result.segments[2].start - 60.0) < 1e-6)
        #expect(result.promptTokens == 12)
        #expect(result.generationTokens == 15)
        // First wave must be W0 alone, second wave [W1, W2] with propagated language 50269.
        #expect(executor.recordedBatchSizes == [1, 2])
        #expect(executor.secondWaveLanguageIds == [50269, 50269])
    }

    @Test("WhisperBatchScheduler isolates cancellation from sibling requests in the same batch")
    func schedulerIsolatesCancellation() async throws {
        let gate = DispatchSemaphore(value: 0)
        let entered = AsyncOnceSignal()
        guard let executor = FakeBatchExecutor(
            config: WhisperConfig(vocabSize: 51866),
            onBatchStart: { items in
                if items.count == 2 {
                    entered.signal()
                    gate.wait()
                }
            }
        ) else { return }
        let scheduler = WhisperBatchScheduler(
            executor: executor,
            config: WhisperBatchConfig(maxBatchSize: 8, coalesceDelaySeconds: 0.050)
        )
        let pcm = [Float](repeating: 0.1, count: 16_000 * 2)

        let cancelledTask = Task {
            try await scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "en"))
        }
        let survivorTask = Task {
            try await scheduler.transcribe(pcm16kMono: pcm, options: .init(language: "pl"))
        }

        await entered.wait()
        cancelledTask.cancel()
        gate.signal()

        do {
            _ = try await cancelledTask.value
            Issue.record("Expected cancelledTask to throw CancellationError")
        } catch is CancellationError {
            // expected
        }

        let survivor = try await survivorTask.value
        #expect(survivor.detectedLanguage == "pl")
        #expect(survivor.text == "ok")
    }

    @Test("WhisperBatchScheduler emits stream events in strict windowIndex order")
    func schedulerStreamsInWindowOrder() async throws {
        guard let executor = FakeBatchExecutor(
            config: WhisperConfig(vocabSize: 51866),
            reverseBatchDelivery: true
        ) else { return }
        let scheduler = WhisperBatchScheduler(
            executor: executor,
            config: WhisperBatchConfig(
                maxBatchSize: 8,
                maxLongWaveBatchSize: 3,
                coalesceDelaySeconds: 0.0
            )
        )
        let collector = StreamEventCollector()
        let longPCM = [Float](repeating: 0.1, count: 16_000 * 90)  // 3 windows: W0, then [W2, W1]
        let result = try await scheduler.transcribe(
            pcm16kMono: longPCM,
            options: .init(language: "pl"),
            onEvent: { event in
                collector.append(event)
            }
        )
        #expect(result.segments.map(\.text) == ["w0", "w1", "w2"])
        #expect(collector.segmentTexts == ["w0", "w1", "w2"])
        #expect(collector.completedCount == 1)
    }
}

private final class StreamEventCollector: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var segmentTexts: [String] = []
    private(set) var completedCount = 0

    func append(_ event: WhisperStreamEvent) {
        lock.lock()
        switch event {
        case .segment(let seg):
            segmentTexts.append(seg.text)
        case .completed:
            completedCount += 1
        case .token:
            break
        }
        lock.unlock()
    }
}

private final class AsyncOnceSignal: @unchecked Sendable {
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

// MARK: - Test Double

private final class FakeBatchExecutor: WhisperBatchExecuting, @unchecked Sendable {
    let config: WhisperConfig
    let tokenizer: WhisperTokenizer
    let hasAlignmentHeads = false
    private let lock = NSLock()
    private var _cacheMemoryBytes: Int
    private var _cacheClearCount = 0
    private var _recordedBatchSizes: [Int] = []
    private var _secondWaveLanguageIds: [Int?] = []
    private let onBatchStart: (([WhisperBatchInput]) -> Void)?
    private let reverseBatchDelivery: Bool

    var cacheClearCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _cacheClearCount
    }

    var recordedBatchSizes: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return _recordedBatchSizes
    }

    var secondWaveLanguageIds: [Int?] {
        lock.lock()
        defer { lock.unlock() }
        return _secondWaveLanguageIds
    }

    func setCacheMemoryBytes(_ value: Int) {
        lock.lock()
        _cacheMemoryBytes = value
        lock.unlock()
    }

    init?(
        config: WhisperConfig,
        cacheMemoryBytes: Int = 0,
        reverseBatchDelivery: Bool = false,
        onBatchStart: (([WhisperBatchInput]) -> Void)? = nil
    ) {
        self.config = config
        self._cacheMemoryBytes = cacheMemoryBytes
        self.reverseBatchDelivery = reverseBatchDelivery
        self.onBatchStart = onBatchStart
        let modelDir = URL(
            fileURLWithPath:
                "/Users/polyversai/.cache/huggingface/hub/models--LibraxisAI--whisper-large-v3-turbo-mlx-q8/snapshots/eab9cd60acde7d1d8e295cf78170378ac66eb61a"
        )
        guard
            FileManager.default.fileExists(
                atPath: modelDir.appendingPathComponent("tokenizer.json").path),
            let cfgData = try? Data(contentsOf: modelDir.appendingPathComponent("config.json")),
            let loadedCfg = try? JSONDecoder().decode(WhisperConfig.self, from: cfgData),
            let tok = try? WhisperTokenizer(
                modelDirectory: modelDir, baseConfig: loadedCfg, generationConfig: nil)
        else {
            return nil
        }
        self.tokenizer = tok
    }

    func executeBatch(
        _ items: [WhisperBatchInput],
        isCancelled: (UUID) -> Bool,
        onLanguageDetected: (UUID, Int) -> Void,
        onWindowComplete: (Int, WhisperWindowOutcome) -> Void
    ) throws {
        lock.lock()
        _recordedBatchSizes.append(items.count)
        if _recordedBatchSizes.count == 2 {
            _secondWaveLanguageIds = items.map(\.resolvedLanguageId)
        }
        lock.unlock()

        onBatchStart?(items)

        let order = reverseBatchDelivery ? Array(items.indices.reversed()) : Array(items.indices)
        for idx in order {
            let item = items[idx]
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
            var resolved = item.resolvedLanguageId
            if resolved == nil {
                resolved = 50269  // pl
                onLanguageDetected(item.requestId, 50269)
            }
            let lang = resolved.flatMap { tokenizer.idToLanguage[$0] } ?? item.options.language
            let seg = WhisperSegment(
                start: item.windowStartSeconds,
                end: item.windowStartSeconds + 1.0,
                text: "w\(item.windowIndex)"
            )
            onWindowComplete(
                idx,
                WhisperWindowOutcome(
                    windowIndex: item.windowIndex,
                    windowStartSeconds: item.windowStartSeconds,
                    windowSeconds: item.windowSeconds,
                    retainedTokens: [100],
                    segments: [seg],
                    promptTokens: 4,
                    generationTokens: 5,
                    detectedLanguage: lang,
                    resolvedLanguageId: resolved,
                    alignment: nil,
                    windowMetrics: .init(
                        noSpeechProb: 0.01, avgLogprob: -0.2, compressionRatio: 1.1, tokenCount: 5),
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
    }

    func unload() {}
}
