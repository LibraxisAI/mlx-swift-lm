// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMServer

private let exclusivityVocabSize = 8
private let exclusivityOneByOnePNG =
    "data:image/png;base64,"
    + "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"

private final class ForwardOverlapTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var active = 0
    private var maxActiveCount = 0
    private var cbv2Count = 0
    private var fallbackCount = 0
    private var holdFallbackOnCall: Int?
    private var fallbackHeld = false
    private let fallbackEntered = DispatchSemaphore(value: 0)
    private let fallbackRelease = DispatchSemaphore(value: 0)
    private var holdCBv2OnCall: Int?
    private var cbv2Held = false
    private let cbv2Entered = DispatchSemaphore(value: 0)
    private let cbv2Release = DispatchSemaphore(value: 0)
    private var events: [Bool] = []
    private var fallbackForwardsAtFirstCBv2: Int?
    private var completionOrder: [String] = []
    private var onFallbackCall: (@Sendable () -> Void)?

    func configureFallbackHold(onCall callNumber: Int?) {
        lock.withLock {
            holdFallbackOnCall = callNumber
            fallbackHeld = false
        }
    }

    func waitUntilFallbackHeld(timeoutSeconds: TimeInterval = 5) -> Bool {
        fallbackEntered.wait(timeout: .now() + timeoutSeconds) == .success
    }

    func releaseFallbackHold() {
        fallbackRelease.signal()
    }

    func configureCBv2Hold(onCall callNumber: Int?) {
        lock.withLock {
            holdCBv2OnCall = callNumber
            cbv2Held = false
        }
    }

    func waitUntilCBv2Held(timeoutSeconds: TimeInterval = 5) -> Bool {
        cbv2Entered.wait(timeout: .now() + timeoutSeconds) == .success
    }

    func releaseCBv2Hold() {
        cbv2Release.signal()
    }

    func setOnFallbackCall(_ callback: (@Sendable () -> Void)?) {
        lock.withLock { onFallbackCall = callback }
    }

    func recordCompletion(_ label: String) {
        lock.withLock { completionOrder.append(label) }
    }

    func record(isFallback: Bool, dwellMicroseconds: useconds_t = 3_000, _ body: () -> MLXArray)
        -> MLXArray
    {
        let (shouldHoldFallback, shouldHoldCBv2, fallbackHook): (Bool, Bool, (@Sendable () -> Void)?) =
            lock.withLock {
                active += 1
                if active > maxActiveCount {
                    maxActiveCount = active
                }
                events.append(isFallback)
                if isFallback {
                    fallbackCount += 1
                    let hold =
                        holdFallbackOnCall == fallbackCount && !fallbackHeld
                        ? { fallbackHeld = true; return true }() : false
                    return (hold, false, onFallbackCall)
                } else {
                    cbv2Count += 1
                    if fallbackForwardsAtFirstCBv2 == nil {
                        fallbackForwardsAtFirstCBv2 = fallbackCount
                    }
                    let hold =
                        holdCBv2OnCall == cbv2Count && !cbv2Held
                        ? { cbv2Held = true; return true }() : false
                    return (false, hold, nil)
                }
            }
        fallbackHook?()
        if shouldHoldFallback {
            fallbackEntered.signal()
            fallbackRelease.wait()
        } else if shouldHoldCBv2 {
            cbv2Entered.signal()
            cbv2Release.wait()
        } else if dwellMicroseconds > 0 {
            usleep(dwellMicroseconds)
        }
        defer {
            lock.withLock {
                active -= 1
            }
        }
        return body()
    }

    func snapshot() -> (
        maxActive: Int,
        cbv2Forwards: Int,
        fallbackForwards: Int,
        fallbackForwardsAtFirstCBv2: Int?,
        events: [Bool],
        completionOrder: [String]
    ) {
        lock.withLock {
            (
                maxActiveCount,
                cbv2Count,
                fallbackCount,
                fallbackForwardsAtFirstCBv2,
                events,
                completionOrder
            )
        }
    }
}

private final class InstrumentedDualModel: Module, LanguageModel, CBv2SteppableModel,
    @unchecked Sendable
{
    let tracker: ForwardOverlapTracker
    let layerKinds: [CBv2LayerKind] = [
        CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
    ]

    init(tracker: ForwardOverlapTracker) {
        self.tracker = tracker
        super.init()
    }

    private func constantLogits(batch: Int, length: Int, token: Int = 1) -> MLXArray {
        var row = [Float](repeating: -10, count: exclusivityVocabSize)
        row[token] = 10
        let single = MLXArray(row).reshaped([1, 1, exclusivityVocabSize])
        let logits = MLX.broadcast(single, to: [batch, length, exclusivityVocabSize])
        eval(logits)
        return logits
    }

    // Fallback `ModelContainer` / `TokenIterator` path.
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let logits = tracker.record(isFallback: true) {
            constantLogits(batch: 1, length: 1, token: 2)
        }
        return .logits(LMOutput(logits: logits))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        tracker.record(isFallback: true) {
            constantLogits(batch: inputs.dim(0), length: 1, token: 2)
        }
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }

    // CBv2 `EngineLoopV2` path.
    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        tracker.record(isFallback: false) {
            let batch = tokens.dim(0)
            let length = tokens.dim(1)
            if let layer = caches.first as? CBv2LayerCache {
                let k = MLXArray.zeros([batch, 1, length, 4], dtype: .float32)
                let v = MLXArray.zeros([batch, 1, length, 4], dtype: .float32)
                _ = layer.updateKVAndAdvanceOffsets(keys: k, values: v)
            }
            return constantLogits(batch: batch, length: length, token: 1)
        }
    }
}

private struct DualTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        Array(repeating: 3, count: max(1, text.count))
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { token in
            switch token {
            case 1: "c"
            case 2: "f"
            default: "x"
            }
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? {
        switch id {
        case 1: "c"
        case 2: "f"
        default: "x"
        }
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var eosTokenId: Int? { 0 }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        encode(
            text: messages.compactMap { $0["content"] as? String }.joined(),
            addSpecialTokens: false)
    }
}

private struct MediaPassthroughProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        let messages: [[String: any Sendable]]
        var hasImage = false
        switch input.prompt {
        case .messages(let list):
            messages = list
        case .chat(let chat):
            hasImage = chat.contains { !$0.images.isEmpty }
            messages = DefaultMessageGenerator().generate(from: input)
        default:
            messages = DefaultMessageGenerator().generate(from: input)
        }
        let tokens = try DualTokenizer().applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil)
        let image =
            hasImage
            ? LMInput.ProcessedImage(pixels: MLXArray.zeros([1, 3, 2, 2], dtype: .float32))
            : nil
        return LMInput(
            text: .init(tokens: MLXArray(tokens.map(Int32.init))),
            image: image)
    }
}

private final class DualDetokenizerFactory: CBv2DetokenizerFactory {
    final class Detok: CBv2IncrementalDetokenizer {
        let matchedStopString = false
        let tokenizer = DualTokenizer()
        func push(_ tokens: [Int]) -> String {
            tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
        }
        func flush() -> String { "" }
    }

    func makeDetokenizer(stopStrings: [String]) -> CBv2IncrementalDetokenizer { Detok() }
}

/// Dual-path test model whose fallback tokens depend on unevaluated lazy
/// `KVCacheSimple` state so any lost/corrupted cache sync across yields
/// immediately changes the greedy output sequence.
private final class StatefulDualModel: Module, LanguageModel, CBv2SteppableModel,
    @unchecked Sendable
{
    let tracker: ForwardOverlapTracker
    let layerKinds: [CBv2LayerKind] = [
        CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
    ]

    init(tracker: ForwardOverlapTracker) {
        self.tracker = tracker
        super.init()
    }

    private func lazyLogits(tokenSignal: MLXArray, cache: [KVCache]?) -> MLXArray {
        let offset = cache?.first?.offset ?? 0
        let k = MLX.broadcast(
            (tokenSignal + MLXArray(Float(offset + 1))).reshaped([1, 1, 1, 1]),
            to: [1, 1, 1, 4])
        let v = MLX.broadcast(
            tokenSignal.reshaped([1, 1, 1, 1]),
            to: [1, 1, 1, 4])
        let accumulated: MLXArray
        if let kv = cache?.first {
            let (allK, _) = kv.update(keys: k, values: v)
            accumulated = MLX.sum(allK)
        } else {
            accumulated = MLX.sum(k)
        }
        let target =
            (MLX.abs(accumulated.asType(.int32)) % MLXArray(Int32(exclusivityVocabSize - 1)))
            + MLXArray(Int32(1))
        let indices = MLXArray(Array(Int32(0) ..< Int32(exclusivityVocabSize)))
        return MLX.where(indices .== target, MLXArray(Float(10)), MLXArray(Float(-10)))
            .reshaped([1, 1, exclusivityVocabSize])
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let logits = tracker.record(isFallback: true, dwellMicroseconds: 2_000) {
            let lastToken = input.text.tokens[input.text.tokens.dim(0) - 1].asType(.float32)
            return lazyLogits(tokenSignal: lastToken, cache: cache)
        }
        return .logits(LMOutput(logits: logits))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        tracker.record(isFallback: true, dwellMicroseconds: 2_000) {
            let lastToken = inputs[0, -1].asType(.float32)
            return lazyLogits(tokenSignal: lastToken, cache: cache)
        }
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [KVCacheSimple()]
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        tracker.record(isFallback: false, dwellMicroseconds: 2_000) {
            let batch = tokens.dim(0)
            let length = tokens.dim(1)
            if let layer = caches.first as? CBv2LayerCache {
                let k = MLXArray.zeros([batch, 1, length, 4], dtype: .float32)
                let v = MLXArray.zeros([batch, 1, length, 4], dtype: .float32)
                _ = layer.updateKVAndAdvanceOffsets(keys: k, values: v)
            }
            var row = [Float](repeating: -10, count: exclusivityVocabSize)
            row[1] = 10
            let single = MLXArray(row).reshaped([1, 1, exclusivityVocabSize])
            let logits = MLX.broadcast(single, to: [batch, length, exclusivityVocabSize])
            eval(logits)
            return logits
        }
    }
}

private struct StatefulDualTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        Array(repeating: 3, count: max(1, text.count))
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { token in
            String(UnicodeScalar(97 + max(0, min(token, 25)))!)
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? {
        String(UnicodeScalar(97 + max(0, min(id, 25)))!)
    }

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var eosTokenId: Int? { 0 }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        encode(
            text: messages.compactMap { $0["content"] as? String }.joined(),
            addSpecialTokens: false)
    }
}

private struct DualHarness {
    let tracker: ForwardOverlapTracker
    let engine: EngineV2
    let server: MLXCBv2ServerEngine

    static func make(
        fallbackYieldTokenStride: Int = MLXCBv2ServerEngine.defaultFallbackYieldTokenStride,
        exclusiveYieldBurstSteps: Int = 8,
        stepTimeout: TimeInterval = 10,
        watchdogInterval: TimeInterval = 0.25,
        shutdownTimeout: TimeInterval = 5,
        stateful: Bool = false
    ) -> DualHarness {
        let tracker = ForwardOverlapTracker()
        let config = ModelConfiguration(id: "test/dual-exclusivity")
        let model: any LanguageModel & CBv2SteppableModel
        let tokenizer: any MLXLMCommon.Tokenizer
        let layerKinds: [CBv2LayerKind]
        if stateful {
            let statefulModel = StatefulDualModel(tracker: tracker)
            model = statefulModel
            tokenizer = StatefulDualTokenizer()
            layerKinds = statefulModel.layerKinds
        } else {
            let instrumentedModel = InstrumentedDualModel(tracker: tracker)
            model = instrumentedModel
            tokenizer = DualTokenizer()
            layerKinds = instrumentedModel.layerKinds
        }
        let context = ModelContext(
            configuration: config,
            model: model,
            processor: MediaPassthroughProcessor(),
            tokenizer: tokenizer)
        let container = ModelContainer(context: context)
        let fallback = MLXModelContainerEngine(
            modelID: "dual-exclusivity",
            model: container,
            supportsVision: true,
            enablePrefixCache: false)
        let cache = CBv2LayerCache(layerIndex: 0, kind: layerKinds[0])
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20))
        let engine = EngineV2(
            model: model,
            layerKinds: layerKinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: [cache]),
            detokenizerFactory: DualDetokenizerFactory(),
            schedulerConfig: .init(maxConcurrentRequests: 4, enablePrefixCache: false),
            loopConfig: .init(
                stepTimeout: stepTimeout,
                watchdogInterval: watchdogInterval,
                shutdownTimeout: shutdownTimeout,
                exclusiveYieldBurstSteps: exclusiveYieldBurstSteps))
        let server = MLXCBv2ServerEngine(
            fallback: fallback,
            engine: engine,
            supportsCausalVision: false,
            prefixCacheEnabled: false,
            fallbackYieldTokenStride: fallbackYieldTokenStride)
        return DualHarness(tracker: tracker, engine: engine, server: server)
    }
}

private func makeTextRequest(maxTokens: Int = 4) -> OpenAIChatCompletionRequest {
    OpenAIChatCompletionRequest(
        model: "dual-exclusivity",
        messages: [.init(role: .user, content: .text("hi"))],
        temperature: 0,
        maxTokens: maxTokens)
}

private func makeMediaRequest(maxTokens: Int = 4) -> OpenAIChatCompletionRequest {
    OpenAIChatCompletionRequest(
        model: "dual-exclusivity",
        messages: [
            .init(
                role: .user,
                content: .parts([
                    .text("look"),
                    .imageURL(exclusivityOneByOnePNG),
                ]))
        ],
        temperature: 0,
        maxTokens: maxTokens)
}

private func drainText(_ stream: AsyncThrowingStream<MLXServerGenerationEvent, Error>) async throws
    -> String
{
    var collected = ""
    for try await event in stream {
        if case .content(let chunk) = event {
            collected += chunk
        }
    }
    return collected
}

private func waitUntil(
    timeoutSeconds: TimeInterval = 5,
    _ condition: @escaping @Sendable () -> Bool
) async -> Bool {
    let deadline = Date().addingTimeInterval(timeoutSeconds)
    while Date() < deadline {
        if condition() { return true }
        try? await Task.sleep(for: .milliseconds(5))
    }
    return condition()
}

private func longestRun(of target: Bool, in events: [Bool]) -> Int {
    var best = 0
    var current = 0
    for value in events {
        if value == target {
            current += 1
            best = max(best, current)
        } else {
            current = 0
        }
    }
    return best
}

private func withTimeout<T: Sendable>(
    seconds: TimeInterval,
    _ operation: @escaping @Sendable () async throws -> T
) async throws -> T {
    try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            try await Task.sleep(for: .seconds(seconds))
            throw CancellationError()
        }
        let result = try await group.next()!
        group.cancelAll()
        return result
    }
}

private func collectStreamOutcome(
    _ stream: AsyncThrowingStream<MLXServerGenerationEvent, Error>
) async -> (text: String, stopReasons: [String], error: (any Error)?) {
    var text = ""
    var stopReasons: [String] = []
    do {
        for try await event in stream {
            switch event {
            case .content(let chunk):
                text += chunk
            case .info(let info):
                stopReasons.append(info.stopReason)
            default:
                break
            }
        }
        return (text, stopReasons, nil)
    } catch {
        return (text, stopReasons, error)
    }
}

extension KernelTests {
    @Suite("CBv2 fallback model exclusivity", .serialized)
    struct CBv2FallbackExclusivityTests {
        @Test func startupConcurrentCBv2AndFallbackNeverOverlap() async throws {
            let harness = DualHarness.make()
            defer {
                Task { await harness.server.shutdown() }
            }

            let results = try await withThrowingTaskGroup(of: (Bool, String).self) { group in
                for index in 0 ..< 10 {
                    let isMedia = index.isMultiple(of: 2) && index < 8
                    group.addTask {
                        let req =
                            isMedia
                            ? makeMediaRequest(maxTokens: 4)
                            : makeTextRequest(maxTokens: 4)
                        let stream = try await harness.server.streamChatCompletion(request: req)
                        let text = try await drainText(stream)
                        return (isMedia, text)
                    }
                }
                var collected: [(Bool, String)] = []
                for try await item in group {
                    collected.append(item)
                }
                return collected
            }

            #expect(results.count == 10)
            for (isMedia, text) in results {
                #expect(text == String(repeating: isMedia ? "f" : "c", count: 4))
            }
            let stats = harness.tracker.snapshot()
            #expect(stats.cbv2Forwards > 0)
            #expect(stats.fallbackForwards > 0)
            #expect(stats.maxActive == 1)
            await harness.server.shutdown()
        }

        @Test func cancelledFallbackWaiterDoesNotWedgeEngine() async throws {
            let harness = DualHarness.make()
            harness.tracker.configureFallbackHold(onCall: 1)

            let firstTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 3))
                return try await drainText(stream)
            }
            #expect(harness.tracker.waitUntilFallbackHeld())

            let waiterTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 2))
                return try await drainText(stream)
            }
            try await Task.sleep(for: .milliseconds(50))
            waiterTask.cancel()
            await #expect(throws: CancellationError.self) {
                _ = try await waiterTask.value
            }

            harness.tracker.releaseFallbackHold()
            let firstText = try await firstTask.value
            #expect(firstText == "fff")

            let cbv2Stream = try await harness.server.streamChatCompletion(
                request: makeTextRequest(maxTokens: 4))
            #expect(try await drainText(cbv2Stream) == "cccc")
            #expect(harness.tracker.snapshot().maxActive == 1)
            await harness.server.shutdown()
        }

        @Test func cancelledFallbackMidStreamReleasesLeaseAndResumesCBv2() async throws {
            let harness = DualHarness.make()
            // Hold fallback on call 2 (after prefill emits the first token).
            harness.tracker.configureFallbackHold(onCall: 2)

            let fallbackTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 8))
                for try await _ in stream {
                    try Task.checkCancellation()
                }
            }
            #expect(harness.tracker.waitUntilFallbackHeld())
            fallbackTask.cancel()

            // Launch CBv2 while fallback is still unwinding its held call;
            // CBv2 must wait until fallback exits cleanly and never overlap.
            let cbv2Task = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 4))
                return try await drainText(stream)
            }
            try await Task.sleep(for: .milliseconds(40))
            #expect(harness.tracker.snapshot().cbv2Forwards == 0)

            harness.tracker.releaseFallbackHold()
            _ = await fallbackTask.result
            #expect(try await cbv2Task.value == "cccc")
            #expect(harness.tracker.snapshot().maxActive == 1)
            await harness.server.shutdown()
        }

        @Test func shutdownWhileExclusiveLeaseHeldAndWaitingCompletesCleanly() async throws {
            let harness = DualHarness.make()
            let lease = try await harness.engine.acquireExclusiveModelAccess()

            let waiterTask = Task {
                _ = try await harness.engine.acquireExclusiveModelAccess()
            }
            try await Task.sleep(for: .milliseconds(40))

            let shutdownTask = Task {
                await harness.engine.shutdown()
            }
            await #expect(throws: CBv2ExclusiveModelAccessError.engineShuttingDown) {
                try await waiterTask.value
            }

            lease.release()
            await shutdownTask.value

            await #expect(throws: CBv2ExclusiveModelAccessError.engineShuttingDown) {
                _ = try await harness.engine.acquireExclusiveModelAccess()
            }
        }

        @Test func propsReportsInMemoryTranscriptionAudioStorage() throws {
            let props = ServerPropsResponse()
            #expect(props.transcriptionAudioStorage == "memory")
            let data = try JSONEncoder().encode(props)
            let json = try #require(
                JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(json["transcription_audio_storage"] as? String == "memory")
        }

        @Test func cbv2PreemptsYieldingFallbackWithinOneStrideAndFinishesFirst() async throws {
            let stride = 4
            let harness = DualHarness.make(
                fallbackYieldTokenStride: stride, exclusiveYieldBurstSteps: 8)
            harness.tracker.configureFallbackHold(onCall: 3)

            let fallbackTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 24))
                let text = try await drainText(stream)
                harness.tracker.recordCompletion("fallback")
                return text
            }
            #expect(harness.tracker.waitUntilFallbackHeld())

            let cbv2Task = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 4))
                let text = try await drainText(stream)
                harness.tracker.recordCompletion("cbv2")
                return text
            }
            #expect(await waitUntil { harness.engine.hasPendingCBv2Work })
            harness.tracker.releaseFallbackHold()

            let (fallbackText, cbv2Text) = try await withTimeout(seconds: 15) {
                (try await fallbackTask.value, try await cbv2Task.value)
            }
            #expect(fallbackText == String(repeating: "f", count: 24))
            #expect(cbv2Text == "cccc")

            let stats = harness.tracker.snapshot()
            #expect(stats.maxActive == 1)
            #expect(harness.engine.exclusiveYieldCountForTesting >= 1)
            let firstCBv2At = try #require(stats.fallbackForwardsAtFirstCBv2)
            #expect(firstCBv2At <= 3 + stride)
            #expect(stats.completionOrder.first == "cbv2")
            await harness.server.shutdown()
        }

        @Test func soloFallbackPerformsZeroYieldsWhenCBv2IsIdle() async throws {
            let harness = DualHarness.make(
                fallbackYieldTokenStride: 4, exclusiveYieldBurstSteps: 8)
            let engine = harness.engine
            harness.tracker.setOnFallbackCall {
                #expect(!engine.hasPendingCBv2Work)
                #expect(!engine.shouldYieldExclusiveModelAccess)
            }

            let stream = try await harness.server.streamChatCompletion(
                request: makeMediaRequest(maxTokens: 24))
            let text = try await drainText(stream)
            #expect(text == String(repeating: "f", count: 24))

            let stats = harness.tracker.snapshot()
            #expect(stats.maxActive == 1)
            #expect(stats.cbv2Forwards == 0)
            #expect(harness.engine.exclusiveYieldCountForTesting == 0)
            await harness.server.shutdown()
        }

        @Test func twoConcurrentFallbacksAndCBv2RequestsDoNotDeadlock() async throws {
            let harness = DualHarness.make(
                fallbackYieldTokenStride: 2, exclusiveYieldBurstSteps: 4)
            let results = try await withTimeout(seconds: 15) {
                try await withThrowingTaskGroup(of: (Bool, String).self) { group in
                    for idx in 0 ..< 4 {
                        let isMedia = idx < 2
                        group.addTask {
                            let req =
                                isMedia
                                ? makeMediaRequest(maxTokens: 20)
                                : makeTextRequest(maxTokens: 12)
                            let stream = try await harness.server.streamChatCompletion(request: req)
                            return (isMedia, try await drainText(stream))
                        }
                    }
                    var collected: [(Bool, String)] = []
                    for try await item in group {
                        collected.append(item)
                    }
                    return collected
                }
            }

            #expect(results.count == 4)
            for (isMedia, text) in results {
                #expect(text == String(repeating: isMedia ? "f" : "c", count: isMedia ? 20 : 12))
            }
            let stats = harness.tracker.snapshot()
            #expect(stats.maxActive == 1)
            #expect(stats.cbv2Forwards > 0)
            #expect(stats.fallbackForwards > 0)
            #expect(harness.engine.exclusiveYieldCountForTesting >= 1)
            await harness.server.shutdown()
        }

        @Test func cbv2RunsBoundedBurstAfterFallbackYield() async throws {
            let burst = 4
            let harness = DualHarness.make(
                fallbackYieldTokenStride: 2, exclusiveYieldBurstSteps: burst)
            harness.tracker.configureFallbackHold(onCall: 2)

            let fallbackTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 24))
                return try await drainText(stream)
            }
            #expect(harness.tracker.waitUntilFallbackHeld())

            let cbv2Task = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 12))
                return try await drainText(stream)
            }
            #expect(await waitUntil { harness.engine.hasPendingCBv2Work })
            harness.tracker.releaseFallbackHold()

            let (fallbackText, cbv2Text) = try await withTimeout(seconds: 15) {
                (try await fallbackTask.value, try await cbv2Task.value)
            }
            #expect(fallbackText == String(repeating: "f", count: 24))
            #expect(cbv2Text == String(repeating: "c", count: 12))

            let stats = harness.tracker.snapshot()
            #expect(stats.maxActive == 1)
            #expect(harness.engine.exclusiveYieldCountForTesting >= 1)
            #expect(longestRun(of: false, in: stats.events) >= burst)
            await harness.server.shutdown()
        }

        @Test func cancelledFallbackWhileYieldedResumesCBv2WithoutLeakingLease() async throws {
            let harness = DualHarness.make(
                fallbackYieldTokenStride: 2, exclusiveYieldBurstSteps: 4)
            harness.tracker.configureFallbackHold(onCall: 2)
            harness.tracker.configureCBv2Hold(onCall: 1)

            let fallbackTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 24))
                return await collectStreamOutcome(stream)
            }
            #expect(harness.tracker.waitUntilFallbackHeld())

            let cbv2Task = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 4))
                return try await drainText(stream)
            }
            #expect(await waitUntil { harness.engine.hasPendingCBv2Work })
            harness.tracker.releaseFallbackHold()
            #expect(harness.tracker.waitUntilCBv2Held())

            fallbackTask.cancel()
            try await Task.sleep(for: .milliseconds(40))
            harness.tracker.releaseCBv2Hold()

            let cbv2Text = try await withTimeout(seconds: 10) { try await cbv2Task.value }
            let outcome = try await withTimeout(seconds: 10) { try await fallbackTask.value }
            #expect(cbv2Text == "cccc")
            #expect(fallbackTask.isCancelled)
            #expect(outcome.text.count < 24)
            #expect(!outcome.stopReasons.contains("stop"))
            #expect(!outcome.stopReasons.contains("length"))

            // Neither `executionGate` nor the exclusive lease may remain leaked.
            let followUpMedia = try await harness.server.streamChatCompletion(
                request: makeMediaRequest(maxTokens: 2))
            #expect(try await drainText(followUpMedia) == "ff")
            let followUpCBv2 = try await harness.server.streamChatCompletion(
                request: makeTextRequest(maxTokens: 2))
            #expect(try await drainText(followUpCBv2) == "cc")
            #expect(harness.tracker.snapshot().maxActive == 1)
            await harness.server.shutdown()
        }

        @Test func shutdownDuringActiveYieldingFallbackUnwindsPromptlyWithError() async throws {
            let harness = DualHarness.make(
                fallbackYieldTokenStride: 2, exclusiveYieldBurstSteps: 4)
            harness.tracker.configureFallbackHold(onCall: 2)

            let fallbackTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 64))
                return await collectStreamOutcome(stream)
            }
            #expect(harness.tracker.waitUntilFallbackHeld())

            let shutdownTask = Task {
                await harness.engine.shutdown()
            }
            try await Task.sleep(for: .milliseconds(40))
            harness.tracker.releaseFallbackHold()

            let outcome = try await withTimeout(seconds: 10) { try await fallbackTask.value }
            try await withTimeout(seconds: 10) { await shutdownTask.value }

            #expect(outcome.error as? CBv2ExclusiveModelAccessError == .engineShuttingDown)
            #expect(!outcome.stopReasons.contains("stop"))
            #expect(!outcome.stopReasons.contains("length"))
            #expect(harness.tracker.snapshot().fallbackForwards <= 4)
        }

        @Test func watchdogWhileYieldedAndPostWatchdogAcquireFailWithoutHanging() async throws {
            let harness = DualHarness.make(
                fallbackYieldTokenStride: 2,
                exclusiveYieldBurstSteps: 4,
                stepTimeout: 0.15,
                watchdogInterval: 0.05,
                shutdownTimeout: 2)
            harness.tracker.configureFallbackHold(onCall: 2)
            harness.tracker.configureCBv2Hold(onCall: 1)

            let fallbackTask = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 32))
                return await collectStreamOutcome(stream)
            }
            #expect(harness.tracker.waitUntilFallbackHeld())

            let cbv2Task = Task {
                let stream = try await harness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 4))
                return await collectStreamOutcome(stream)
            }
            #expect(await waitUntil { harness.engine.hasPendingCBv2Work })
            harness.tracker.releaseFallbackHold()
            #expect(harness.tracker.waitUntilCBv2Held())

            // Watchdog fires while CBv2 is wedged and fallback waits to re-acquire.
            let outcome = try await withTimeout(seconds: 5) { try await fallbackTask.value }
            #expect(outcome.error as? CBv2ExclusiveModelAccessError == .engineUnhealthy)
            #expect(!outcome.stopReasons.contains("stop"))
            #expect(!outcome.stopReasons.contains("length"))

            await #expect(throws: CBv2ExclusiveModelAccessError.engineUnhealthy) {
                _ = try await withTimeout(seconds: 2) {
                    try await harness.engine.acquireExclusiveModelAccess()
                }
            }

            harness.tracker.releaseCBv2Hold()
            _ = try await withTimeout(seconds: 5) { try await cbv2Task.value }
            try await withTimeout(seconds: 5) { await harness.engine.shutdown() }
        }

        @Test func deterministicGreedyParityAcrossConcurrentYields() async throws {
            let soloHarness = DualHarness.make(
                fallbackYieldTokenStride: 3,
                exclusiveYieldBurstSteps: 4,
                stateful: true)
            let soloStream = try await soloHarness.server.streamChatCompletion(
                request: makeMediaRequest(maxTokens: 24))
            let soloText = try await drainText(soloStream)
            #expect(soloText.count == 24)
            #expect(soloHarness.engine.exclusiveYieldCountForTesting == 0)
            await soloHarness.server.shutdown()

            let yieldingHarness = DualHarness.make(
                fallbackYieldTokenStride: 3,
                exclusiveYieldBurstSteps: 4,
                stateful: true)
            yieldingHarness.tracker.configureFallbackHold(onCall: 2)
            let fallbackTask = Task {
                let stream = try await yieldingHarness.server.streamChatCompletion(
                    request: makeMediaRequest(maxTokens: 24))
                return try await drainText(stream)
            }
            #expect(yieldingHarness.tracker.waitUntilFallbackHeld())

            let cbv2Task1 = Task {
                let stream = try await yieldingHarness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 10))
                return try await drainText(stream)
            }
            let cbv2Task2 = Task {
                let stream = try await yieldingHarness.server.streamChatCompletion(
                    request: makeTextRequest(maxTokens: 10))
                return try await drainText(stream)
            }
            #expect(await waitUntil { yieldingHarness.engine.hasPendingCBv2Work })
            yieldingHarness.tracker.releaseFallbackHold()

            let (yieldingText, cbv2Text1, cbv2Text2) = try await withTimeout(seconds: 15) {
                (
                    try await fallbackTask.value,
                    try await cbv2Task1.value,
                    try await cbv2Task2.value
                )
            }
            #expect(cbv2Text1 == String(repeating: "c", count: 10))
            #expect(cbv2Text2 == String(repeating: "c", count: 10))
            #expect(yieldingText == soloText)
            #expect(yieldingHarness.tracker.snapshot().maxActive == 1)
            #expect(yieldingHarness.engine.exclusiveYieldCountForTesting >= 1)
            await yieldingHarness.server.shutdown()
        }
    }
}
