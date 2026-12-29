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

    func record(isFallback: Bool, dwellMicroseconds: useconds_t = 3_000, _ body: () -> MLXArray)
        -> MLXArray
    {
        let shouldHold: Bool = lock.withLock {
            active += 1
            if active > maxActiveCount {
                maxActiveCount = active
            }
            if isFallback {
                fallbackCount += 1
                if let hold = holdFallbackOnCall, fallbackCount == hold, !fallbackHeld {
                    fallbackHeld = true
                    return true
                }
            } else {
                cbv2Count += 1
            }
            return false
        }
        if shouldHold {
            fallbackEntered.signal()
            fallbackRelease.wait()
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

    func snapshot() -> (maxActive: Int, cbv2Forwards: Int, fallbackForwards: Int) {
        lock.withLock {
            (maxActiveCount, cbv2Count, fallbackCount)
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

private struct DualHarness {
    let tracker: ForwardOverlapTracker
    let engine: EngineV2
    let server: MLXCBv2ServerEngine

    static func make() -> DualHarness {
        let tracker = ForwardOverlapTracker()
        let model = InstrumentedDualModel(tracker: tracker)
        let config = ModelConfiguration(id: "test/dual-exclusivity")
        let context = ModelContext(
            configuration: config,
            model: model,
            processor: MediaPassthroughProcessor(),
            tokenizer: DualTokenizer())
        let container = ModelContainer(context: context)
        let fallback = MLXModelContainerEngine(
            modelID: "dual-exclusivity",
            model: container,
            supportsVision: true,
            enablePrefixCache: false)
        let cache = CBv2LayerCache(layerIndex: 0, kind: model.layerKinds[0])
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20))
        let engine = EngineV2(
            model: model,
            layerKinds: model.layerKinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(caches: [cache]),
            detokenizerFactory: DualDetokenizerFactory(),
            schedulerConfig: .init(maxConcurrentRequests: 4, enablePrefixCache: false),
            loopConfig: .init(
                stepTimeout: 10,
                shutdownTimeout: 5))
        let server = MLXCBv2ServerEngine(
            fallback: fallback,
            engine: engine,
            supportsCausalVision: false,
            prefixCacheEnabled: false)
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
    }
}
