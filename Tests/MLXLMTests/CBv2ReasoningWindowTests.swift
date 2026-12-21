// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Deterministic steppable model that records every token sequence passed into
/// `forward(tokens:caches:)` and switches from emitting `thoughtToken` to
/// `answerToken` ONLY once `closeMarkerToken` has actually been fed into
/// `forward(tokens:)` — proving forced finisher tokens enter the decode / KV
/// pipeline identically to naturally sampled tokens.
private final class KVProbeSteppableModel: CBv2SteppableModel, @unchecked Sendable {
    let vocab: Int
    let thoughtToken: Int
    let answerToken: Int
    let closeMarkerToken: Int
    /// Optional natural close after emitting this many thought steps.
    let naturalCloseAfterSteps: Int?
    let naturalCloseToken: Int?

    private let lock = NSLock()
    private var _observedForwardInputs: [[Int]] = []
    private var _sawCloseMarker = false
    private var _thoughtSteps = 0

    var observedForwardInputs: [[Int]] {
        lock.withLock { _observedForwardInputs }
    }

    init(
        vocab: Int = 128,
        thoughtToken: Int = 20,
        answerToken: Int = 50,
        closeMarkerToken: Int = 99,
        naturalCloseAfterSteps: Int? = nil,
        naturalCloseToken: Int? = nil
    ) {
        self.vocab = vocab
        self.thoughtToken = thoughtToken
        self.answerToken = answerToken
        self.closeMarkerToken = closeMarkerToken
        self.naturalCloseAfterSteps = naturalCloseAfterSteps
        self.naturalCloseToken = naturalCloseToken
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        let flat = tokens.asArray(Int.self)
        let batch = tokens.dim(0)
        let seqLen = tokens.dim(1)
        let target: Int = lock.withLock {
            _observedForwardInputs.append(flat)
            if flat.contains(closeMarkerToken) {
                _sawCloseMarker = true
            }
            if _sawCloseMarker {
                return answerToken
            }
            if let limit = naturalCloseAfterSteps, let closeTok = naturalCloseToken,
                _thoughtSteps >= limit
            {
                _sawCloseMarker = true
                return closeTok
            }
            _thoughtSteps += 1
            return thoughtToken
        }
        var logits = [Float](repeating: -10.0, count: batch * seqLen * vocab)
        for row in 0..<batch {
            for pos in 0..<seqLen {
                let offset = (row * seqLen + pos) * vocab
                logits[offset + target] = 10.0
            }
        }
        return MLXArray(logits, [batch, seqLen, vocab])
    }
}

private struct ReasoningWindowFixtureTokenizer: Tokenizer {
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { "<\($0)>" }.joined()
    }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { throw TokenizerError.missingChatTemplate }
}

private final class DummyConstraint: CBv2TokenConstraint {
    let mode: CBv2TokenConstraintMode = .required
    let initialState: Int = 0
    let maxTokens: Int = 10
    let fallbackTokenID: Int = 1
    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] { [1, 2, 3] }
    func nextState(state: Int, tokenID: Int) -> Int? { state }
}

@Suite("CBv2ReasoningWindow", .serialized)
struct CBv2ReasoningWindowTests {

    // MARK: - Validation Matrix

    @Test func initRejectsInvalidBoundsAndMarkers() {
        let valid: () throws -> CBv2ReasoningWindow = {
            try CBv2ReasoningWindow(
                softWindowTokens: 16,
                graceTokens: 8,
                reopenWindowTokens: 8,
                startsInsideThought: true,
                openSequence: [10],
                closeSequences: [[11]],
                finisherTokens: [90, 11, 91],
                classifyCut: { _ in .safe })
        }
        #expect(throws: Never.self) { _ = try valid() }

        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: -1, graceTokens: 0, reopenWindowTokens: 0,
                startsInsideThought: true, openSequence: [10], closeSequences: [[11]],
                finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: -1, reopenWindowTokens: 0,
                startsInsideThought: true, openSequence: [10], closeSequences: [[11]],
                finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: CBv2ReasoningWindow.maximumGraceTokens + 1,
                reopenWindowTokens: 0, startsInsideThought: true, openSequence: [10],
                closeSequences: [[11]], finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: 0, reopenWindowTokens: -1,
                startsInsideThought: true, openSequence: [10], closeSequences: [[11]],
                finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: 0, reopenWindowTokens: 0,
                startsInsideThought: true, openSequence: [], closeSequences: [[11]],
                finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: 0, reopenWindowTokens: 0,
                startsInsideThought: true, openSequence: [10], closeSequences: [],
                finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: 0, reopenWindowTokens: 0,
                startsInsideThought: true, openSequence: [10], closeSequences: [[11], []],
                finisherTokens: [11], classifyCut: { _ in .safe })
        }
        #expect(throws: CBv2ReasoningWindowError.self) {
            _ = try CBv2ReasoningWindow(
                softWindowTokens: 4, graceTokens: 0, reopenWindowTokens: 0,
                startsInsideThought: true, openSequence: [10], closeSequences: [[11]],
                finisherTokens: [90, 91], classifyCut: { _ in .safe })
        }
    }

    // MARK: - State Machine Transitions

    @Test func naturalCloseDuringGraceCancelsTailWithoutTriggeringFinisher() throws {
        let window = try CBv2ReasoningWindow(
            softWindowTokens: 3,
            graceTokens: 4,
            reopenWindowTokens: 2,
            startsInsideThought: true,
            openSequence: [10],
            closeSequences: [[11], [12]],
            finisherTokens: [90, 11, 91],
            classifyCut: { _ in .safe })
        var state = CBv2ReasoningWindowState(window: window)

        state.advance(20) { [20] }
        state.advance(20) { [20, 20] }
        #expect(!state.tailActive)
        // Token 3 reaches softWindowTokens -> enters grace.
        state.advance(20) { [20, 20, 20] }
        #expect(state.tailActive)
        #expect(state.phase == .grace(used: 0))
        #expect(state.pendingOverride == nil)
        // Token 4 is natural close marker -> cancels tail cleanly!
        state.advance(11) { [20, 20, 20, 11] }
        #expect(!state.tailActive)
        #expect(!state.inside)
        #expect(!state.finisherTriggered)
        #expect(state.pendingOverride == nil)
    }

    @Test func sentenceEndDuringGraceTransitionsImmediatelyToForcing() throws {
        let window = try CBv2ReasoningWindow(
            softWindowTokens: 2,
            graceTokens: 8,
            reopenWindowTokens: 2,
            startsInsideThought: true,
            openSequence: [10],
            closeSequences: [[11]],
            finisherTokens: [90, 11, 91],
            classifyCut: { tail in tail.last == 46 ? .sentenceEnd : .safe })
        var state = CBv2ReasoningWindowState(window: window)

        state.advance(20) { [20] }
        state.advance(20) { [20, 20] }
        #expect(state.phase == .grace(used: 0))
        // Next token is a sentence terminator -> immediately enters .forcing(0).
        state.advance(46) { [20, 20, 46] }
        #expect(state.phase == .forcing(next: 0))
        #expect(state.pendingOverride == 90)
        #expect(!state.finisherTriggered)

        // Commit finisher sequence [90, 11, 91].
        state.advance(90) { [90] }
        #expect(state.finisherTriggered)
        #expect(state.pendingOverride == 11)
        state.advance(11) { [11] }
        #expect(state.pendingOverride == 91)
        state.advance(91) { [91] }
        #expect(!state.tailActive)
        #expect(!state.inside)
        #expect(state.pendingOverride == nil)
        #expect(state.finisherTriggered)
    }

    @Test func unicodeContinuationWaitsUpToCapBeforeForcing() throws {
        let window = try CBv2ReasoningWindow(
            softWindowTokens: 1,
            graceTokens: 0,
            reopenWindowTokens: 1,
            startsInsideThought: true,
            openSequence: [10],
            closeSequences: [[11]],
            finisherTokens: [90, 11],
            classifyCut: { _ in .incomplete })
        var state = CBv2ReasoningWindowState(window: window)

        state.advance(20) { [20] }
        #expect(state.phase == .unicode(used: 0))
        #expect(state.pendingOverride == nil)

        for step in 1..<CBv2ReasoningWindow.unicodeCompletionTokens {
            state.advance(21) { [21] }
            #expect(state.phase == .unicode(used: step))
            #expect(state.pendingOverride == nil)
        }
        // Final continuation token hits unicodeCompletionTokens cap -> forcing(0).
        state.advance(22) { [22] }
        #expect(state.phase == .forcing(next: 0))
        #expect(state.pendingOverride == 90)
    }

    @Test func multiTokenHarmonyOpenAndReopenThoughtReArmWindow() throws {
        let openSeq = [100, 101, 102]
        let closeSeq = [103]
        let finisher = [104, 103, 105, 106]
        let window = try CBv2ReasoningWindow(
            softWindowTokens: 2,
            graceTokens: 0,
            reopenWindowTokens: 2,
            startsInsideThought: false,
            openSequence: openSeq,
            closeSequences: [closeSeq],
            finisherTokens: finisher,
            classifyCut: { _ in .safe })
        var state = CBv2ReasoningWindowState(window: window)

        // Emit Harmony open sequence [100, 101, 102].
        state.advance(100) { [100] }
        state.advance(101) { [100, 101] }
        #expect(!state.inside)
        state.advance(102) { [100, 101, 102] }
        #expect(state.inside)
        #expect(state.consumed == 0)

        // Two thought tokens exhaust softWindowTokens=2 -> forcing.
        state.advance(20) { [20] }
        state.advance(21) { [20, 21] }
        #expect(state.phase == .forcing(next: 0))
        for tok in finisher {
            #expect(state.pendingOverride == tok)
            state.advance(tok) { [tok] }
        }
        #expect(!state.inside)
        #expect(!state.tailActive)
        #expect(state.finisherTriggered)

        // Reopen thought (e.g., Gemma reopened thoughts / multi-turn Harmony analysis).
        state.advance(100) { [100] }
        state.advance(101) { [100, 101] }
        state.advance(102) { [100, 101, 102] }
        #expect(state.inside)
        state.advance(30) { [30] }
        #expect(!state.tailActive)
        state.advance(31) { [30, 31] }
        #expect(state.phase == .forcing(next: 0))
        #expect(state.pendingOverride == finisher[0])
    }

    // MARK: - EngineV2 KV-Injection Proof & Logprobs Drop

    @Test func engineV2InjectsFinisherIntoKVPathDropsLogprobsAndResumesAnswer() async throws {
        let finisher = [90, 91, 99]
        let model = KVProbeSteppableModel(
            vocab: 128, thoughtToken: 20, answerToken: 50, closeMarkerToken: 99)
        let layerKinds = CBv2SchedFixtures.tinyLayerKinds()
        let engine = EngineV2(
            model: model,
            layerKinds: layerKinds,
            backend: CBv2SchedMockBackend(capacity: 1 << 28),
            cacheProvider: CBv2SchedMockCacheProvider(layerKinds: layerKinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 7),
            detokenizerFactory: CBv2TextDetokenizerFactory(
                tokenizer: ReasoningWindowFixtureTokenizer()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                prefillChunkSize: 16, maxWaiting: 8))

        let window = try CBv2ReasoningWindow(
            softWindowTokens: 3,
            graceTokens: 0,
            reopenWindowTokens: 2,
            startsInsideThought: true,
            openSequence: [10],
            closeSequences: [[99]],
            finisherTokens: finisher,
            classifyCut: { _ in .safe })
        var request = CBv2Request(
            id: CBv2RequestID(1),
            promptTokens: [1, 2, 10],
            sampling: CBv2SamplingParams(temperature: 0),
            maxTokens: 9,
            logprobs: true,
            topLogprobs: 2)
        request.reasoningWindow = window

        var emittedTokens: [Int] = []
        var emittedLogprobs: [CBv2TokenLogprob?] = []
        var finishUsage: CBv2Usage?
        var finishReason: CBv2FinishReason?
        let stream = try engine.submit(request)
        for await event in stream {
            switch event {
            case .delta(_, let tokens, let logprobs):
                emittedTokens.append(contentsOf: tokens)
                if let logprobs {
                    for lp in logprobs { emittedLogprobs.append(lp) }
                } else {
                    for _ in tokens { emittedLogprobs.append(nil) }
                }
            case .finished(let reason, let usage):
                finishReason = reason
                finishUsage = usage
            }
        }
        await engine.shutdown()

        // 3 thought tokens (20) + 3 forced finisher tokens (90, 91, 99) + 3 answer tokens (50).
        #expect(emittedTokens == [20, 20, 20, 90, 91, 99, 50, 50, 50])
        #expect(finishReason == .length)
        #expect(finishUsage?.reasoningFinisherTriggered == true)
        #expect(finishUsage?.reasoningWindowTokens == 3)

        // KV-injection proof: forward(tokens:) MUST have received [90], [91], [99]
        // as decode inputs so the model's KV state sees the forced finisher identically
        // to naturally sampled tokens (which is why token 7 flipped from 20 to 50).
        let decodeInputs = Array(model.observedForwardInputs.dropFirst())
        #expect(decodeInputs.contains([90]))
        #expect(decodeInputs.contains([91]))
        #expect(decodeInputs.contains([99]))

        // Forced tokens [90, 91, 99] must drop logprobs; sampled tokens keep logprobs.
        #expect(emittedLogprobs.count == 9)
        #expect(emittedLogprobs[0] != nil)
        #expect(emittedLogprobs[1] != nil)
        #expect(emittedLogprobs[2] != nil)
        #expect(emittedLogprobs[3] == nil)
        #expect(emittedLogprobs[4] == nil)
        #expect(emittedLogprobs[5] == nil)
        #expect(emittedLogprobs[6] != nil)
        #expect(emittedLogprobs[7] != nil)
        #expect(emittedLogprobs[8] != nil)
    }

    @Test func engineV2NaturalCloseBeforeWindowLeavesFinisherFalse() async throws {
        let model = KVProbeSteppableModel(
            vocab: 128, thoughtToken: 20, answerToken: 50, closeMarkerToken: 99,
            naturalCloseAfterSteps: 2, naturalCloseToken: 99)
        let layerKinds = CBv2SchedFixtures.tinyLayerKinds()
        let engine = EngineV2(
            model: model,
            layerKinds: layerKinds,
            backend: CBv2SchedMockBackend(capacity: 1 << 28),
            cacheProvider: CBv2SchedMockCacheProvider(layerKinds: layerKinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 7),
            detokenizerFactory: CBv2TextDetokenizerFactory(
                tokenizer: ReasoningWindowFixtureTokenizer()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                prefillChunkSize: 16, maxWaiting: 8))

        let window = try CBv2ReasoningWindow(
            softWindowTokens: 5,
            graceTokens: 4,
            reopenWindowTokens: 2,
            startsInsideThought: true,
            openSequence: [10],
            closeSequences: [[99]],
            finisherTokens: [90, 91, 99],
            classifyCut: { _ in .safe })
        var request = CBv2Request(
            id: CBv2RequestID(2),
            promptTokens: [1, 2, 10],
            sampling: CBv2SamplingParams(temperature: 0),
            maxTokens: 6)
        request.reasoningWindow = window

        let collected = await cbv2SchedCollect(try engine.submit(request))
        await engine.shutdown()

        #expect(collected.tokens == [20, 20, 99, 50, 50, 50])
        #expect(collected.usage?.reasoningFinisherTriggered == false)
        #expect(collected.usage?.reasoningWindowTokens == 5)
    }

    @Test func engineV2RejectsWindowWithConstraintOrLegacyBudget() async throws {
        let layerKinds = CBv2SchedFixtures.tinyLayerKinds()
        let engine = EngineV2(
            model: KVProbeSteppableModel(),
            layerKinds: layerKinds,
            backend: CBv2SchedMockBackend(capacity: 1 << 28),
            cacheProvider: CBv2SchedMockCacheProvider(layerKinds: layerKinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 7),
            detokenizerFactory: CBv2TextDetokenizerFactory(
                tokenizer: ReasoningWindowFixtureTokenizer()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 128,
                prefillChunkSize: 16, maxWaiting: 8))

        let window = try CBv2ReasoningWindow(
            softWindowTokens: 4, graceTokens: 0, reopenWindowTokens: 2,
            startsInsideThought: true, openSequence: [10], closeSequences: [[11]],
            finisherTokens: [11], classifyCut: { _ in .safe })

        var constrained = CBv2Request(
            id: CBv2RequestID(3), promptTokens: [1, 2],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 10,
            tokenConstraint: DummyConstraint())
        constrained.reasoningWindow = window
        #expect(throws: CBv2ReasoningBudgetError.unsupported) {
            _ = try engine.submit(constrained)
        }

        var both = CBv2Request(
            id: CBv2RequestID(4), promptTokens: [1, 2],
            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 10)
        both.reasoningWindow = window
        both.reasoningBudget = try CBv2ReasoningBudget(
            maximumTokens: 4, openTokenID: 10, closeTokenID: 11, startsInsideThought: true)
        #expect(throws: CBv2ReasoningBudgetError.unsupported) {
            _ = try engine.submit(both)
        }

        await engine.shutdown()
    }

    // MARK: - MTP Verify-Prefix Boundary Rollback Parity

    @Test func mtpVerifyRoundRollsBackSpeculativeSuffixAtFinisherBoundaryAndMatchesMTPoff()
        async throws
    {
        let vocabSize = 256
        let json = """
            {
                "model_type": "gemma4_text",
                "hidden_size": 64,
                "num_hidden_layers": 6,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "head_dim": 32,
                "global_head_dim": 32,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 2,
                "layer_types": ["sliding_attention", "full_attention",
                                "full_attention", "sliding_attention",
                                "sliding_attention", "full_attention"],
                "sliding_window": 16,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": false,
                "vocab_size": \(vocabSize),
                "vocab_size_per_layer_input": \(vocabSize),
                "rms_norm_eps": 1e-6,
                "hidden_size_per_layer_input": 0,
                "use_double_wide_mlp": false
            }
            """
        let config = try JSONDecoder.json5().decode(
            Gemma4TextConfiguration.self, from: Data(json.utf8))
        MLXRandom.seed(0x9021)
        let target = Gemma4TextModel(config)
        stabilizeCBv2MTPGreedyCycleTarget(target)
        eval(target)

        let prompt = [1, 2, 3, 4]
        let finisher = [201, 202, 203]
        let window = try CBv2ReasoningWindow(
            softWindowTokens: 2,
            graceTokens: 0,
            reopenWindowTokens: 4,
            startsInsideThought: true,
            openSequence: [200],
            closeSequences: [[202]],
            finisherTokens: finisher,
            classifyCut: { _ in .safe })

        func makeRequest(id: UInt64) -> CBv2Request {
            var req = CBv2Request(
                id: CBv2RequestID(id),
                promptTokens: prompt,
                sampling: CBv2SamplingParams(temperature: 0),
                maxTokens: 12)
            req.reasoningWindow = window
            return req
        }

        // First: MTP-off baseline with the reasoning window active.
        let kinds = target.cbv2LayerKinds
        let baselineEngine = EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 41),
            detokenizerFactory: CBv2TextDetokenizerFactory(
                tokenizer: ReasoningWindowFixtureTokenizer()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16))
        let baseline = await cbv2SchedCollect(try baselineEngine.submit(makeRequest(id: 10)))
        await baselineEngine.shutdown()

        #expect(baseline.tokens.count == 12)
        #expect(Array(baseline.tokens[2..<5]) == finisher)
        #expect(baseline.usage?.reasoningFinisherTriggered == true)

        // Second: MTP-on with a scripted drafter that matches the baseline tokens
        // across the boundary (drafting past token 2 when the window triggers).
        let drafter = CBv2TypicalScriptedDrafter(
            script: baseline.tokens, promptLength: prompt.count, offset: 0, vocabSize: vocabSize,
            target: target)
        let mtpEngine = EngineV2(
            model: CBv2SteppableLanguageModelAdapter(target),
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 28)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2DefaultSampler(fallbackSeed: 41),
            detokenizerFactory: CBv2TextDetokenizerFactory(
                tokenizer: ReasoningWindowFixtureTokenizer()),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 256,
                prefillChunkSize: 16, maxWaiting: 16),
            mtpDrafter: drafter,
            mtpConfig: CBv2MTPConfig(
                enabled: true, maxDraftTokens: 2, maxSpeculativeBatch: 4,
                fixedDraftTokens: 2, verificationMode: .serialTarget,
                maxAutomaticRectangularTokens: 8, acceptance: .exact))
        let mtpRun = await cbv2SchedCollect(try mtpEngine.submit(makeRequest(id: 11)))
        await mtpEngine.shutdown()

        #expect(mtpRun.tokens == baseline.tokens)
        #expect(mtpRun.usage?.reasoningFinisherTriggered == true)
        #expect(mtpRun.usage?.reasoningWindowTokens == 2)
    }
}
