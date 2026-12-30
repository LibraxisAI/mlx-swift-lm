// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// Operator RED contract & exact-output equivalence tests for
// CBv2BitmaskTokenConstraint (packed bitmask GPU unpack, .open fast-path,
// maskCacheKey LRU reuse, and allowsChainedDecode parity).

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

private final class BitmaskTestBundleSentinel {}

private func ensureBitmaskTestMetallib() throws {
    let environment = ProcessInfo.processInfo.environment
    guard let source = environment["MLX_METALLIB_SOURCE"], !source.isEmpty,
        FileManager.default.fileExists(atPath: source),
        let executable = Bundle(for: BitmaskTestBundleSentinel.self).executableURL
    else { return }
    let destination = executable.deletingLastPathComponent()
        .appendingPathComponent("mlx.metallib")
    if !FileManager.default.fileExists(atPath: destination.path) {
        try FileManager.default.copyItem(
            at: URL(fileURLWithPath: source), to: destination)
    }
}

private func packAllowedBitmask(allowed: [Int], validBits: Int) -> [Int32] {
    let wordCount = max(0, (validBits + 31) / 32)
    var words = [UInt32](repeating: 0, count: wordCount)
    for token in allowed where token >= 0 && token < validBits {
        words[token / 32] |= UInt32(1) << UInt32(token % 32)
    }
    return words.map(Int32.init(bitPattern:))
}

/// Legacy reference constraint using only `[Int]` `allowedTokenIDs`, no cache keys,
/// and no chained decode.
private final class LegacyPhaseReferenceConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let maxTokens: Int
    let fallbackTokenID: Int
    let vocab: Int
    let masksByState: [[Int]]
    let transitionMod: Int

    init(
        maxTokens: Int,
        vocab: Int,
        masksByState: [[Int]],
        transitionMod: Int = 5,
        fallbackTokenID: Int = 0
    ) {
        self.maxTokens = maxTokens
        self.vocab = vocab
        self.masksByState = masksByState
        self.transitionMod = transitionMod
        self.fallbackTokenID = fallbackTokenID
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0, masksByState.indices.contains(state) else { return [] }
        return masksByState[state]
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard masksByState.indices.contains(state), masksByState[state].contains(tokenID) else {
            return nil
        }
        return tokenID.isMultiple(of: transitionMod) ? (state + 1) % masksByState.count : state
    }
}

/// Fast-path bitmask constraint matching `LegacyPhaseReferenceConstraint` token for token.
private final class FastBitmaskPhaseConstraint: CBv2BitmaskTokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let maxTokens: Int
    let fallbackTokenID: Int
    let allowsChainedDecode: Bool
    let vocab: Int
    let masksByState: [CBv2TokenMask]
    let allowedByState: [[Int]]
    let transitionMod: Int

    init(
        maxTokens: Int,
        vocab: Int,
        masksByState: [CBv2TokenMask],
        allowedByState: [[Int]],
        chained: Bool,
        transitionMod: Int = 5,
        fallbackTokenID: Int = 0
    ) {
        self.maxTokens = maxTokens
        self.vocab = vocab
        self.masksByState = masksByState
        self.allowedByState = allowedByState
        self.allowsChainedDecode = chained
        self.transitionMod = transitionMod
        self.fallbackTokenID = fallbackTokenID
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        guard remainingTokens > 0, allowedByState.indices.contains(state) else { return [] }
        return allowedByState[state]
    }

    func tokenMask(state: Int, remainingTokens: Int) -> CBv2TokenMask {
        guard remainingTokens > 0, masksByState.indices.contains(state) else { return .impossible }
        return masksByState[state]
    }

    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        remainingTokens > 0 ? state : nil
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        guard allowedByState.indices.contains(state), allowedByState[state].contains(tokenID) else {
            return nil
        }
        return tokenID.isMultiple(of: transitionMod) ? (state + 1) % allowedByState.count : state
    }
}

private final class SingleShotBitmaskConstraint: CBv2BitmaskTokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let maxTokens: Int
    let fallbackTokenID: Int
    let maskValue: CBv2TokenMask
    let legacyAllowed: [Int]

    init(
        maskValue: CBv2TokenMask,
        legacyAllowed: [Int],
        maxTokens: Int = 4,
        fallbackTokenID: Int = 0
    ) {
        self.maskValue = maskValue
        self.legacyAllowed = legacyAllowed
        self.maxTokens = maxTokens
        self.fallbackTokenID = fallbackTokenID
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        remainingTokens > 0 ? legacyAllowed : []
    }

    func tokenMask(state: Int, remainingTokens: Int) -> CBv2TokenMask {
        remainingTokens > 0 ? maskValue : .impossible
    }

    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        remainingTokens > 0 ? state : nil
    }

    func nextState(state: Int, tokenID: Int) -> Int? { state }
}

private final class StaticLegacyConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let maxTokens: Int
    let fallbackTokenID: Int
    let allowed: [Int]

    init(allowed: [Int], maxTokens: Int = 4, fallbackTokenID: Int = 0) {
        self.allowed = allowed
        self.maxTokens = maxTokens
        self.fallbackTokenID = fallbackTokenID
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        remainingTokens > 0 ? allowed : []
    }

    func nextState(state: Int, tokenID: Int) -> Int? { state }
}

@Suite("CBv2 packed bitmask token constraints")
struct CBv2BitmaskConstraintTests {
    @Test("packed bitmask matches legacy allowedTokenIDs across edge vocabs including 262144")
    func packedBitmaskMatchesLegacyAcrossEdgeVocabs() throws {
        try ensureBitmaskTestMetallib()
        let cases: [(vocab: Int, validBits: Int, allowed: [Int])] = [
            (77, 77, [0, 1, 31, 32, 63, 64, 76]),
            (128, 128, [0, 15, 31, 32, 95, 127]),
            (130, 128, [0, 31, 64, 127]),  // model logit dim > tokenizer vocab
            (262_144, 262_144, [0, 31, 32, 131_071, 131_072, 262_143]),
        ]

        for testCase in cases {
            let vocab = testCase.vocab
            let words = packAllowedBitmask(allowed: testCase.allowed, validBits: testCase.validBits)
            // Deliberately put highest scores on forbidden positions (including padding >= validBits)
            // and varying scores on allowed positions so any off-by-one bit bug shifts argmax.
            var rawLogits = [Float](repeating: 50.0, count: vocab)
            for (rank, token) in testCase.allowed.enumerated() {
                rawLogits[token] = Float(rank) * 1.5 - 5.0
            }
            if testCase.validBits < vocab {
                for extra in testCase.validBits ..< vocab {
                    rawLogits[extra] = 999.0
                }
            }
            let logits = MLXArray(rawLogits, [1, vocab])
            let params = [CBv2SamplingParams(temperature: 0)]
            let id = CBv2RequestID(9001)

            let legacySampler = CBv2DefaultSampler(fallbackSeed: 1)
            let legacyRow = CBv2SamplerRow(
                id: id, params: params[0], promptTokens: [0],
                tokenConstraint: StaticLegacyConstraint(allowed: testCase.allowed),
                maxTokens: 2)
            let expected = legacySampler.sample(
                logits: logits, params: params, requestIDs: [id],
                stepIndex: 0, pendingSampledTokens: nil, rowContext: { [legacyRow] }
            ).asArray(Int32.self)

            let bitmaskSampler = CBv2DefaultSampler(fallbackSeed: 1)
            let bitmaskRow = CBv2SamplerRow(
                id: id, params: params[0], promptTokens: [0],
                tokenConstraint: SingleShotBitmaskConstraint(
                    maskValue: .packedBitmask(words: words, validBits: testCase.validBits),
                    legacyAllowed: testCase.allowed),
                maxTokens: 2)
            let actual = bitmaskSampler.sample(
                logits: logits, params: params, requestIDs: [id],
                stepIndex: 0, pendingSampledTokens: nil, rowContext: { [bitmaskRow] }
            ).asArray(Int32.self)

            #expect(
                actual == expected, "Mismatch for vocab=\(vocab) validBits=\(testCase.validBits)")
            #expect(actual == [Int32(testCase.allowed.last!)])
        }
    }

    @Test("open mask matches legacy Array(0..<validBits) for exact and padded logit dims")
    func openMaskParityAndPadding() throws {
        try ensureBitmaskTestMetallib()
        let vocab = 130
        let params = [CBv2SamplingParams(temperature: 0)]
        let id = CBv2RequestID(9002)

        // Case 1: validBits == vocab (all logits open)
        var logitsFull = [Float](repeating: 0, count: vocab)
        logitsFull[129] = 42.0
        let samplerFull = CBv2DefaultSampler(fallbackSeed: 1)
        let rowFull = CBv2SamplerRow(
            id: id, params: params[0], promptTokens: [0],
            tokenConstraint: SingleShotBitmaskConstraint(
                maskValue: .open(validBits: vocab),
                legacyAllowed: Array(0 ..< vocab)),
            maxTokens: 2)
        let tokFull = samplerFull.sample(
            logits: MLXArray(logitsFull, [1, vocab]), params: params, requestIDs: [id],
            stepIndex: 0, pendingSampledTokens: nil, rowContext: { [rowFull] }
        ).asArray(Int32.self)
        #expect(tokFull == [129])

        // Case 2: validBits < vocab (padding columns 128..129 must remain masked out)
        var logitsPadded = [Float](repeating: 0, count: vocab)
        logitsPadded[127] = 10.0
        logitsPadded[129] = 999.0
        let samplerPadded = CBv2DefaultSampler(fallbackSeed: 1)
        let rowPadded = CBv2SamplerRow(
            id: id, params: params[0], promptTokens: [0],
            tokenConstraint: SingleShotBitmaskConstraint(
                maskValue: .open(validBits: 128),
                legacyAllowed: Array(0 ..< 128)),
            maxTokens: 2)
        let tokPadded = samplerPadded.sample(
            logits: MLXArray(logitsPadded, [1, vocab]), params: params, requestIDs: [id],
            stepIndex: 0, pendingSampledTokens: nil, rowContext: { [rowPadded] }
        ).asArray(Int32.self)
        #expect(tokPadded == [127])
    }

    @Test("packed bitmask fails closed on all-zero mask or out-of-range set bit")
    func packedBitmaskFailsClosed() throws {
        try ensureBitmaskTestMetallib()
        let vocab = 64
        let params = [CBv2SamplingParams(temperature: 0)]
        let logits = MLXArray((0 ..< vocab).map(Float.init), [1, vocab])

        // All-zero mask -> impossibleState + fallback token
        do {
            let id = CBv2RequestID(9003)
            let sampler = CBv2DefaultSampler(fallbackSeed: 1)
            let row = CBv2SamplerRow(
                id: id, params: params[0], promptTokens: [0],
                tokenConstraint: SingleShotBitmaskConstraint(
                    maskValue: .packedBitmask(words: [0, 0], validBits: vocab),
                    legacyAllowed: [], fallbackTokenID: 7),
                maxTokens: 2)
            let sampled = sampler.sample(
                logits: logits, params: params, requestIDs: [id],
                stepIndex: 0, pendingSampledTokens: nil, rowContext: { [row] }
            ).asArray(Int32.self)
            #expect(sampled == [7])
            #expect(sampler.tokenConstraintFailure(for: id) == "tool_constraint_impossible_state")
        }

        // Bit >= vocab set when validBits > vocab -> exact parity with legacy out-of-range failure
        do {
            let id = CBv2RequestID(9004)
            let words = packAllowedBitmask(allowed: [10, 65], validBits: 70)
            let sampler = CBv2DefaultSampler(fallbackSeed: 1)
            let row = CBv2SamplerRow(
                id: id, params: params[0], promptTokens: [0],
                tokenConstraint: SingleShotBitmaskConstraint(
                    maskValue: .packedBitmask(words: words, validBits: 70),
                    legacyAllowed: [10, 65], fallbackTokenID: 5),
                maxTokens: 2)
            let sampled = sampler.sample(
                logits: logits, params: params, requestIDs: [id],
                stepIndex: 0, pendingSampledTokens: nil, rowContext: { [row] }
            ).asArray(Int32.self)
            #expect(sampled == [5])
            #expect(sampler.tokenConstraintFailure(for: id) == "tool_constraint_impossible_state")
        }
    }

    @Test("chained bitmask constraint matches unchained legacy EngineV2 output bit for bit")
    func chainedBitmaskMatchesUnchainedLegacyEngineOutput() async throws {
        try ensureBitmaskTestMetallib()
        let vocab = 128
        let stateMasksAllowed: [[Int]] = [
            (0 ..< vocab).filter { $0 % 3 != 0 },
            (0 ..< vocab).filter { $0 % 3 != 1 },
            Array(0 ..< vocab),  // open state exercises .open(validBits:) mid-stream
        ]
        let stateMasksPacked: [CBv2TokenMask] = [
            .packedBitmask(
                words: packAllowedBitmask(allowed: stateMasksAllowed[0], validBits: vocab),
                validBits: vocab),
            .packedBitmask(
                words: packAllowedBitmask(allowed: stateMasksAllowed[1], validBits: vocab),
                validBits: vocab),
            .open(validBits: vocab),
        ]

        func runEngine(useBitmaskAndChaining: Bool) async throws -> (
            tokens: [Int],
            finishReason: CBv2FinishReason?,
            chainedSteps: Int,
            redraws: Int,
            maskBuilds: Int,
            maskCacheHits: Int
        ) {
            let model = TinyTestModel.make(seed: 0x5EED, headDim: 64, fullAttentionOnly: true)
            model.update(
                parameters: ModuleParameters.unflattened(
                    model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }))
            eval(model)
            let kinds = model.layerKinds
            let backend = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 1 << 24, dtype: .bfloat16, maxPrefillChunk: 8,
                    segmentSizeBytes: 1 << 18))
            let sampler = CBv2DefaultSampler(fallbackSeed: 0x1234)
            let engine = EngineV2(
                model: model, layerKinds: kinds, backend: backend,
                cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
                sampler: sampler,
                schedulerConfig: .init(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: 64,
                    prefillChunkSize: 8, maxWaiting: 4, enablePrefixCache: false),
                loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: 0.02))

            let constraint: any CBv2TokenConstraint =
                useBitmaskAndChaining
                ? FastBitmaskPhaseConstraint(
                    maxTokens: 40, vocab: vocab,
                    masksByState: stateMasksPacked,
                    allowedByState: stateMasksAllowed,
                    chained: true,
                    transitionMod: 5)
                : LegacyPhaseReferenceConstraint(
                    maxTokens: 40, vocab: vocab,
                    masksByState: stateMasksAllowed,
                    transitionMod: 5)

            let stream = try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(777),
                    promptTokens: makePromptTokens(length: 6, seed: 21),
                    sampling: CBv2SamplingParams(temperature: 0),
                    maxTokens: 40,
                    stopTokens: [],
                    prefixCacheEnabled: false,
                    tokenConstraint: constraint))
            let collected = await cbv2SchedCollect(stream)
            let result = (
                tokens: collected.tokens,
                finishReason: collected.finishReason,
                chainedSteps: engine.chainedStepCount,
                redraws: engine.loopForTesting.constrainedChainRedrawCount,
                maskBuilds: sampler.constraintMaskBuildCount,
                maskCacheHits: sampler.constraintMaskCacheHitCount
            )
            await engine.shutdown()
            return result
        }

        let reference = try await runEngine(useBitmaskAndChaining: false)
        let optimized = try await runEngine(useBitmaskAndChaining: true)

        #expect(reference.tokens.count == 40)
        #expect(optimized.tokens == reference.tokens)
        #expect(optimized.finishReason == reference.finishReason)
        #expect(reference.chainedSteps == 0)
        #expect(optimized.chainedSteps > 0)
        #expect(optimized.redraws > 0)
        #expect(optimized.redraws < optimized.chainedSteps)
        #expect(optimized.maskCacheHits > 0)
        // At most one mask build per distinct state plus one uncached end-of-budget
        // speculative successor (`remainingTokens == 0`), vs ~40 uncached builds in reference.
        #expect(optimized.maskBuilds <= stateMasksPacked.count + 1)
        #expect(optimized.maskBuilds < reference.maskBuilds)
    }
}
