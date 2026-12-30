// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// Operator RED exact-output equivalence test running real XGrammar
// `MLXServerTokenConstraint` (bitmask + maskCacheKey + allowsChainedDecode)
// head-to-head against an unoptimized legacy `[Int]` unchained oracle inside
// real `EngineV2` + `CBv2DefaultSampler`.

import Foundation
import MLX
import MLXGuidedGeneration
import Testing

@testable import MLXLMCommon
@testable import MLXLMServer

private final class ServerEquivalenceBundleSentinel {}

private func ensureServerEquivalenceMetallib() throws {
    let environment = ProcessInfo.processInfo.environment
    guard let source = environment["MLX_METALLIB_SOURCE"], !source.isEmpty,
        FileManager.default.fileExists(atPath: source),
        let executable = Bundle(for: ServerEquivalenceBundleSentinel.self).executableURL
    else { return }
    let destination = executable.deletingLastPathComponent()
        .appendingPathComponent("mlx.metallib")
    if !FileManager.default.fileExists(atPath: destination.path) {
        try FileManager.default.copyItem(
            at: URL(fileURLWithPath: source), to: destination)
    }
}

/// Byte-fallback tokenizer (256 raw bytes + EOS 256 + BOS 257).
private struct EquivalenceByteTokenizer: MLXLMCommon.Tokenizer {
    static let eosID = 256
    static let bosID = 257
    static let vocabSize = 258

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        (addSpecialTokens ? [Self.bosID] : []) + text.utf8.map(Int.init)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { id -> UInt8? in
            guard id >= 0, id < 256 else { return nil }
            return UInt8(id)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        if token == "</s>" { return Self.eosID }
        if token == "<s>" { return Self.bosID }
        guard token.count == 6, token.hasPrefix("<0x"), token.hasSuffix(">"),
            let byte = UInt8(token.dropFirst(3).dropLast(), radix: 16)
        else { return nil }
        return Int(byte)
    }

    func convertIdToToken(_ id: Int) -> String? {
        if id >= 0 && id < 256 { return String(format: "<0x%02X>", id) }
        if id == Self.eosID { return "</s>" }
        if id == Self.bosID { return "<s>" }
        return nil
    }

    var bosToken: String? { "<s>" }
    var eosToken: String? { "</s>" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        []
    }
}

/// Independent brute-force unchained `[Int]` oracle backed directly by raw
/// XGrammar (`GrammarConstraint.computeMask()` + `commitToken(_:)`).
/// Shares zero masking/unpacking/state-caching code with `MLXServerTokenConstraint`.
private final class UnoptimizedLegacyOracle: CBv2TokenConstraint, @unchecked Sendable {
    private let lock = NSLock()
    private let constraint: GrammarConstraint
    private let vocabSize: Int
    private var currentState: Int = 0
    private var terminated: Bool = false

    let mode: CBv2TokenConstraintMode = .required
    let initialState: Int = 0
    let maxTokens: Int
    let fallbackTokenID: Int
    var allowsChainedDecode: Bool { false }

    init(constraint: GrammarConstraint, vocabSize: Int, maxTokens: Int, fallbackTokenID: Int) {
        self.constraint = constraint
        self.vocabSize = vocabSize
        self.maxTokens = maxTokens
        self.fallbackTokenID = fallbackTokenID
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        lock.withLock {
            guard state == currentState, remainingTokens > 0, !terminated, vocabSize > 0,
                let mask = try? constraint.computeMask()
            else {
                return []
            }
            if !mask.needsApply {
                return Array(0 ..< vocabSize)
            }
            var allowed: [Int] = []
            for tokenID in 0 ..< vocabSize {
                let wordIndex = tokenID >> 5
                guard wordIndex < mask.mask.count else { break }
                let word = UInt32(bitPattern: mask.mask[wordIndex])
                if (word & (UInt32(1) << UInt32(tokenID & 31))) != 0 {
                    allowed.append(tokenID)
                }
            }
            return allowed
        }
    }

    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? { nil }

    func nextState(state: Int, tokenID: Int) -> Int? {
        lock.withLock {
            guard state == currentState, !terminated, let token = Int32(exactly: tokenID),
                let result = try? constraint.commitToken(token), result.tokens.isEmpty
            else {
                return nil
            }
            terminated = result.isTerminated
            currentState += 1
            return currentState
        }
    }
}

/// Minimal mock KV backend + cache provider so `EngineV2` exercises its real
/// chained-decode loop, `CBv2DefaultSampler`, `MaskCache`, and redraw path
/// deterministically without model weights.
private final class EquivalenceSequenceKV: CBv2SequenceKV, @unchecked Sendable {
    private(set) var absoluteOffset: Int = 0
    private(set) var retainedCount: Int = 0
    var byteCount: Int { retainedCount * 2 }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let n = keys.dim(2)
        absoluteOffset += n
        retainedCount += n
        return (keys, values)
    }

    func snapshot() -> (keys: MLXArray, values: MLXArray, offset: Int) {
        (MLXArray(Int32(0)), MLXArray(Int32(0)), absoluteOffset)
    }

    func rollback(_ n: Int) {
        absoluteOffset = max(0, absoluteOffset - n)
        retainedCount = max(0, retainedCount - n)
    }
}

private final class EquivalenceKVBackend: CBv2KVBackend, @unchecked Sendable {
    var prefixReuseBackend: CBv2PrefixReuseBackend { .contiguousUnquantized }

    func makeSequenceState(
        layerKinds: [CBv2LayerKind], promptLength: Int, maxLength: Int
    ) throws -> [CBv2SequenceKV?] {
        layerKinds.map { _ in EquivalenceSequenceKV() }
    }

    func makeSequenceState(
        adopting prefix: [(keys: MLXArray, values: MLXArray, offset: Int)?],
        plan: CBv2PrefixReusePlan,
        layerKinds: [CBv2LayerKind],
        maxLength: Int
    ) throws -> [CBv2SequenceKV?] {
        layerKinds.map { _ in EquivalenceSequenceKV() }
    }

    func release(_ state: [CBv2SequenceKV?]) {}
    var bytesInUse: Int { 0 }
    var bytesCapacity: Int { 1 << 24 }
}

private final class EquivalenceLayerCache: CBv2AttendingLayerCache {
    let layerIndex: Int
    let kind: CBv2LayerKind
    private(set) var rows: [CBv2SequenceKV]
    var positionOffsets: MLXArray { MLXArray(rows.map { Int32($0.absoluteOffset) }) }

    init(layerIndex: Int, kind: CBv2LayerKind, rows: [CBv2SequenceKV]) {
        self.layerIndex = layerIndex
        self.kind = kind
        self.rows = rows
    }

    func setRows(_ rows: [CBv2SequenceKV]) {
        self.rows = rows
    }

    func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, sinks: MLXArray?
    ) -> MLXArray {
        queries
    }

    func attendBorrowing(
        source: CBv2AttendingLayerCache, queries: MLXArray, scale: Float, sinks: MLXArray?
    ) -> MLXArray {
        queries
    }
}

private final class EquivalenceCacheProvider: CBv2LayerCacheProvider, @unchecked Sendable {
    let layerKinds: [CBv2LayerKind]
    init(layerKinds: [CBv2LayerKind]) { self.layerKinds = layerKinds }

    func layerCaches(rowStates: [[CBv2SequenceKV?]]) -> [CBv2AttendingLayerCache] {
        layerKinds.enumerated().map { idx, kind in
            EquivalenceLayerCache(
                layerIndex: idx,
                kind: kind,
                rows: rowStates.compactMap { $0[idx] })
        }
    }
}

/// Deterministic cycle-free logit-table model indexed purely on-device by `tokens`
/// (compatible with lazy chained decode tokens). Drives a multi-field JSON object
/// (`{"a":"bcdefghij","k":"bcdefghij","N":42}`) while deliberately assigning
/// HIGHER scores to illegal bytes (`0x01`, `]`, `}`) so XGrammar masking and
/// chained redraws are actively forced on every step.
private final class AdversarialJSONTransitionModel: CBv2SteppableModel, @unchecked Sendable {
    let table: MLXArray

    init(vocab: Int, eosID: Int) {
        var rows = [Float](repeating: -2.0, count: vocab * vocab)

        // Adversarial defaults: illegal control bytes & premature braces score highest,
        // so any stale mask or missing redraw immediately corrupts the output stream.
        for prev in 0 ..< vocab {
            let base = prev * vocab
            rows[base + 0x01] = 15.0
            rows[base + Int(UInt8(ascii: "]"))] = 12.0
            rows[base + Int(UInt8(ascii: "}"))] = 11.0
            for ch in 32 ..< 127 {
                let mix = ((prev &* 37) ^ (ch &* 17)) & 31
                rows[base + ch] = Float(mix) * 0.05
            }
        }

        // Cycle-free transitions inside strings: " -> b -> c -> ... -> j -> "
        let stringChain = Array("bcdefghij".utf8).map(Int.init)
        rows[Int(UInt8(ascii: "\"")) * vocab + stringChain[0]] = 8.0
        for idx in 0 ..< (stringChain.count - 1) {
            rows[stringChain[idx] * vocab + stringChain[idx + 1]] = 8.0
        }
        rows[stringChain.last! * vocab + Int(UInt8(ascii: "\""))] = 8.0

        // Cycle-free integer field: ": " -> 4 -> 2 -> } -> EOS (`anyWhitespace: false` inserts space after ':')
        rows[Int(UInt8(ascii: " ")) * vocab + Int(UInt8(ascii: "4"))] = 8.0
        rows[Int(UInt8(ascii: "4")) * vocab + Int(UInt8(ascii: "2"))] = 8.0
        rows[Int(UInt8(ascii: "2")) * vocab + Int(UInt8(ascii: "}"))] = 9.0
        rows[Int(UInt8(ascii: "}")) * vocab + eosID] = 16.0

        // Structural preferences (below adversarial 15.0 so masking is always required)
        rows[EquivalenceByteTokenizer.bosID * vocab + Int(UInt8(ascii: "{"))] = 8.0
        rows[Int(UInt8(ascii: "{")) * vocab + Int(UInt8(ascii: "\""))] = 8.0
        rows[Int(UInt8(ascii: ",")) * vocab + Int(UInt8(ascii: "\""))] = 8.0

        self.table = MLXArray(rows, [vocab, vocab])
        eval(self.table)
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        take(table, tokens, axis: 0)
    }
}

@Suite("MLXServerTokenConstraint exact-output EngineV2 equivalence", .tags(.kernel))
struct MLXServerTokenConstraintEquivalenceTests {
    private func soapFormat() -> OpenAIResponseFormat {
        .jsonSchema(
            .init(
                name: "vet_soap_equiv",
                description: nil,
                strict: true,
                schema: .object([
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "properties": .object([
                        "a": .object(["type": .string("string")]),
                        "k": .object(["type": .string("string")]),
                        "z": .object(["type": .string("integer")]),
                    ]),
                    "required": .array([
                        .string("a"), .string("k"), .string("z"),
                    ]),
                ])))
    }

    @Test("optimized bitmask + chained decode produces bit-for-bit identical JSON to legacy oracle")
    func optimizedMatchesLegacyOracleBitForBit() async throws {
        try ensureServerEquivalenceMetallib()
        let tokenizer = EquivalenceByteTokenizer()
        let maxTokens = 128
        let format = soapFormat()

        func run(useOptimized: Bool) async throws -> (
            tokens: [Int],
            text: String,
            finishReason: CBv2FinishReason?,
            chainedSteps: Int,
            redraws: Int,
            maskBuilds: Int,
            maskCacheHits: Int
        ) {
            let guided = MLXServerGuidedGeneration()
            let constraint: any CBv2TokenConstraint
            if useOptimized {
                constraint = try #require(
                    await guided.tokenConstraint(
                        for: format,
                        tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/soap"),
                        maxTokens: maxTokens,
                        fallbackTokenID: EquivalenceByteTokenizer.eosID))
            } else {
                let rawGrammar = try #require(
                    await guided.constraint(
                        for: format,
                        tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/soap")))
                constraint = UnoptimizedLegacyOracle(
                    constraint: rawGrammar.matcher,
                    vocabSize: rawGrammar.vocabSize,
                    maxTokens: maxTokens,
                    fallbackTokenID: EquivalenceByteTokenizer.eosID)
            }

            let layerKinds = [
                CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
            ]
            let sampler = CBv2DefaultSampler(fallbackSeed: 42)
            let engine = EngineV2(
                model: AdversarialJSONTransitionModel(
                    vocab: EquivalenceByteTokenizer.vocabSize,
                    eosID: EquivalenceByteTokenizer.eosID),
                layerKinds: layerKinds,
                backend: EquivalenceKVBackend(),
                cacheProvider: EquivalenceCacheProvider(layerKinds: layerKinds),
                sampler: sampler,
                schedulerConfig: .init(
                    maxConcurrentRequests: 2,
                    maxBatchedTokensPerStep: 32,
                    prefillChunkSize: 16,
                    maxWaiting: 4,
                    enablePrefixCache: false),
                loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: 0.01),
                admissionConfig: .init(watermarkFraction: 0))

            let stream = try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(5001),
                    promptTokens: [EquivalenceByteTokenizer.bosID],
                    sampling: CBv2SamplingParams(temperature: 0),
                    maxTokens: maxTokens,
                    stopTokens: [EquivalenceByteTokenizer.eosID],
                    prefixCacheEnabled: false,
                    tokenConstraint: constraint))

            var tokens: [Int] = []
            var finishReason: CBv2FinishReason?
            for await event in stream {
                switch event {
                case .delta(_, let chunkTokens, _):
                    tokens.append(contentsOf: chunkTokens)
                case .finished(let reason, _):
                    finishReason = reason
                }
            }

            let text = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: true)
            let result = (
                tokens: tokens,
                text: text,
                finishReason: finishReason,
                chainedSteps: engine.chainedStepCount,
                redraws: engine.loopForTesting.constrainedChainRedrawCount,
                maskBuilds: sampler.constraintMaskBuildCount,
                maskCacheHits: sampler.constraintMaskCacheHitCount
            )
            await engine.shutdown()
            return result
        }

        let legacy = try await run(useOptimized: false)
        let optimized = try await run(useOptimized: true)

        #expect(!legacy.tokens.isEmpty)
        #expect(
            optimized.tokens == legacy.tokens, "Optimized token stream diverged from legacy oracle")
        #expect(optimized.text == legacy.text, "Optimized JSON text diverged from legacy oracle")
        #expect(optimized.finishReason == legacy.finishReason)
        #expect(optimized.finishReason == .stop)

        // Output must be valid JSON matching the required schema fields.
        let parsed = try #require(
            try JSONSerialization.jsonObject(with: Data(optimized.text.utf8)) as? [String: Any])
        #expect(parsed["a"] as? String == "bcdefghij")
        #expect(parsed["k"] as? String == "bcdefghij")
        #expect(parsed["z"] as? Int == 42)

        // Optimization invariants: legacy has 0 chaining and 0 cache hits;
        // optimized actively chains, redraws at structural boundaries, and hits GPU MaskCache.
        #expect(legacy.chainedSteps == 0)
        #expect(legacy.maskCacheHits == 0)
        #expect(optimized.chainedSteps > 0)
        #expect(optimized.redraws > 0)
        #expect(optimized.redraws < optimized.chainedSteps)
        #expect(optimized.maskCacheHits > 0)
        #expect(optimized.maskBuilds < legacy.maskBuilds)
    }

    @Test("Karol Trap #1: confirming EOS stop token leaves sampler failure nil")
    func stopTokenConfirmLeavesFailureNil() async throws {
        try ensureServerEquivalenceMetallib()
        let tokenizer = EquivalenceByteTokenizer()
        let guided = MLXServerGuidedGeneration()
        let format: OpenAIResponseFormat = .jsonSchema(
            .init(
                name: "tiny_stop",
                description: nil,
                strict: true,
                schema: .object([
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "properties": .object(["a": .object(["type": .string("string")])]),
                    "required": .array([.string("a")]),
                ])))
        let constraint = try #require(
            await guided.tokenConstraint(
                for: format,
                tokenizer: tokenizer,
                configuration: ModelConfiguration(id: "equiv/stop-nil-failure"),
                maxTokens: 32,
                fallbackTokenID: EquivalenceByteTokenizer.eosID))

        let sampler = CBv2DefaultSampler(fallbackSeed: 1)
        let id = CBv2RequestID(5010)
        let params = [CBv2SamplingParams(temperature: 0)]
        var row = CBv2SamplerRow(
            id: id, params: params[0], promptTokens: [EquivalenceByteTokenizer.bosID],
            tokenConstraint: constraint, maxTokens: 32)
        let sequence =
            tokenizer.encode(text: #"{"a": "b"}"#, addSpecialTokens: false)
            + [EquivalenceByteTokenizer.eosID]

        for (step, token) in sequence.enumerated() {
            var scores = [Float](repeating: -10.0, count: EquivalenceByteTokenizer.vocabSize)
            scores[token] = 20.0
            let sampled = sampler.sample(
                logits: MLXArray(scores, [1, EquivalenceByteTokenizer.vocabSize]),
                params: params, requestIDs: [id], stepIndex: step,
                pendingSampledTokens: nil, rowContext: { [row] }
            ).asArray(Int32.self)
            #expect(sampled == [Int32(token)])
            sampler.confirmSampledTokens([token], requestIDs: [id])
            row.outputTokens.append(token)
        }

        #expect(sampler.tokenConstraintFailure(for: id) == nil)
    }

    @Test("Karol Trap #2: configure replay on shifted matcher fails loudly with impossible_state")
    func configureReplayOnShiftedMatcherFailsLoudly() async throws {
        try ensureServerEquivalenceMetallib()
        let tokenizer = EquivalenceByteTokenizer()
        let guided = MLXServerGuidedGeneration()
        let constraint = try #require(
            await guided.tokenConstraint(
                for: soapFormat(),
                tokenizer: tokenizer,
                configuration: ModelConfiguration(id: "equiv/configure-replay"),
                maxTokens: 64,
                fallbackTokenID: EquivalenceByteTokenizer.eosID))

        let sampler = CBv2DefaultSampler(fallbackSeed: 1)
        let id = CBv2RequestID(5011)
        let params = [CBv2SamplingParams(temperature: 0)]
        let prefix5 = tokenizer.encode(text: #"{"a":"#, addSpecialTokens: false)
        #expect(prefix5.count == 5)
        var row = CBv2SamplerRow(
            id: id, params: params[0], promptTokens: [EquivalenceByteTokenizer.bosID],
            tokenConstraint: constraint, maxTokens: 64)
        for (step, token) in prefix5.enumerated() {
            var scores = [Float](repeating: -10.0, count: EquivalenceByteTokenizer.vocabSize)
            scores[token] = 20.0
            _ = sampler.sample(
                logits: MLXArray(scores, [1, EquivalenceByteTokenizer.vocabSize]),
                params: params, requestIDs: [id], stepIndex: step,
                pendingSampledTokens: nil, rowContext: { [row] }
            ).asArray(Int32.self)
            sampler.confirmSampledTokens([token], requestIDs: [id])
            row.outputTokens.append(token)
        }
        #expect(sampler.tokenConstraintFailure(for: id) == nil)

        // Force CBv2DefaultSampler to reconfigure (batch composition change) so
        // CBv2TokenConstraintSampler.configure replays from initialState 0 on the
        // shifted matcher with mismatched outputTokens.
        let otherID = CBv2RequestID(5099)
        let otherRow = CBv2SamplerRow(
            id: otherID, params: params[0], promptTokens: [EquivalenceByteTokenizer.bosID],
            tokenConstraint: nil, maxTokens: 4)
        var mismatchedRow = row
        mismatchedRow.outputTokens = Array(prefix5.prefix(2))
        let batchLogits = MLXArray(
            [Float](repeating: 1.0, count: EquivalenceByteTokenizer.vocabSize * 2),
            [2, EquivalenceByteTokenizer.vocabSize])
        let sampled = sampler.sample(
            logits: batchLogits,
            params: [params[0], params[0]],
            requestIDs: [id, otherID],
            stepIndex: 5,
            pendingSampledTokens: nil,
            rowContext: { [mismatchedRow, otherRow] }
        ).asArray(Int32.self)
        #expect(sampled[0] == Int32(EquivalenceByteTokenizer.eosID))
        #expect(sampler.tokenConstraintFailure(for: id) == "tool_constraint_impossible_state")
    }

    @Test("Karol Trap #3: real XGrammar constraint masks model padding logits beyond vocabSize")
    func widerModelLogitsMaskPaddingColumnsOut() async throws {
        try ensureServerEquivalenceMetallib()
        let tokenizer = EquivalenceByteTokenizer()
        let guided = MLXServerGuidedGeneration()
        let constraint = try #require(
            await guided.tokenConstraint(
                for: soapFormat(),
                tokenizer: tokenizer,
                configuration: ModelConfiguration(id: "equiv/padding-logits"),
                maxTokens: 32,
                fallbackTokenID: EquivalenceByteTokenizer.eosID))

        let paddedLogitDim = EquivalenceByteTokenizer.vocabSize + 6  // 264 > 258
        var scores = [Float](repeating: 0.0, count: paddedLogitDim)
        scores[Int(UInt8(ascii: "{"))] = 5.0
        for extra in EquivalenceByteTokenizer.vocabSize ..< paddedLogitDim {
            scores[extra] = 999.0  // highest logits live strictly in padding
        }

        let sampler = CBv2DefaultSampler(fallbackSeed: 1)
        let id = CBv2RequestID(5012)
        let params = [CBv2SamplingParams(temperature: 0)]
        let row = CBv2SamplerRow(
            id: id, params: params[0], promptTokens: [EquivalenceByteTokenizer.bosID],
            tokenConstraint: constraint, maxTokens: 32)
        let sampled = sampler.sample(
            logits: MLXArray(scores, [1, paddedLogitDim]),
            params: params, requestIDs: [id], stepIndex: 0,
            pendingSampledTokens: nil, rowContext: { [row] }
        ).asArray(Int32.self)
        #expect(sampled == [Int32(UInt8(ascii: "{"))])
        #expect(sampler.tokenConstraintFailure(for: id) == nil)
    }

    @Test("Karol mixed batch: row 0 finishes on step N while row 1 changes mask on same step N")
    func mixedBatchSimultaneousStopAndMaskTransitionMatchesOracle() async throws {
        try ensureServerEquivalenceMetallib()
        let tokenizer = EquivalenceByteTokenizer()
        // Short row ("{\"a\": \"b\"}" -> 10 tokens + EOS) finishes right while long row
        // transitions across structural quotes/colons/commas in the same batch.
        let shortFormat: OpenAIResponseFormat = .jsonSchema(
            .init(
                name: "short_mixed",
                description: nil,
                strict: true,
                schema: .object([
                    "type": .string("object"),
                    "additionalProperties": .bool(false),
                    "properties": .object([
                        "a": .object([
                            "type": .string("string"),
                            "enum": .array([.string("b")]),
                        ])
                    ]),
                    "required": .array([.string("a")]),
                ])))
        let longFormat = soapFormat()

        func runMixed(useOptimized: Bool) async throws -> (
            shortTokens: [Int],
            shortReason: CBv2FinishReason?,
            longTokens: [Int],
            longReason: CBv2FinishReason?,
            chainedSteps: Int,
            redraws: Int
        ) {
            let guided = MLXServerGuidedGeneration()
            let shortConstraint: any CBv2TokenConstraint
            let longConstraint: any CBv2TokenConstraint
            if useOptimized {
                shortConstraint = try #require(
                    await guided.tokenConstraint(
                        for: shortFormat, tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/mixed-short"),
                        maxTokens: 64, fallbackTokenID: EquivalenceByteTokenizer.eosID))
                longConstraint = try #require(
                    await guided.tokenConstraint(
                        for: longFormat, tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/mixed-long"),
                        maxTokens: 128, fallbackTokenID: EquivalenceByteTokenizer.eosID))
            } else {
                let rawShort = try #require(
                    await guided.constraint(
                        for: shortFormat, tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/mixed-short")))
                let rawLong = try #require(
                    await guided.constraint(
                        for: longFormat, tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/mixed-long")))
                shortConstraint = UnoptimizedLegacyOracle(
                    constraint: rawShort.matcher,
                    vocabSize: rawShort.vocabSize,
                    maxTokens: 64,
                    fallbackTokenID: EquivalenceByteTokenizer.eosID)
                longConstraint = UnoptimizedLegacyOracle(
                    constraint: rawLong.matcher,
                    vocabSize: rawLong.vocabSize,
                    maxTokens: 128,
                    fallbackTokenID: EquivalenceByteTokenizer.eosID)
            }

            let layerKinds = [
                CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
            ]
            let sampler = CBv2DefaultSampler(fallbackSeed: 42)
            let engine = EngineV2(
                model: AdversarialJSONTransitionModel(
                    vocab: EquivalenceByteTokenizer.vocabSize,
                    eosID: EquivalenceByteTokenizer.eosID),
                layerKinds: layerKinds,
                backend: EquivalenceKVBackend(),
                cacheProvider: EquivalenceCacheProvider(layerKinds: layerKinds),
                sampler: sampler,
                schedulerConfig: .init(
                    maxConcurrentRequests: 4,
                    maxBatchedTokensPerStep: 64,
                    prefillChunkSize: 16,
                    maxWaiting: 4,
                    enablePrefixCache: false),
                loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: 0.01),
                admissionConfig: .init(watermarkFraction: 0))

            let (stream0, stream1): (AsyncStream<CBv2Event>, AsyncStream<CBv2Event>) =
                try engine.loopForTesting.onEngineQueueSync {
                    let first = try engine.submit(
                        CBv2Request(
                            id: CBv2RequestID(5020),
                            promptTokens: [EquivalenceByteTokenizer.bosID],
                            sampling: CBv2SamplingParams(temperature: 0),
                            maxTokens: 64,
                            stopTokens: [EquivalenceByteTokenizer.eosID],
                            prefixCacheEnabled: false,
                            tokenConstraint: shortConstraint))
                    let second = try engine.submit(
                        CBv2Request(
                            id: CBv2RequestID(5021),
                            promptTokens: [EquivalenceByteTokenizer.bosID],
                            sampling: CBv2SamplingParams(temperature: 0),
                            maxTokens: 128,
                            stopTokens: [EquivalenceByteTokenizer.eosID],
                            prefixCacheEnabled: false,
                            tokenConstraint: longConstraint))
                    return (first, second)
                }

            async let s0 = collectEvents(stream0)
            async let s1 = collectEvents(stream1)
            let (r0, r1) = await (s0, s1)
            let result = (
                shortTokens: r0.tokens,
                shortReason: r0.finishReason,
                longTokens: r1.tokens,
                longReason: r1.finishReason,
                chainedSteps: engine.chainedStepCount,
                redraws: engine.loopForTesting.constrainedChainRedrawCount
            )
            await engine.shutdown()
            return result
        }

        let legacy = try await runMixed(useOptimized: false)
        let optimized = try await runMixed(useOptimized: true)

        #expect(optimized.shortTokens == legacy.shortTokens)
        #expect(optimized.shortReason == .stop)
        #expect(optimized.shortReason == legacy.shortReason)
        #expect(optimized.longTokens == legacy.longTokens)
        #expect(optimized.longReason == .stop)
        #expect(optimized.longReason == legacy.longReason)
        #expect(optimized.chainedSteps > 0)
        #expect(optimized.redraws > 0)
    }

    @Test("Karol exact budget limit: last token finishes with .length, not impossible_state")
    func exactBudgetLimitFinishesWithLengthNotImpossibleState() async throws {
        try ensureServerEquivalenceMetallib()
        let tokenizer = EquivalenceByteTokenizer()
        let budget = 14
        let format = soapFormat()

        func runBudget(useOptimized: Bool) async throws -> (
            tokens: [Int],
            finishReason: CBv2FinishReason?,
            failure: String?,
            chainedSteps: Int
        ) {
            let guided = MLXServerGuidedGeneration()
            let budgetConstraint: any CBv2TokenConstraint
            if useOptimized {
                budgetConstraint = try #require(
                    await guided.tokenConstraint(
                        for: format, tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/budget-length"),
                        maxTokens: budget, fallbackTokenID: EquivalenceByteTokenizer.eosID))
            } else {
                let rawBudget = try #require(
                    await guided.constraint(
                        for: format, tokenizer: tokenizer,
                        configuration: ModelConfiguration(id: "equiv/budget-length")))
                budgetConstraint = UnoptimizedLegacyOracle(
                    constraint: rawBudget.matcher,
                    vocabSize: rawBudget.vocabSize,
                    maxTokens: budget,
                    fallbackTokenID: EquivalenceByteTokenizer.eosID)
            }
            let layerKinds = [
                CBv2LayerKind(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)
            ]
            let sampler = CBv2DefaultSampler(fallbackSeed: 42)
            let engine = EngineV2(
                model: AdversarialJSONTransitionModel(
                    vocab: EquivalenceByteTokenizer.vocabSize,
                    eosID: EquivalenceByteTokenizer.eosID),
                layerKinds: layerKinds,
                backend: EquivalenceKVBackend(),
                cacheProvider: EquivalenceCacheProvider(layerKinds: layerKinds),
                sampler: sampler,
                schedulerConfig: .init(
                    maxConcurrentRequests: 2,
                    maxBatchedTokensPerStep: 32,
                    prefillChunkSize: 16,
                    maxWaiting: 4,
                    enablePrefixCache: false),
                loopConfig: CBv2EngineLoopConfig(idleRecheckInterval: 0.01),
                admissionConfig: .init(watermarkFraction: 0))

            let id = CBv2RequestID(5030)
            let stream = try engine.submit(
                CBv2Request(
                    id: id,
                    promptTokens: [EquivalenceByteTokenizer.bosID],
                    sampling: CBv2SamplingParams(temperature: 0),
                    maxTokens: budget,
                    stopTokens: [EquivalenceByteTokenizer.eosID],
                    prefixCacheEnabled: false,
                    tokenConstraint: budgetConstraint))
            let collected = await collectEvents(stream)
            let failure = sampler.tokenConstraintFailure(for: id)
            let chained = engine.chainedStepCount
            await engine.shutdown()
            return (collected.tokens, collected.finishReason, failure, chained)
        }

        let legacy = try await runBudget(useOptimized: false)
        let optimized = try await runBudget(useOptimized: true)

        #expect(optimized.tokens.count == budget)
        #expect(optimized.tokens == legacy.tokens)
        #expect(optimized.finishReason == .length)
        #expect(optimized.finishReason == legacy.finishReason)
        #expect(optimized.failure == nil)
        #expect(optimized.chainedSteps > 0)
    }

    private func collectEvents(_ stream: AsyncStream<CBv2Event>) async -> (
        tokens: [Int], finishReason: CBv2FinishReason?
    ) {
        var tokens: [Int] = []
        var finishReason: CBv2FinishReason?
        for await event in stream {
            switch event {
            case .delta(_, let chunkTokens, _):
                tokens.append(contentsOf: chunkTokens)
            case .finished(let reason, _):
                finishReason = reason
            }
        }
        return (tokens, finishReason)
    }
}
