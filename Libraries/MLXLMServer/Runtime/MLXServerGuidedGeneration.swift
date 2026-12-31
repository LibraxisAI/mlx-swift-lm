// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

/// Caches grammar templates for the loaded model. Each request owns its matcher.
actor MLXServerGuidedGeneration {
    struct RequestGrammar: Sendable {
        let matcher: GrammarConstraint
        let vocabSize: Int
    }

    private struct TokenizerIdentity: Equatable {
        let directory: URL?
        let modelName: String
        let eos: Int
        let stopTokenIds: [Int]
    }

    private var tokenizerIdentity: TokenizerIdentity?
    private var tokenizer: GrammarTokenizer?
    private var templates: [String: GrammarConstraint] = [:]

    func constraint(
        for format: OpenAIResponseFormat?,
        tokenizer hostTokenizer: any Tokenizer,
        configuration: ModelConfiguration
    ) throws -> RequestGrammar? {
        guard let source = try schemaSource(for: format) else { return nil }
        guard let eos = hostTokenizer.eosTokenId, let grammarEOS = Int32(exactly: eos) else {
            throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                "Structured output requires a tokenizer with an end-of-sequence token")
        }
        var declaredStops = Set<Int>([eos])
        declaredStops.formUnion(configuration.eosTokenIds)
        for token in configuration.extraEOSTokens {
            if let id = hostTokenizer.convertTokenToId(token) {
                declaredStops.insert(id)
            }
        }
        let sortedStops = declaredStops.sorted()
        let identity = TokenizerIdentity(
            directory: try? configuration.tokenizerDirectory, modelName: configuration.name,
            eos: eos, stopTokenIds: sortedStops)
        let grammarTokenizer: GrammarTokenizer
        if tokenizerIdentity == identity, let tokenizer {
            grammarTokenizer = tokenizer
        } else {
            let vocabulary = TokenizerVocabExtractor.extractForGrammar(from: hostTokenizer)
            guard vocabulary.vocab.indices.contains(eos) else {
                throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                    "The end-of-sequence token is outside the grammar vocabulary")
            }
            let tokenizer = try GrammarTokenizer(
                vocab: vocabulary.vocab, vocabType: vocabulary.vocabType,
                eosTokenId: grammarEOS, stopTokenIds: sortedStops)
            self.tokenizer = tokenizer
            tokenizerIdentity = identity
            templates.removeAll()
            grammarTokenizer = tokenizer
        }

        if let template = templates[source] {
            do {
                return .init(
                    matcher: try template.freshMatcher(), vocabSize: grammarTokenizer.vocabSize)
            } catch GrammarError.forkFailed {
                templates.removeValue(forKey: source)
            }
        }

        let template: GrammarConstraint
        do {
            template = try GrammarConstraint(
                tokenizer: grammarTokenizer, jsonSchema: source, anyWhitespace: false)
        } catch GrammarError.invalidJSONSchema {
            throw MLXOpenAIServiceError.invalidResponseFormatOutput("Invalid JSON schema")
        }
        do {
            let matcher = try template.freshMatcher()
            if templates.count >= 32, let evicted = templates.keys.first {
                templates.removeValue(forKey: evicted)
            }
            templates[source] = template
            return .init(matcher: matcher, vocabSize: grammarTokenizer.vocabSize)
        } catch GrammarError.forkFailed {
            // The unforked instance is still fresh and will be owned by this request.
            return .init(matcher: template, vocabSize: grammarTokenizer.vocabSize)
        }
    }

    func tokenConstraint(
        for format: OpenAIResponseFormat?,
        tokenizer hostTokenizer: any Tokenizer,
        configuration: ModelConfiguration,
        maxTokens: Int,
        fallbackTokenID: Int
    ) throws -> MLXServerTokenConstraint? {
        guard
            let grammar = try constraint(
                for: format, tokenizer: hostTokenizer, configuration: configuration)
        else {
            return nil
        }
        return MLXServerTokenConstraint(
            constraint: grammar.matcher, vocabSize: grammar.vocabSize, maxTokens: maxTokens,
            fallbackTokenID: fallbackTokenID)
    }

    private func schemaSource(for format: OpenAIResponseFormat?) throws -> String? {
        guard let format else { return nil }
        switch format.type {
        case .text:
            return nil
        case .jsonObject:
            return #"{"additionalProperties":true,"type":"object"}"#
        case .jsonSchema:
            guard let schema = format.jsonSchema else {
                throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                    "response_format json_schema requires a json_schema payload")
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return try String(decoding: encoder.encode(schema.schema), as: UTF8.self)
        }
    }

    static func serialStream(
        model: ModelContainer,
        input: consuming LMInput,
        parameters: GenerateParameters,
        constraint: RequestGrammar
    ) -> (AsyncThrowingStream<MLXServerGenerationEvent, Error>, Task<Void, Never>) {
        let input = SendableBox(input)
        let (stream, continuation) = AsyncThrowingStream<MLXServerGenerationEvent, Error>
            .makeStream()
        let task = Task {
            do {
                let info = try await model.perform { context in
                    try Task.checkCancellation()
                    defer { Stream.defaultStream.synchronize() }
                    return try runSerial(
                        input: input.consume(), context: context, parameters: parameters,
                        constraint: constraint
                    ) { chunk in
                        guard !Task.isCancelled else { return false }
                        if case .terminated = continuation.yield(
                            .parsed(.init(content: chunk, reasoningContent: nil)))
                        {
                            return false
                        }
                        return true
                    }
                }
                try Task.checkCancellation()
                continuation.yield(.info(info))
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { termination in
            if case .cancelled = termination { task.cancel() }
        }
        return (stream, task)
    }

    private static func runSerial(
        input: LMInput, context: ModelContext, parameters: GenerateParameters,
        constraint: RequestGrammar, emit: (String) -> Bool
    ) throws -> ServerGenerationInfo {
        let maxTokens = parameters.maxTokens ?? Int.max
        let promptTokens = input.text.cacheSequenceLength
        let clock = ContinuousClock()
        let start = clock.now
        var firstChunk: ContinuousClock.Instant?
        let generated: Int
        let reason: String
        do {
            generated = try GuidedGenerationLoop.run(
                input: input, context: context, constraint: constraint.matcher,
                maxTokens: maxTokens, vocabSize: constraint.vocabSize, kvCache: parameters.kvCache,
                kvBits: parameters.kvBits, kvGroupSize: parameters.kvGroupSize,
                quantizedKVStart: parameters.quantizedKVStart, prefill: parameters.prefill
            ) { chunk in
                if firstChunk == nil { firstChunk = clock.now }
                return emit(chunk)
            }
            reason = "stop"
        } catch GuidedGenerationError.incompleteOutput {
            generated = maxTokens
            reason = "length"
        } catch is GuidedGenerationError {
            throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                "The generation stopped before satisfying the grammar")
        }
        let end = clock.now
        return .init(
            promptTokens: promptTokens, completionTokens: generated,
            promptTime: seconds((firstChunk ?? end) - start),
            generationTime: seconds(end - (firstChunk ?? end)), stopReason: reason)
    }

    private static func seconds(_ duration: Duration) -> TimeInterval {
        TimeInterval(duration.components.seconds)
            + TimeInterval(duration.components.attoseconds) / 1_000_000_000_000_000_000
    }
}

/// Advances a request's grammar only when CBv2 confirms the sampled token.
final class MLXServerTokenConstraint: CBv2BitmaskTokenConstraint, @unchecked Sendable {
    private static let knownMaskCapacity = 8

    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let maxTokens: Int
    let fallbackTokenID: Int
    var allowsChainedDecode: Bool { true }

    private let constraint: GrammarConstraint
    private let vocabSize: Int
    private let lock = NSLock()
    private var currentState = 0
    private var currentMask: CBv2TokenMask
    private var nextStateID = 1
    private var knownMasks: [(stateID: Int, hash: UInt64, mask: CBv2TokenMask)] = []

    init(
        constraint: GrammarConstraint, vocabSize: Int, maxTokens: Int, fallbackTokenID: Int
    ) {
        self.constraint = constraint
        self.vocabSize = vocabSize
        self.maxTokens = maxTokens
        self.fallbackTokenID = fallbackTokenID
        // Keep stateID 0 reserved for the unadvanced initialState so configure()
        // replays fail loudly instead of aliasing a post-commit mask.
        self.currentMask = Self.captureMask(from: constraint, vocabSize: vocabSize)
    }

    func maskCacheKey(state: Int, remainingTokens: Int) -> Int? {
        remainingTokens > 0 ? state : nil
    }

    func tokenMask(state: Int, remainingTokens: Int) -> CBv2TokenMask {
        lock.withLock {
            guard state == currentState, remainingTokens > 0 else { return .impossible }
            return currentMask
        }
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        switch tokenMask(state: state, remainingTokens: remainingTokens) {
        case .impossible:
            return []
        case .open(let validBits):
            return validBits > 0 ? Array(0 ..< validBits) : []
        case .packedBitmask(let words, let validBits):
            guard validBits > 0 else { return [] }
            var tokenIDs: [Int] = []
            let fullWords = min(words.count, validBits / 32)
            for wordIndex in 0 ..< fullWords {
                var word = UInt32(bitPattern: words[wordIndex])
                let base = wordIndex * 32
                while word != 0 {
                    let bit = word.trailingZeroBitCount
                    tokenIDs.append(base + bit)
                    word &= word &- 1
                }
            }
            let tailBits = validBits % 32
            if tailBits != 0, fullWords < words.count {
                var word =
                    UInt32(bitPattern: words[fullWords]) & ((UInt32(1) << UInt32(tailBits)) - 1)
                let base = fullWords * 32
                while word != 0 {
                    let bit = word.trailingZeroBitCount
                    tokenIDs.append(base + bit)
                    word &= word &- 1
                }
            }
            return tokenIDs
        }
    }

    func nextState(state: Int, tokenID: Int) -> Int? {
        lock.withLock {
            guard state == currentState, let token = Int32(exactly: tokenID),
                let result = try? constraint.commitToken(token), result.tokens.isEmpty
            else {
                return nil
            }
            // XGrammar forbids computeMask() after accepting a stop token.
            if result.isTerminated {
                let id = nextStateID
                nextStateID += 1
                currentState = id
                currentMask = .impossible
                return id
            }
            let nextMask = Self.captureMask(from: constraint, vocabSize: vocabSize)
            if nextMask == .impossible {
                let id = nextStateID
                nextStateID += 1
                currentState = id
                currentMask = .impossible
                return id
            }
            let hash = Self.maskHash(nextMask)
            if let index = knownMasks.firstIndex(where: { $0.hash == hash && $0.mask == nextMask })
            {
                let entry = knownMasks.remove(at: index)
                knownMasks.append(entry)
                currentState = entry.stateID
                currentMask = entry.mask
                return entry.stateID
            }
            let id = nextStateID
            nextStateID += 1
            if knownMasks.count >= Self.knownMaskCapacity {
                knownMasks.removeFirst()
            }
            knownMasks.append((stateID: id, hash: hash, mask: nextMask))
            currentState = id
            currentMask = nextMask
            return id
        }
    }

    private static func captureMask(
        from constraint: GrammarConstraint, vocabSize: Int
    ) -> CBv2TokenMask {
        guard vocabSize > 0, let mask = try? constraint.computeMask() else { return .impossible }
        if !mask.needsApply { return .open(validBits: vocabSize) }
        let wordCount = (vocabSize - 1) / 32 + 1
        let copyCount = min(mask.mask.count, wordCount)
        guard copyCount > 0 else { return .impossible }
        var normalized = [Int32](repeating: 0, count: wordCount)
        var hasAllowed = false
        let tailBits = vocabSize % 32
        for index in 0 ..< copyCount {
            var word = UInt32(bitPattern: mask.mask[index])
            if tailBits != 0, index == wordCount - 1 {
                word &= (UInt32(1) << UInt32(tailBits)) - 1
            }
            normalized[index] = Int32(bitPattern: word)
            if word != 0 { hasAllowed = true }
        }
        guard hasAllowed else { return .impossible }
        return .packedBitmask(words: normalized, validBits: vocabSize)
    }

    private static func maskHash(_ mask: CBv2TokenMask) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        func mix(_ value: UInt64) {
            hash ^= value
            hash &*= 0x0000_0100_0000_01b3
        }
        switch mask {
        case .impossible:
            mix(0)
        case .open(let validBits):
            mix(1)
            mix(UInt64(bitPattern: Int64(validBits)))
        case .packedBitmask(let words, let validBits):
            mix(2)
            mix(UInt64(bitPattern: Int64(validBits)))
            mix(UInt64(words.count))
            for word in words {
                mix(UInt64(UInt32(bitPattern: word)))
            }
        }
        return hash
    }
}
