// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon

/// Caches grammar templates for the loaded model. Each request owns its matcher.
actor MLXServerGuidedGeneration {
    /// Caps consecutive JSON whitespace characters in XGrammar's FSM so
    /// pretty-printed multiline output works while CBv2 cannot enter an
    /// unbounded whitespace loop.
    static let defaultMaxWhitespaceCount = 32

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
        let sortedStops = MLXCBv2ServerEngine.resolvedStopTokens(
            tokenizer: hostTokenizer, configuration: configuration
        ).sorted()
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
                tokenizer: grammarTokenizer, jsonSchema: source,
                anyWhitespace: true, maxWhitespaceCount: Self.defaultMaxWhitespaceCount)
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
        guard let grammar = try constraint(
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
final class MLXServerTokenConstraint: CBv2TokenConstraint, @unchecked Sendable {
    let mode: CBv2TokenConstraintMode = .required
    let initialState = 0
    let maxTokens: Int
    let fallbackTokenID: Int

    private let constraint: GrammarConstraint
    private let vocabSize: Int
    private let lock = NSLock()
    private var currentState = 0

    init(
        constraint: GrammarConstraint, vocabSize: Int, maxTokens: Int, fallbackTokenID: Int
    ) {
        self.constraint = constraint
        self.vocabSize = vocabSize
        self.maxTokens = maxTokens
        self.fallbackTokenID = fallbackTokenID
    }

    func allowedTokenIDs(state: Int, remainingTokens: Int) -> [Int] {
        lock.withLock {
            guard state == currentState, remainingTokens > 0 else { return [] }
            guard let mask = try? constraint.computeMask() else { return [] }
            if !mask.needsApply { return Array(0 ..< vocabSize) }
            var tokenIDs: [Int] = []
            for tokenID in 0 ..< vocabSize {
                let word = UInt32(bitPattern: mask.mask[tokenID / 32])
                if word & (UInt32(1) << UInt32(tokenID % 32)) != 0 {
                    tokenIDs.append(tokenID)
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
            currentState += 1
            return currentState
        }
    }
}
