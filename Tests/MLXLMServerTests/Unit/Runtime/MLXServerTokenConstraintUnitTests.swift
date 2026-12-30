// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// Operator RED unit tests (zero Metal/MLX arrays) verifying MLXServerTokenConstraint
// packed bitmask parity, stable maskCacheKey/state deduplication across JSON string
// tokens, allowsChainedDecode opt-in, and fail-closed edge cases against real XGrammar.

import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite("MLXServerTokenConstraint XGrammar bitmask & state caching")
    struct MLXServerTokenConstraintUnitTests {
        /// Byte-fallback tokenizer: ids 0..<256 map to raw bytes (`<0x00>`..`<0xFF>`),
        /// 256 is EOS (`</s>`), 257 is BOS (`<s>`). `TokenizerVocabExtractor` detects
        /// `.byteFallback` with `vocabSize = 258` and needs zero model files on disk.
        private struct ByteFallbackTestTokenizer: MLXLMCommon.Tokenizer {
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
                if id >= 0 && id < 256 {
                    return String(format: "<0x%02X>", id)
                }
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

        private func soapSchemaFormat() -> OpenAIResponseFormat {
            .jsonSchema(
                .init(
                    name: "soap_unit",
                    description: nil,
                    strict: true,
                    schema: .object([
                        "type": .string("object"),
                        "additionalProperties": .bool(false),
                        "properties": .object([
                            "complaint": .object(["type": .string("string")]),
                            "weight_kg": .object(["type": .string("number")]),
                            "severity": .object([
                                "type": .string("string"),
                                "enum": .array([.string("mild"), .string("moderate")]),
                            ]),
                        ]),
                        "required": .array([
                            .string("complaint"), .string("weight_kg"), .string("severity"),
                        ]),
                    ])))
        }

        private func unpack(_ mask: CBv2TokenMask) -> [Int] {
            switch mask {
            case .impossible:
                return []
            case .open(let validBits):
                return validBits > 0 ? Array(0 ..< validBits) : []
            case .packedBitmask(let words, let validBits):
                var ids: [Int] = []
                for tokenID in 0 ..< max(0, validBits) {
                    let wordIdx = tokenID / 32
                    guard wordIdx < words.count else { break }
                    let word = UInt32(bitPattern: words[wordIdx])
                    if word & (UInt32(1) << UInt32(tokenID % 32)) != 0 {
                        ids.append(tokenID)
                    }
                }
                return ids
            }
        }

        @Test("tokenMask matches allowedTokenIDs at every JSON step and deduplicates string states")
        func bitmaskMatchesAllowedIDsAndReusesStringState() async throws {
            let guided = MLXServerGuidedGeneration()
            let tokenizer = ByteFallbackTestTokenizer()
            // Keys follow alphabetical order and canonical `": "` / `", "` spacing (`anyWhitespace: false`).
            let sampleJSON =
                #"{"complaint": "Osowialosc i wymioty od rana", "severity": "mild", "weight_kg": 18.4}"#
            let tokens = tokenizer.encode(text: sampleJSON, addSpecialTokens: false)

            let constraint = try #require(
                await guided.tokenConstraint(
                    for: soapSchemaFormat(),
                    tokenizer: tokenizer,
                    configuration: ModelConfiguration(id: "unit/soap"),
                    maxTokens: tokens.count + 8,
                    fallbackTokenID: ByteFallbackTestTokenizer.eosID))

            // Must opt into packed bitmask fast path and chained decode.
            #expect(constraint.allowsChainedDecode)
            let bitmaskConstraint = try #require(
                constraint as (any CBv2TokenConstraint) as? any CBv2BitmaskTokenConstraint)

            var state = constraint.initialState
            var stringBodyStates: [Int] = []
            var inComplaintString = false
            var quoteCount = 0

            for (step, token) in tokens.enumerated() {
                let remaining = (tokens.count + 8) - step
                let key = constraint.maskCacheKey(state: state, remainingTokens: remaining)
                #expect(key == state)

                let mask = bitmaskConstraint.tokenMask(state: state, remainingTokens: remaining)
                let legacy = constraint.allowedTokenIDs(state: state, remainingTokens: remaining)
                #expect(
                    unpack(mask) == legacy,
                    "Packed bitmask diverged from allowedTokenIDs at step \(step)")
                #expect(
                    legacy.contains(token),
                    "Valid JSON byte \(token) must be allowed at step \(step)")

                if inComplaintString && token != Int(UInt8(ascii: "\"")) {
                    stringBodyStates.append(state)
                }
                if token == Int(UInt8(ascii: "\"")) {
                    quoteCount += 1
                    // Quote 1..2 = "complaint", quote 3..4 = "Osowialosc i wymioty od rana"
                    inComplaintString = (quoteCount == 3)
                }

                let next = try #require(
                    constraint.nextState(state: state, tokenID: token),
                    "Valid JSON token failed to commit at step \(step)")
                state = next
            }

            // Inside the long string value ("Osowialosc i wymioty od rana"), consecutive
            // ASCII characters share the exact same XGrammar bitmask, so state ID must stay
            // stable (enabling both GPU MaskCache hits and zero-redraw chained decode).
            #expect(stringBodyStates.count >= 20)
            let uniqueStringStates = Set(stringBodyStates)
            #expect(
                uniqueStringStates.count == 1,
                "Expected stable deduplicated state inside JSON string body, got \(uniqueStringStates)"
            )

            // After full valid JSON object, EOS must be allowed.
            let finalAllowed = unpack(bitmaskConstraint.tokenMask(state: state, remainingTokens: 4))
            #expect(finalAllowed.contains(ByteFallbackTestTokenizer.eosID))

            // Karol Trap #1: committing EOS terminates the grammar; nextState must return a
            // dedicated terminal state WITHOUT calling computeMask() on the terminated matcher.
            let terminalState = try #require(
                constraint.nextState(state: state, tokenID: ByteFallbackTestTokenizer.eosID),
                "Committing valid EOS stop token must succeed with a terminal state, not nil")
            #expect(terminalState != state)
            #expect(terminalState != constraint.initialState)
            #expect(
                bitmaskConstraint.tokenMask(state: terminalState, remainingTokens: 4) == .impossible
            )
        }

        @Test("initialState 0 is reserved exclusively for an unadvanced matcher")
        func initialStateZeroIsNeverReusedAfterCommit() async throws {
            let guided = MLXServerGuidedGeneration()
            let tokenizer = ByteFallbackTestTokenizer()
            let constraint = try #require(
                await guided.tokenConstraint(
                    for: soapSchemaFormat(),
                    tokenizer: tokenizer,
                    configuration: ModelConfiguration(id: "unit/soap-replay-guard"),
                    maxTokens: 64,
                    fallbackTokenID: ByteFallbackTestTokenizer.eosID))

            let prefix = tokenizer.encode(text: #"{"com"#, addSpecialTokens: false)
            #expect(prefix.count == 5)
            var state = constraint.initialState
            #expect(state == 0)
            for token in prefix {
                state = try #require(constraint.nextState(state: state, tokenID: token))
                #expect(
                    state != constraint.initialState,
                    "Post-commit state must never alias initialState 0")
            }

            // Replaying from initialState 0 on an already-advanced matcher must refuse loudly.
            #expect(constraint.nextState(state: 0, tokenID: prefix[0]) == nil)
        }

        @Test("fails closed when remainingTokens <= 0, state mismatches, or token is invalid")
        func failsClosedOnBoundaryConditions() async throws {
            let guided = MLXServerGuidedGeneration()
            let tokenizer = ByteFallbackTestTokenizer()
            let constraint = try #require(
                await guided.tokenConstraint(
                    for: soapSchemaFormat(),
                    tokenizer: tokenizer,
                    configuration: ModelConfiguration(id: "unit/soap-fail"),
                    maxTokens: 16,
                    fallbackTokenID: ByteFallbackTestTokenizer.eosID))
            let bitmaskConstraint = try #require(
                constraint as (any CBv2TokenConstraint) as? any CBv2BitmaskTokenConstraint)
            let state = constraint.initialState

            #expect(constraint.maskCacheKey(state: state, remainingTokens: 0) == nil)
            #expect(bitmaskConstraint.tokenMask(state: state, remainingTokens: 0) == .impossible)
            #expect(constraint.allowedTokenIDs(state: state, remainingTokens: 0).isEmpty)

            // Wrong state ID fails closed.
            #expect(
                bitmaskConstraint.tokenMask(state: state + 99, remainingTokens: 4) == .impossible)
            #expect(constraint.nextState(state: state + 99, tokenID: Int(UInt8(ascii: "{"))) == nil)

            // Invalid first byte (']' cannot start a JSON object) returns nil.
            #expect(constraint.nextState(state: state, tokenID: Int(UInt8(ascii: "]"))) == nil)
        }
    }
}
