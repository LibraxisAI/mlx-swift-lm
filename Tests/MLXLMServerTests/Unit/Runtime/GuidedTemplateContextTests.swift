import MLXGuidedGeneration
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct GuidedTemplateContextTests {
        private struct TurnStopTokenizer: MLXLMCommon.Tokenizer {
            func encode(text: String, addSpecialTokens: Bool) -> [Int] {
                if text == "<turn|>" { return [106] }
                if text == "<atomic>" { return [107] }
                return text.unicodeScalars.map { Int($0.value) }
            }

            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

            func convertTokenToId(_ token: String) -> Int? {
                switch token {
                case "</s>": return 1
                case "<turn|>": return 106
                default: return nil
                }
            }

            func convertIdToToken(_ id: Int) -> String? { nil }

            var bosToken: String? { nil }
            var eosToken: String? { "</s>" }
            var unknownToken: String? { nil }

            func applyChatTemplate(
                messages: [[String: any Sendable]],
                tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        private func context(
            effort: String?, format: OpenAIResponseFormat?
        ) throws -> (thinking: Bool, effort: String)? {
            var request = OpenAIChatCompletionRequest(model: "m", messages: [])
            request.reasoning = effort.map { OpenAIReasoningConfig(effort: $0) }
            request.responseFormat = format
            guard let values = try MLXModelContainerEngine.chatTemplateContext(for: request) else {
                return nil
            }
            return (values["enable_thinking"] as? Bool ?? true, values["reasoning_effort"] as? String ?? "")
        }

        @Test(arguments: [OpenAIResponseFormat.jsonObject()])
        func guidedOutputDisablesThinkingWhateverTheEffort(format: OpenAIResponseFormat) throws {
            for effort in [nil, "none", "low", "medium", "high", "xhigh"] as [String?] {
                let result = try context(effort: effort, format: format)
                #expect(result?.thinking == false)
                #expect(result?.effort == "none")
            }
        }

        @Test
        func plainTextKeepsTheRequestedEffort() throws {
            #expect(try context(effort: nil, format: nil) == nil)
            #expect(try context(effort: "medium", format: .text())?.thinking == true)
            #expect(try context(effort: "medium", format: nil)?.effort == "medium")
            #expect(try context(effort: "none", format: nil)?.thinking == false)
        }

        @Test
        func invalidEffortStillThrowsOnGuidedRequests() {
            #expect(throws: (any Error).self) {
                _ = try context(effort: "bogus", format: .jsonObject())
            }
        }

        @Test
        func resolvedStopTokensIncludePrimaryEOSExtraEOSAndConfiguredIDs() {
            var config = ModelConfiguration(id: "gemma4-test")
            config.eosTokenIds = [1, 105]
            config.extraEOSTokens = ["<turn|>", "<atomic>", "multi-token-stop"]
            let stops = MLXCBv2ServerEngine.resolvedStopTokens(
                tokenizer: TurnStopTokenizer(), configuration: config)
            #expect(stops == Set([1, 105, 106, 107]))
        }

        private struct ASCIIGuidedTokenizer: MLXLMCommon.Tokenizer {
            private static let eosID = 128
            private static let tokens: [String] =
                (0 ..< 128).map { String(UnicodeScalar($0)!) } + ["</s>"]

            func encode(text: String, addSpecialTokens: Bool) -> [Int] {
                text.utf8.map { Int($0) }
            }

            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                String(
                    decoding: tokenIds.compactMap { $0 < 128 ? UInt8($0) : nil },
                    as: UTF8.self
                )
            }

            func convertTokenToId(_ token: String) -> Int? {
                Self.tokens.firstIndex(of: token)
            }

            func convertIdToToken(_ id: Int) -> String? {
                Self.tokens.indices.contains(id) ? Self.tokens[id] : nil
            }

            var bosToken: String? { nil }
            var eosToken: String? { "</s>" }
            var unknownToken: String? { nil }

            func applyChatTemplate(
                messages: [[String: any Sendable]],
                tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        private static func expectGrammarAccepts(
            _ text: String,
            matcher: GrammarConstraint,
            eosID: Int32 = 128,
            sourceLocation: SourceLocation = #_sourceLocation
        ) throws {
            for (index, byte) in text.utf8.enumerated() {
                do {
                    _ = try matcher.commitToken(Int32(byte))
                } catch {
                    Issue.record(
                        "Grammar rejected byte \(byte) at index \(index): \(error)",
                        sourceLocation: sourceLocation
                    )
                    throw error
                }
            }
            let finished = try matcher.commitToken(eosID)
            #expect(finished.isTerminated, sourceLocation: sourceLocation)
        }

        @Test
        func serverGuidedGenerationAcceptsMultilineWhitespaceAndCapsRun() async throws {
            let guided = MLXServerGuidedGeneration()
            let tokenizer = ASCIIGuidedTokenizer()
            let config = ModelConfiguration(id: "guided-whitespace-test")

            let schemaFormat = OpenAIResponseFormat.jsonSchema(
                .init(
                    name: "payload",
                    strict: true,
                    schema: .object([
                        "type": .string("object"),
                        "required": .array([.string("name"), .string("items"), .string("nested")]),
                        "additionalProperties": .bool(false),
                        "properties": .object([
                            "name": .object(["type": .string("string")]),
                            "items": .object([
                                "type": .string("array"),
                                "items": .object(["type": .string("integer")]),
                            ]),
                            "nested": .object([
                                "type": .string("object"),
                                "required": .array([.string("flag")]),
                                "additionalProperties": .bool(false),
                                "properties": .object([
                                    "flag": .object(["type": .string("boolean")])
                                ]),
                            ]),
                        ]),
                    ])
                )
            )

            // .jsonObject() allows arbitrary key order and arbitrarily nested objects.
            let openObjectSamples: [String] = [
                """
                {
                  "name": "ok",
                  "items": [
                    1,
                    2
                  ],
                  "nested": {
                    "deep": {
                        "flag": true
                    }
                  }
                }
                """,
                "{\n\t\"name\"\t:\t\"ok\",\n\t\"items\"\t:\n\t[\n\t\t1,\n\t\t2\n\t],\n\t\"nested\":\n\t{\n\t\t\"flag\"\t:\ttrue\n\t}\n}",
            ]

            // .jsonSchema(...) encodes schema keys with `.sortedKeys`, so strict property order is items, name, nested.
            let strictSchemaSamples: [String] = [
                """
                {
                    "items": [
                        1,
                        2
                    ],
                    "name": "ok",
                    "nested": {
                        "flag": true
                    }
                }
                """,
                "{\n\t\"items\"\t:\n\t[\n\t\t1,\n\t\t2\n\t],\n\t\"name\"\t:\t\"ok\",\n\t\"nested\":\n\t{\n\t\t\"flag\"\t:\ttrue\n\t}\n}",
            ]

            for (format, samples) in [
                (OpenAIResponseFormat.jsonObject(), openObjectSamples),
                (schemaFormat, strictSchemaSamples),
            ] {
                for sample in samples {
                    let grammar = try #require(
                        await guided.constraint(
                            for: format, tokenizer: tokenizer, configuration: config)
                    )
                    try Self.expectGrammarAccepts(sample, matcher: grammar.matcher)
                }

                // Exact cap: MLXServerGuidedGeneration.defaultMaxWhitespaceCount (32) accepted,
                // 33rd consecutive whitespace character rejected.
                let limit = MLXServerGuidedGeneration.defaultMaxWhitespaceCount
                #expect(limit == 32)
                let capGrammar = try #require(
                    await guided.constraint(
                        for: format, tokenizer: tokenizer, configuration: config)
                )
                _ = try capGrammar.matcher.commitToken(Int32(Character("{").asciiValue!))
                for _ in 0 ..< limit {
                    _ = try capGrammar.matcher.commitToken(Int32(Character(" ").asciiValue!))
                }
                #expect(throws: GrammarError.self) {
                    _ = try capGrammar.matcher.commitToken(Int32(Character(" ").asciiValue!))
                }
                _ = try capGrammar.matcher.commitToken(Int32(Character("\"").asciiValue!))
            }
        }
    }
}
