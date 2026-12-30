// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Hummingbird
import HummingbirdTesting
import MLXGuidedGeneration
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite("JSON Schema Property Order Preservation")
    struct JSONSchemaPropertyOrderTests {
        private final class CapturedRequestBox: @unchecked Sendable {
            private let lock = NSLock()
            private var _requests: [OpenAIChatCompletionRequest] = []

            var requests: [OpenAIChatCompletionRequest] {
                lock.withLock { _requests }
            }

            func append(_ request: OpenAIChatCompletionRequest) {
                lock.withLock { _requests.append(request) }
            }
        }

        private struct CapturingStubEngine: MLXServerEngine {
            let captured: CapturedRequestBox
            let replyContent: String

            func availableModels() async throws -> [MLXServerModel] {
                [.init(id: "gemma-4-test")]
            }

            func streamChatCompletion(
                request: OpenAIChatCompletionRequest
            ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
                captured.append(request)
                let content = replyContent
                return AsyncThrowingStream { continuation in
                    continuation.yield(.content(content))
                    continuation.yield(
                        .info(
                            .init(
                                promptTokens: 16,
                                completionTokens: 8,
                                promptTime: 0.01,
                                generationTime: 0.02,
                                stopReason: "stop"
                            )
                        )
                    )
                    continuation.finish()
                }
            }

            func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
                .init(tokens: [1])
            }
            func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
                .init(text: "ok")
            }
            func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
                .init(tokens: [1])
            }
        }

        private struct ASCIIGuidedTokenizer: MLXLMCommon.Tokenizer {
            static let eosID: Int32 = 128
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

        private static func acceptsJSON(
            _ json: String,
            guided: MLXServerGuidedGeneration,
            format: OpenAIResponseFormat?
        ) async throws -> Bool {
            let grammar = try #require(
                await guided.constraint(
                    for: format,
                    tokenizer: ASCIIGuidedTokenizer(),
                    configuration: ModelConfiguration(id: "property-order-test")
                )
            )
            for byte in json.utf8 {
                do {
                    _ = try grammar.matcher.commitToken(Int32(byte))
                } catch {
                    return false
                }
            }
            do {
                let finished = try grammar.matcher.commitToken(ASCIIGuidedTokenizer.eosID)
                return finished.isTerminated
            } catch {
                return false
            }
        }

        private static func captureHTTPRequests(
            uri: String,
            body: String,
            replyContent: String = #"{"zebra": "dot", "mango": "gold", "apple": "red"}"#
        ) async throws -> [OpenAIChatCompletionRequest] {
            let box = CapturedRequestBox()
            let service = MLXOpenAIService(
                engine: CapturingStubEngine(captured: box, replyContent: replyContent),
                servedModelName: "gemma-4-test"
            )
            let app = MLXServerApplication.buildApplication(
                service: service, host: "127.0.0.1", port: 8105
            )
            try await app.test(.router) { client in
                try await client.execute(
                    uri: uri,
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: body)
                ) { response in
                    #expect(response.status == .ok)
                }
            }
            return box.requests
        }

        private static func expectPropertiesInOrder(
            _ systemText: String,
            _ ordered: [String],
            sourceLocation: SourceLocation = #_sourceLocation
        ) {
            guard let propsStart = systemText.range(of: "\"properties\"") else {
                Issue.record(
                    "Expected \"properties\" in system prompt: \(systemText)",
                    sourceLocation: sourceLocation
                )
                return
            }
            let tail = systemText[propsStart.upperBound...]
            let endIndex = tail.range(of: "\"required\"")?.lowerBound ?? systemText.endIndex
            let propsSlice = String(systemText[propsStart.lowerBound ..< endIndex])

            var searchStart = propsSlice.startIndex
            for needle in ordered {
                guard
                    let range = propsSlice.range(
                        of: needle, range: searchStart ..< propsSlice.endIndex)
                else {
                    Issue.record(
                        "Expected property \(needle) in order inside properties block: \(propsSlice)",
                        sourceLocation: sourceLocation
                    )
                    return
                }
                searchStart = range.upperBound
            }
        }

        @Test("/v1/responses preserves zebra, mango, apple property order in XGrammar and prompt")
        func responsesPreservesTopLevelPropertyOrder() async throws {
            let body = """
                {
                  "model": "gemma-4-test",
                  "input": "Fill zebra, mango, apple.",
                  "text": {
                    "format": {
                      "type": "json_schema",
                      "name": "order_test",
                      "strict": true,
                      "schema": {
                        "type": "object",
                        "properties": {
                          "zebra": {"type": "string"},
                          "mango": {"type": "string"},
                          "apple": {"type": "string"}
                        },
                        "required": ["zebra", "mango", "apple"],
                        "additionalProperties": false
                      }
                    }
                  }
                }
                """

            let captured = try await Self.captureHTTPRequests(uri: "/v1/responses", body: body)
            let request = try #require(captured.first)

            // 1. Prompt instruction must preserve schema order inside "properties", not alphabetical.
            let systemText = try #require(
                request.messages.first(where: { $0.role == .system })?.textContent
            )
            Self.expectPropertiesInOrder(systemText, ["\"zebra\"", "\"mango\"", "\"apple\""])

            // 2. XGrammar must accept schema order and REJECT alphabetical order.
            let guided = MLXServerGuidedGeneration()
            #expect(
                try await Self.acceptsJSON(
                    #"{"zebra": "dot", "mango": "gold", "apple": "red"}"#,
                    guided: guided,
                    format: request.responseFormat
                )
            )
            #expect(
                try await !Self.acceptsJSON(
                    #"{"apple": "red", "mango": "gold", "zebra": "dot"}"#,
                    guided: guided,
                    format: request.responseFormat
                )
            )
        }

        @Test("/v1/chat/completions preserves zebra, mango, apple property order in XGrammar and prompt")
        func chatCompletionsPreservesTopLevelPropertyOrder() async throws {
            let body = """
                {
                  "model": "gemma-4-test",
                  "messages": [{"role": "user", "content": "Fill zebra, mango, apple."}],
                  "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                      "name": "order_test",
                      "strict": true,
                      "schema": {
                        "type": "object",
                        "properties": {
                          "zebra": {"type": "string"},
                          "mango": {"type": "string"},
                          "apple": {"type": "string"}
                        },
                        "required": ["zebra", "mango", "apple"],
                        "additionalProperties": false
                      }
                    }
                  }
                }
                """

            let captured = try await Self.captureHTTPRequests(
                uri: "/v1/chat/completions", body: body
            )
            let request = try #require(captured.first)

            let systemText = try #require(
                request.messages.first(where: { $0.role == .system })?.textContent
            )
            Self.expectPropertiesInOrder(systemText, ["\"zebra\"", "\"mango\"", "\"apple\""])

            let guided = MLXServerGuidedGeneration()
            #expect(
                try await Self.acceptsJSON(
                    #"{"zebra": "dot", "mango": "gold", "apple": "red"}"#,
                    guided: guided,
                    format: request.responseFormat
                )
            )
            #expect(
                try await !Self.acceptsJSON(
                    #"{"apple": "red", "mango": "gold", "zebra": "dot"}"#,
                    guided: guided,
                    format: request.responseFormat
                )
            )
        }

        @Test("/v1/chat/completions/batch preserves distinct per-request schema order and cache isolation")
        func batchChatCompletionsPreservesPerItemOrderAndCacheIsolation() async throws {
            let body = """
                [
                  {
                    "model": "gemma-4-test",
                    "messages": [{"role": "user", "content": "first"}],
                    "response_format": {
                      "type": "json_schema",
                      "json_schema": {
                        "name": "order_a",
                        "strict": true,
                        "schema": {
                          "type": "object",
                          "properties": {
                            "zebra": {"type": "string"},
                            "mango": {"type": "string"},
                            "apple": {"type": "string"}
                          },
                          "required": ["zebra", "mango", "apple"],
                          "additionalProperties": false
                        }
                      }
                    }
                  },
                  {
                    "model": "gemma-4-test",
                    "messages": [{"role": "user", "content": "second"}],
                    "response_format": {
                      "type": "json_schema",
                      "json_schema": {
                        "name": "order_b",
                        "strict": true,
                        "schema": {
                          "type": "object",
                          "properties": {
                            "apple": {"type": "string"},
                            "mango": {"type": "string"},
                            "zebra": {"type": "string"}
                          },
                          "required": ["apple", "mango", "zebra"],
                          "additionalProperties": false
                        }
                      }
                    }
                  }
                ]
                """

            let captured = try await Self.captureHTTPRequests(
                uri: "/v1/chat/completions/batch", body: body
            )
            #expect(captured.count == 2)

            // Share a single MLXServerGuidedGeneration cache across both opposite-order schemas.
            let guided = MLXServerGuidedGeneration()
            #expect(
                try await Self.acceptsJSON(
                    #"{"zebra": "1", "mango": "2", "apple": "3"}"#,
                    guided: guided,
                    format: captured[0].responseFormat
                )
            )
            #expect(
                try await !Self.acceptsJSON(
                    #"{"apple": "3", "mango": "2", "zebra": "1"}"#,
                    guided: guided,
                    format: captured[0].responseFormat
                )
            )
            #expect(
                try await Self.acceptsJSON(
                    #"{"apple": "3", "mango": "2", "zebra": "1"}"#,
                    guided: guided,
                    format: captured[1].responseFormat
                )
            )
            #expect(
                try await !Self.acceptsJSON(
                    #"{"zebra": "1", "mango": "2", "apple": "3"}"#,
                    guided: guided,
                    format: captured[1].responseFormat
                )
            )
        }

        @Test("Nested objects, array items, and $defs preserve exact schema property order")
        func nestedObjectsArrayItemsAndDefsPreservePropertyOrder() async throws {
            let validClinicalJSON =
                #"{"wywiad": "kaszel", "badanie": {"temperatura": 38, "tetno": 90, "oddech": 24}, "ocena": "stabilny", "zalecenia": [{"lek": "A", "dawka": "10mg", "czas": "5d"}], "wizyta": {"powod": "kontrola", "uwagi": "ok", "data": "2026-12-30"}}"#

            let body = """
                {
                  "model": "gemma-4-test",
                  "input": "Clinical note",
                  "text": {
                    "format": {
                      "type": "json_schema",
                      "name": "clinical_note",
                      "strict": true,
                      "schema": {
                        "type": "object",
                        "$defs": {
                          "Wizyta": {
                            "type": "object",
                            "properties": {
                              "powod": {"type": "string"},
                              "uwagi": {"type": "string"},
                              "data": {"type": "string"}
                            },
                            "required": ["powod", "uwagi", "data"],
                            "additionalProperties": false
                          }
                        },
                        "properties": {
                          "wywiad": {"type": "string", "description": "Wywiad \\"wstepny\\"\\\\notatka"},
                          "badanie": {
                            "type": "object",
                            "properties": {
                              "temperatura": {"type": "integer"},
                              "tetno": {"type": "integer"},
                              "oddech": {"type": "integer"}
                            },
                            "required": ["temperatura", "tetno", "oddech"],
                            "additionalProperties": false
                          },
                          "ocena": {"type": "string"},
                          "zalecenia": {
                            "type": "array",
                            "items": {
                              "type": "object",
                              "properties": {
                                "lek": {"type": "string"},
                                "dawka": {"type": "string"},
                                "czas": {"type": "string"}
                              },
                              "required": ["lek", "dawka", "czas"],
                              "additionalProperties": false
                            }
                          },
                          "wizyta": {"$ref": "#/$defs/Wizyta"}
                        },
                        "required": ["wywiad", "badanie", "ocena", "zalecenia", "wizyta"],
                        "additionalProperties": false
                      }
                    }
                  }
                }
                """

            let captured = try await Self.captureHTTPRequests(
                uri: "/v1/responses",
                body: body,
                replyContent: validClinicalJSON
            )
            let request = try #require(captured.first)
            let guided = MLXServerGuidedGeneration()

            // Exact schema order across root, nested object, array items, and $defs must be accepted.
            #expect(
                try await Self.acceptsJSON(
                    validClinicalJSON,
                    guided: guided,
                    format: request.responseFormat
                )
            )

            // Alphabetical top-level order must be rejected.
            let alphabeticalRoot =
                #"{"badanie": {"temperatura": 38, "tetno": 90, "oddech": 24}, "ocena": "stabilny", "wizyta": {"powod": "kontrola", "uwagi": "ok", "data": "2026-12-30"}, "wywiad": "kaszel", "zalecenia": [{"lek": "A", "dawka": "10mg", "czas": "5d"}]}"#
            #expect(
                try await !Self.acceptsJSON(
                    alphabeticalRoot,
                    guided: guided,
                    format: request.responseFormat
                )
            )

            // Alphabetical nested object ("oddech" before "temperatura") must be rejected.
            let alphabeticalNested =
                #"{"wywiad": "kaszel", "badanie": {"oddech": 24, "temperatura": 38, "tetno": 90}, "ocena": "stabilny", "zalecenia": [{"lek": "A", "dawka": "10mg", "czas": "5d"}], "wizyta": {"powod": "kontrola", "uwagi": "ok", "data": "2026-12-30"}}"#
            #expect(
                try await !Self.acceptsJSON(
                    alphabeticalNested,
                    guided: guided,
                    format: request.responseFormat
                )
            )

            // Alphabetical array item ("czas" before "lek") must be rejected.
            let alphabeticalArrayItem =
                #"{"wywiad": "kaszel", "badanie": {"temperatura": 38, "tetno": 90, "oddech": 24}, "ocena": "stabilny", "zalecenia": [{"czas": "5d", "dawka": "10mg", "lek": "A"}], "wizyta": {"powod": "kontrola", "uwagi": "ok", "data": "2026-12-30"}}"#
            #expect(
                try await !Self.acceptsJSON(
                    alphabeticalArrayItem,
                    guided: guided,
                    format: request.responseFormat
                )
            )

            // Alphabetical $defs target ("data" before "powod") must be rejected.
            let alphabeticalDef =
                #"{"wywiad": "kaszel", "badanie": {"temperatura": 38, "tetno": 90, "oddech": 24}, "ocena": "stabilny", "zalecenia": [{"lek": "A", "dawka": "10mg", "czas": "5d"}], "wizyta": {"data": "2026-12-30", "powod": "kontrola", "uwagi": "ok"}}"#
            #expect(
                try await !Self.acceptsJSON(
                    alphabeticalDef,
                    guided: guided,
                    format: request.responseFormat
                )
            )
        }

        @Test("Unrelated schema keys in metadata do not hijack response schema extraction and bad JSON returns 400")
        func decoyMetadataSchemaIgnoredAndMalformedJSONReturnsBadRequest() async throws {
            let decoyBody = """
                {
                  "model": "gemma-4-test",
                  "metadata": {
                    "schema": {
                      "type": "object",
                      "properties": {
                        "apple": {"type": "string"},
                        "mango": {"type": "string"},
                        "zebra": {"type": "string"}
                      }
                    }
                  },
                  "input": "Fill zebra, mango, apple.",
                  "text": {
                    "format": {
                      "type": "json_schema",
                      "name": "order_test",
                      "strict": true,
                      "schema": {
                        "type": "object",
                        "properties": {
                          "zebra": {"type": "string"},
                          "mango": {"type": "string"},
                          "apple": {"type": "string"}
                        },
                        "required": ["zebra", "mango", "apple"],
                        "additionalProperties": false
                      }
                    }
                  }
                }
                """

            let captured = try await Self.captureHTTPRequests(
                uri: "/v1/responses", body: decoyBody
            )
            let request = try #require(captured.first)
            let guided = MLXServerGuidedGeneration()
            #expect(
                try await Self.acceptsJSON(
                    #"{"zebra": "dot", "mango": "gold", "apple": "red"}"#,
                    guided: guided,
                    format: request.responseFormat
                )
            )
            #expect(
                try await !Self.acceptsJSON(
                    #"{"apple": "red", "mango": "gold", "zebra": "dot"}"#,
                    guided: guided,
                    format: request.responseFormat
                )
            )

            // Malformed JSON must still return 400 Bad Request, never 500 Internal Server Error.
            let box = CapturedRequestBox()
            let service = MLXOpenAIService(
                engine: CapturingStubEngine(captured: box, replyContent: "{}"),
                servedModelName: "gemma-4-test"
            )
            let app = MLXServerApplication.buildApplication(
                service: service, host: "127.0.0.1", port: 8105
            )
            try await app.test(.router) { client in
                try await client.execute(
                    uri: "/v1/responses",
                    method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: #"{"model": "gemma-4-test", "input": "#)
                ) { response in
                    #expect(response.status == .badRequest)
                }
            }
        }

        @Test("Extractor handles BOM, escaped keys, duplicate keys (first-key-wins), Polish UTF-8, boolean schema, and cache compaction")
        func extractorEdgeCasesAndDecodePreservingOrder() throws {
            // 1. UTF-8 BOM + escaped key ("sch\u0065ma") + duplicate key (first-key-wins, matching Swift Foundation.JSONDecoder) + Polish UTF-8
            let bom = Data([0xEF, 0xBB, 0xBF])
            let bodyJSON = """
                {
                  "model": "gemma-4-test",
                  "input": "Notatka",
                  "text": {
                    "format": {
                      "type": "json_schema",
                      "name": "notatka",
                      "sch\\u0065ma": {
                        "type": "object",
                        "properties": {
                          "wywiad": {"type": "string"},
                          "ocena_wstępna": {"type": "string"},
                          "wskazówki": {"type": "string"}
                        },
                        "required": ["wywiad", "ocena_wstępna", "wskazówki"],
                        "additionalProperties": false
                      },
                      "schema": {
                        "type": "object",
                        "properties": { "a": {"type": "string"}, "z": {"type": "string"} }
                      }
                    }
                  }
                }
                """
            let dataWithBOM = bom + Data(bodyJSON.utf8)
            let extracted = try #require(
                JSONSchemaSourceExtractor.extractResponsesTextSchema(from: dataWithBOM)
            )
            #expect(
                extracted
                    == #"{"type":"object","properties":{"wywiad":{"type":"string"},"ocena_wstępna":{"type":"string"},"wskazówki":{"type":"string"}},"required":["wywiad","ocena_wstępna","wskazówki"],"additionalProperties":false}"#
            )

            // Verify Foundation.JSONDecoder and JSONSchemaSourceExtractor agree on the first duplicate key.
            let decodedDuplicate = try OpenAIResponseRequest.decodePreservingSchemaOrder(
                from: Data(bodyJSON.utf8)
            )
            let decodedProps = try #require(
                decodedDuplicate.text?.format?.schema
            )
            if case .object(let root) = decodedProps,
                case .object(let props) = root["properties"]
            {
                #expect(Set(props.keys) == Set(["wywiad", "ocena_wstępna", "wskazówki"]))
            } else {
                Issue.record("Expected decoded schema properties object to match first duplicate key")
            }

            // 2. Pretty-printed vs compact schemas with identical order compact to the exact same cache key.
            let pretty = """
                {
                  "type": "object",
                  "properties": {
                    "zebra": { "type": "string" },
                    "mango": { "type": "string" },
                    "apple": { "type": "string" }
                  }
                }
                """
            let compact =
                #"{"type":"object","properties":{"zebra":{"type":"string"},"mango":{"type":"string"},"apple":{"type":"string"}}}"#
            #expect(JSONSchemaSourceExtractor.compactPreservingKeyOrder(pretty) == compact)

            // 3. Boolean schema (true) and direct decodePreservingSchemaOrder helper
            let boolSchemaBody = """
                {
                  "model": "gemma-4-test",
                  "messages": [{"role": "user", "content": "ok"}],
                  "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                      "name": "any_val",
                      "schema": true
                    }
                  }
                }
                """
            let decodedChat = try OpenAIChatCompletionRequest.decodePreservingSchemaOrder(
                from: Data(boolSchemaBody.utf8)
            )
            #expect(try decodedChat.responseFormat?.jsonSchema?.serializedSchemaJSON() == "true")

            // 4. Direct OpenAIResponseRequest.decodePreservingSchemaOrder preserves raw schema order
            let decodedResp = try OpenAIResponseRequest.decodePreservingSchemaOrder(
                from: Data(bodyJSON.utf8)
            )
            #expect(
                try decodedResp.chatCompletionRequest.responseFormat?.jsonSchema?
                    .serializedSchemaJSON() == extracted
            )
        }
    }
}
