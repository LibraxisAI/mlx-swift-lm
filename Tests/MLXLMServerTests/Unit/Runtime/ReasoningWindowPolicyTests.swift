// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import CryptoKit
import Foundation
import Hummingbird
import HummingbirdTesting
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite("ReasoningWindowPolicyAndSurface")
    struct ReasoningWindowPolicyTests {

        // MARK: - Policy Tier, Reserve, Feasibility & Downgrade Tests

        @Test func tierDefaultsEnvOverridesAndKillSwitch() {
            #expect(ReasoningWindowPolicy.isEnabled(environment: [:]))
            #expect(
                !ReasoningWindowPolicy.isEnabled(environment: ["MLX_SERVER_REASONING_WINDOW": "0"]))
            #expect(
                !ReasoningWindowPolicy.isEnabled(environment: [
                    "MLX_SERVER_REASONING_WINDOW": "false"
                ]))
            #expect(
                !ReasoningWindowPolicy.isEnabled(environment: ["MLX_SERVER_REASONING_WINDOW": "off"]
                ))

            #expect(ReasoningWindowPolicy.tierTokens(effort: "minimal", environment: [:]) == 1024)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "low", environment: [:]) == 2048)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "medium", environment: [:]) == 8192)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "high", environment: [:]) == 32768)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "xhigh", environment: [:]) == 65536)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "max", environment: [:]) == 65536)
            #expect(ReasoningWindowPolicy.tierTokens(effort: "none", environment: [:]) == nil)

            let customEnv = [
                "MLX_SERVER_REASONING_WINDOW_MEDIUM": "12000",
                "MLX_SERVER_REASONING_WINDOW_GRACE": "32",
                "MLX_SERVER_REASONING_MIN_OUTPUT_TOKENS": "256",
            ]
            #expect(
                ReasoningWindowPolicy.tierTokens(effort: "medium", environment: customEnv) == 12000)
            #expect(
                ReasoningWindowPolicy.graceTokens(maxTokens: 16384, environment: customEnv) == 32)
            #expect(ReasoningWindowPolicy.graceTokens(maxTokens: 256, environment: customEnv) == 16)
            #expect(
                ReasoningWindowPolicy.minOutputTokensForReasoning(environment: customEnv) == 256)
        }

        @Test func explicitSmallMaxTokensAndMaxCompletionTokensDowngradeEffortToNone() throws {
            let smallMaxTokens = OpenAIChatCompletionRequest(
                model: "qwen4",
                messages: [.init(role: .user, content: .text("hi"))],
                reasoning: .init(effort: "high"),
                maxTokens: 64)
            #expect(
                try MLXModelContainerEngine.effectiveReasoningEffort(
                    for: smallMaxTokens, environment: [:]) == "none")
            let ctx = try #require(
                try MLXModelContainerEngine.chatTemplateContext(
                    for: smallMaxTokens, environment: [:]))
            let enableThinking = ctx["enable_thinking"] as? Bool
            let reasoningEffort = ctx["reasoning_effort"] as? String
            #expect(enableThinking == false)
            #expect(reasoningEffort == "none")

            // Kill switch restores base behavior on small explicit caps.
            #expect(
                try MLXModelContainerEngine.effectiveReasoningEffort(
                    for: smallMaxTokens, environment: ["MLX_SERVER_REASONING_WINDOW": "0"])
                    == "high")

            // max_completion_tokens alias also decodes into maxTokens and triggers downgrade.
            let decoded = try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self,
                from: Data(
                    #"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"medium"},"max_completion_tokens":96}"#
                        .utf8))
            #expect(decoded.maxTokens == 96)
            #expect(
                try MLXModelContainerEngine.effectiveReasoningEffort(
                    for: decoded, environment: [:]) == "none")

            // Omitted maxTokens or >= 128 preserves effort.
            let largeCap = OpenAIChatCompletionRequest(
                model: "qwen4",
                messages: [.init(role: .user, content: .text("hi"))],
                reasoning: .init(effort: "high"),
                maxTokens: 128)
            #expect(
                try MLXModelContainerEngine.effectiveReasoningEffort(
                    for: largeCap, environment: [:]) == "high")

            let omittedCap = OpenAIChatCompletionRequest(
                model: "qwen4",
                messages: [.init(role: .user, content: .text("hi"))],
                reasoning: .init(effort: "high"),
                maxTokens: nil)
            #expect(
                try MLXModelContainerEngine.effectiveReasoningEffort(
                    for: omittedCap, environment: [:]) == "high")
        }

        @Test func familyResolutionPrecedenceAndCompilationAcrossAllFourFamilies() throws {
            let qwen4Stub = Qwen4PolicyStub()
            #expect(
                ReasoningWindowPolicy.family(
                    model: qwen4Stub, configuration: .init(id: "local"), reasoningParser: .gemma4)
                    == .qwenTagged)

            let generic = StubLanguageModel()
            #expect(
                ReasoningWindowPolicy.family(
                    model: generic, configuration: .init(id: "local"), reasoningParser: .gemma4)
                    == .gemma4)
            #expect(
                ReasoningWindowPolicy.family(
                    model: generic, configuration: .init(id: "local"), reasoningParser: .harmony)
                    == .harmony)
            #expect(
                ReasoningWindowPolicy.family(
                    model: generic, configuration: .init(id: "local"), reasoningParser: .qwen3)
                    == .qwenTagged)

            var qwen3Config = ModelConfiguration(id: "qwen3")
            qwen3Config.reasoningConfig = QwenReasoningProtocol.qwen3
            #expect(
                ReasoningWindowPolicy.family(
                    model: generic, configuration: qwen3Config, reasoningParser: nil) == .qwen3)

            // Special-token-first compilation succeeds for all 4 families on full vocab.
            let tokenizer = FamilyMarkerTokenizer()
            for family in [
                ReasoningWindowFamily.qwen3, .qwenTagged, .gemma4, .harmony,
            ] {
                let win = try #require(
                    ReasoningWindowPolicy.window(
                        effort: "medium",
                        family: family,
                        tokenizer: tokenizer,
                        promptTokens: [],
                        maxTokens: 16384,
                        stopTokens: [999],
                        environment: [:]))
                #expect(win.softWindowTokens == 8192)
                #expect(!win.finisherTokens.isEmpty)
                #expect(!win.finisherTokens.contains(999))
            }

            // Harmony finisher must contain atomic special tokens <|end|>, <|start|>, <|channel|>, <|message|>.
            let harmonyWin = try #require(
                ReasoningWindowPolicy.window(
                    effort: "low", family: .harmony, tokenizer: tokenizer,
                    promptTokens: [201, 210, 202], maxTokens: 4096, stopTokens: [],
                    environment: [:]))
            #expect(harmonyWin.startsInsideThought)
            #expect(harmonyWin.finisherTokens.contains(203))  // <|end|>
            #expect(harmonyWin.finisherTokens.contains(200))  // <|start|>
            #expect(harmonyWin.finisherTokens.contains(201))  // <|channel|>
            #expect(harmonyWin.finisherTokens.contains(202))  // <|message|>

            // Stop-token intersection disables window non-fatally.
            let blockedByStop = ReasoningWindowPolicy.window(
                effort: "low", family: .qwenTagged, tokenizer: tokenizer,
                promptTokens: [], maxTokens: 4096, stopTokens: [101], environment: [:])
            #expect(blockedByStop == nil)

            // Missing atomic special marker disables window non-fatally.
            let missingMarker = ReasoningWindowPolicy.window(
                effort: "low", family: .gemma4,
                tokenizer: FamilyMarkerTokenizer(omitSpecial: "<channel|>"),
                promptTokens: [], maxTokens: 4096, stopTokens: [], environment: [:])
            #expect(missingMarker == nil)

            // Feasibility tightening shrinks grace first, then softWindow, or disables if finisher cannot fit.
            let tight = try #require(
                ReasoningWindowPolicy.window(
                    effort: "high", family: .qwenTagged, tokenizer: tokenizer,
                    promptTokens: [], maxTokens: 40, stopTokens: [], environment: [:]))
            let overhead =
                tight.finisherTokens.count + CBv2ReasoningWindow.unicodeCompletionTokens + 2
            #expect(tight.softWindowTokens + tight.graceTokens + overhead <= 40)

            let impossible = ReasoningWindowPolicy.window(
                effort: "high", family: .qwenTagged, tokenizer: tokenizer,
                promptTokens: [], maxTokens: 5, stopTokens: [], environment: [:])
            #expect(impossible == nil)
        }

        @Test func cutClassifierDistinguishesUTF8IncompleteSentenceEndAndSafe() {
            let tokenizer = CutClassifierTokenizer()
            #expect(ReasoningWindowPolicy.classify([1], tokenizer: tokenizer) == .incomplete)
            #expect(ReasoningWindowPolicy.classify([2], tokenizer: tokenizer) == .sentenceEnd)
            #expect(ReasoningWindowPolicy.classify([3], tokenizer: tokenizer) == .sentenceEnd)
            #expect(ReasoningWindowPolicy.classify([4], tokenizer: tokenizer) == .safe)
        }

        // MARK: - Wire, HTTP Headers & ServerMetrics Tests

        @Test func wirePayloadsStayByteIdenticalWhenInactiveAndEmitFlagWhenTriggered() async throws
        {
            // Inactive path: NO reasoning_finisher_triggered, NO completion_tokens_details,
            // NO reasoning_window_tokens in JSON, NO X-Libraxis-Reasoning-Finisher header.
            let inactiveEngine = FinisherFixtureEngine(
                finisherTriggered: false, windowTokens: 8192, stopReason: "stop")
            let inactiveApp = MLXServerApplication.buildApplication(
                service: .init(engine: inactiveEngine), host: "127.0.0.1", port: 0)

            try await inactiveApp.test(.router) { client in
                try await client.execute(
                    uri: "/v1/responses", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: #"{"model":"fixture","input":"hello"}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(!body.contains("reasoning_finisher_triggered"))
                    #expect(!body.contains("reasoning_window_tokens"))
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Finisher")!]
                            == nil)
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Window")!]
                            == "8192")
                }

                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(
                        string:
                            #"{"model":"fixture","messages":[{"role":"user","content":"hello"}]}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(!body.contains("completion_tokens_details"))
                    #expect(!body.contains("reasoning_finisher_triggered"))
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Finisher")!]
                            == nil)
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Window")!]
                            == "8192")
                }
            }

            // Active path: triggered == true across Responses JSON/SSE (completed & incomplete),
            // Chat JSON/SSE (include_usage), headers, and ServerMetrics.
            let metrics = ServerMetrics()
            let triggeredEngine = FinisherFixtureEngine(
                finisherTriggered: true, windowTokens: 2048, stopReason: "stop")
            let triggeredApp = MLXServerApplication.buildApplication(
                service: .init(engine: triggeredEngine, metrics: metrics),
                host: "127.0.0.1", port: 0)

            try await triggeredApp.test(.router) { client in
                // 1. Non-streaming Responses
                try await client.execute(
                    uri: "/v1/responses", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: #"{"model":"fixture","input":"hello"}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(body.contains(#""reasoning_finisher_triggered":true"#))
                    #expect(!body.contains("reasoning_window_tokens"))
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Finisher")!]
                            == "triggered")
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Window")!]
                            == "2048")
                }

                // 2. Streaming Responses (response.completed)
                try await client.execute(
                    uri: "/v1/responses", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: #"{"model":"fixture","input":"hello","stream":true}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(body.contains("event: response.completed"))
                    #expect(body.contains(#""reasoning_finisher_triggered":true"#))
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Finisher")!]
                            == nil)
                }

                // 3. Non-streaming Chat
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(
                        string:
                            #"{"model":"fixture","messages":[{"role":"user","content":"hello"}]}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(body.contains(#""completion_tokens_details""#))
                    #expect(body.contains(#""reasoning_finisher_triggered":true"#))
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Finisher")!]
                            == "triggered")
                    #expect(
                        res.headers[HTTPFields.Element.Name("X-Libraxis-Reasoning-Window")!]
                            == "2048")
                }

                // 4. Streaming Chat with include_usage=true
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(
                        string:
                            #"{"model":"fixture","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hello"}]}"#
                    )
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(body.contains(#""reasoning_finisher_triggered":true"#))
                }
            }

            let snapshot = await metrics.snapshot()
            #expect(snapshot.reasoningFinisherTriggeredTotal == 4)
            let prom = await metrics.prometheusText()
            #expect(prom.contains("mlx_server_reasoning_finisher_triggered_total 4"))

            // 5. Streaming Responses response.incomplete ALSO carries reasoning_finisher_triggered: true.
            let incompleteEngine = FinisherFixtureEngine(
                finisherTriggered: true, windowTokens: 2048, stopReason: "length")
            let incompleteApp = MLXServerApplication.buildApplication(
                service: .init(engine: incompleteEngine), host: "127.0.0.1", port: 0)
            try await incompleteApp.test(.router) { client in
                try await client.execute(
                    uri: "/v1/responses", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: #"{"model":"fixture","input":"hello","stream":true}"#)
                ) { res in
                    #expect(res.status == .ok)
                    let body = String(buffer: res.body)
                    #expect(body.contains("event: response.incomplete"))
                    #expect(body.contains(#""reasoning_finisher_triggered":true"#))
                }
            }
        }

        // MARK: - --chat-template CLI, Loader & Decorator Tests

        @Test func chatTemplateCLIParsingAndPrecedence() throws {
            guard
                case .run(let fromEnv) = try MLXServerCLI.parse(
                    arguments: ["mlx-server"],
                    environment: ["MLX_SERVER_CHAT_TEMPLATE": "/tmp/env.jinja"])
            else {
                Issue.record("Expected .run")
                return
            }
            #expect(fromEnv.chatTemplatePath == "/tmp/env.jinja")

            guard
                case .run(let cliWins) = try MLXServerCLI.parse(
                    arguments: ["mlx-server", "--chat-template", "/tmp/cli.jinja"],
                    environment: ["MLX_SERVER_CHAT_TEMPLATE": "/tmp/env.jinja"])
            else {
                Issue.record("Expected .run")
                return
            }
            #expect(cliWins.chatTemplatePath == "/tmp/cli.jinja")

            guard
                case .run(let equalsForm) = try MLXServerCLI.parse(
                    arguments: ["mlx-server", "--chat-template=/tmp/eq.jinja"], environment: [:])
            else {
                Issue.record("Expected .run")
                return
            }
            #expect(equalsForm.chatTemplatePath == "/tmp/eq.jinja")

            guard
                case .run(let blankEnv) = try MLXServerCLI.parse(
                    arguments: ["mlx-server"], environment: ["MLX_SERVER_CHAT_TEMPLATE": "   "])
            else {
                Issue.record("Expected .run")
                return
            }
            #expect(blankEnv.chatTemplatePath == nil)
            #expect(MLXServerCLI.help.contains("--chat-template"))
            #expect(MLXServerCLI.help.contains("MLX_SERVER_CHAT_TEMPLATE"))
        }

        @Test func loadChatTemplateOverrideFailsClosedAndFingerprintsValidFile() throws {
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("mlx-chat-template-test-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmp) }

            // Missing file
            #expect(throws: MLXServerCLIError.self) {
                _ = try MLXServer.loadChatTemplateOverride(
                    path: tmp.appendingPathComponent("missing.jinja").path)
            }
            // Directory
            #expect(throws: MLXServerCLIError.self) {
                _ = try MLXServer.loadChatTemplateOverride(path: tmp.path)
            }
            // Whitespace-only file
            let blankURL = tmp.appendingPathComponent("blank.jinja")
            try Data("  \n\t ".utf8).write(to: blankURL)
            #expect(throws: MLXServerCLIError.self) {
                _ = try MLXServer.loadChatTemplateOverride(path: blankURL.path)
            }
            // Invalid UTF-8
            let badUTF8URL = tmp.appendingPathComponent("bad.jinja")
            try Data([0xFF, 0xFE, 0x80]).write(to: badUTF8URL)
            #expect(throws: MLXServerCLIError.self) {
                _ = try MLXServer.loadChatTemplateOverride(path: badUTF8URL.path)
            }
            // Valid UTF-8
            let content = "{% for m in messages %}{{ m.content }}{% endfor %}"
            let validURL = tmp.appendingPathComponent("valid.jinja")
            try Data(content.utf8).write(to: validURL)
            let loaded = try MLXServer.loadChatTemplateOverride(path: validURL.path)
            let expectedHash = SHA256.hash(data: Data(content.utf8)).prefix(8)
                .map { String(format: "%02x", $0) }.joined()
            #expect(loaded.template == content)
            #expect(loaded.resolvedPath == validURL.standardizedFileURL.path)
            #expect(loaded.sha256Prefix == expectedHash)
        }

        @Test func chatTemplateOverrideTokenizerForwardsStreamingDetokenizerAndOverridesDefault()
            async throws
        {
            let base = TrackingChatTokenizer()
            let loader = ChatTemplateOverridingTokenizerLoader(
                base: StaticTokenizerLoader(tokenizer: base),
                chatTemplate: "OVERRIDE_TEMPLATE")
            let wrapped = try await loader.load(from: URL(fileURLWithPath: "/tmp"))

            // Default applyChatTemplate injects OVERRIDE_TEMPLATE.
            let defaultIDs = try wrapped.applyChatTemplate(
                messages: [["role": "user", "content": "hi"]],
                tools: nil,
                additionalContext: ["enable_thinking": true])
            #expect(defaultIDs == [777])
            #expect(base.lastChatTemplate == "OVERRIDE_TEMPLATE")

            // Explicit chatTemplate passes through untouched.
            let explicitIDs = try wrapped.applyChatTemplate(
                messages: [["role": "user", "content": "hi"]],
                chatTemplate: "CALLER_TEMPLATE",
                tools: nil,
                additionalContext: nil)
            #expect(explicitIDs == [777])
            #expect(base.lastChatTemplate == "CALLER_TEMPLATE")

            // makeStreamingDetokenizer() MUST forward to base (NOT NaiveStreamingDetokenizer).
            var detok = wrapped.makeStreamingDetokenizer()
            detok.append(token: 42)
            #expect(detok.next() == "SENTINEL:42")
        }

        // MARK: - Local Test Doubles

        private final class Qwen4PolicyStub: Module, LanguageModel, Qwen4ExpMTPTargeting {
            var qwen4ExpTextTarget: Qwen4ExpTextModel {
                fatalError("Policy must not access model tensors")
            }
            func prepare(
                _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
                prefill: PrefillParameters
            ) throws -> PrepareResult { throw StubModelError() }
            func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
        }

        private struct FamilyMarkerTokenizer: MLXLMCommon.Tokenizer {
            var omitSpecial: String? = nil

            private var specials: [String: Int] {
                var table: [String: Int] = [
                    "<think>": 100,
                    "</think>": 101,
                    "<tool_call>": 102,
                    "<|channel>": 150,
                    "<channel|>": 151,
                    "<|tool_call>": 152,
                    "<|start|>": 200,
                    "<|channel|>": 201,
                    "<|message|>": 202,
                    "<|end|>": 203,
                ]
                if let omitSpecial { table.removeValue(forKey: omitSpecial) }
                return table
            }

            private var reverseSpecials: [Int: String] {
                Dictionary(uniqueKeysWithValues: specials.map { ($0.value, $0.key) })
            }

            var bosToken: String? { nil }
            var eosToken: String? { nil }
            var unknownToken: String? { nil }

            func convertTokenToId(_ token: String) -> Int? { specials[token] }
            func convertIdToToken(_ id: Int) -> String? { reverseSpecials[id] }

            func encode(text: String, addSpecialTokens: Bool) -> [Int] {
                if let id = specials[text] { return [id] }
                if text == "analysis" { return [210] }
                if text == "assistant" { return [211] }
                if text == "final" { return [212] }
                guard !text.isEmpty else { return [] }
                return [300 + (abs(text.hashValue) % 50)]
            }

            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                tokenIds.map { id in
                    if let s = reverseSpecials[id] { return skipSpecialTokens ? "" : s }
                    switch id {
                    case 210: return "analysis"
                    case 211: return "assistant"
                    case 212: return "final"
                    default: return "t"
                    }
                }.joined()
            }

            func applyChatTemplate(
                messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        private struct CutClassifierTokenizer: MLXLMCommon.Tokenizer {
            var bosToken: String? { nil }
            var eosToken: String? { nil }
            var unknownToken: String? { nil }
            func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                switch tokenIds.last {
                case 1: return "abc\u{FFFD}"
                case 2: return "done.  "
                case 3: return "完了。\t"
                default: return "midword"
                }
            }
            func convertTokenToId(_ token: String) -> Int? { nil }
            func convertIdToToken(_ id: Int) -> String? { nil }
            func applyChatTemplate(
                messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        private struct FinisherFixtureEngine: MLXServerEngine {
            let finisherTriggered: Bool
            let windowTokens: Int?
            let stopReason: String

            func availableModels() async throws -> [MLXServerModel] { [.init(id: "fixture")] }
            func streamChatCompletion(
                request: OpenAIChatCompletionRequest
            ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
                AsyncThrowingStream { continuation in
                    continuation.yield(.parsed(.init(content: "", reasoningContent: "thought")))
                    continuation.yield(.parsed(.init(content: "answer", reasoningContent: nil)))
                    var info = ServerGenerationInfo(
                        promptTokens: 12,
                        completionTokens: 48,
                        promptTime: 0.01,
                        generationTime: 0.2,
                        stopReason: stopReason,
                        cachedPromptTokens: 0,
                        reasoningTokens: 32)
                    info.reasoningFinisherTriggered = finisherTriggered
                    info.reasoningWindowTokens = windowTokens
                    continuation.yield(.info(info))
                    continuation.finish()
                }
            }
            func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
                .init(tokens: [])
            }
            func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
                .init(text: "")
            }
            func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
                .init(tokens: [])
            }
        }

        private struct SentinelStreamingDetokenizer: MLXLMCommon.StreamingDetokenizer {
            private var pending: String?
            mutating func append(token: Int) { pending = "SENTINEL:\(token)" }
            mutating func next() -> String? {
                defer { pending = nil }
                return pending
            }
        }

        private final class TrackingChatTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
            private let lock = NSLock()
            private var _lastChatTemplate: String?
            var lastChatTemplate: String? { lock.withLock { _lastChatTemplate } }

            var bosToken: String? { nil }
            var eosToken: String? { nil }
            var unknownToken: String? { nil }
            func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1] }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "x" }
            func convertTokenToId(_ token: String) -> Int? { nil }
            func convertIdToToken(_ id: Int) -> String? { nil }
            func makeStreamingDetokenizer() -> any MLXLMCommon.StreamingDetokenizer {
                SentinelStreamingDetokenizer()
            }
            func applyChatTemplate(
                messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] {
                lock.withLock { _lastChatTemplate = "DEFAULT" }
                return [111]
            }
            func applyChatTemplate(
                messages: [[String: any Sendable]], chatTemplate: String
            ) throws -> [Int] {
                lock.withLock { _lastChatTemplate = chatTemplate }
                return [777]
            }
            func applyChatTemplate(
                messages: [[String: any Sendable]], chatTemplate: String,
                tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?
            ) throws -> [Int] {
                lock.withLock { _lastChatTemplate = chatTemplate }
                return [777]
            }
        }

        private struct StaticTokenizerLoader: MLXLMCommon.TokenizerLoader {
            let tokenizer: any MLXLMCommon.Tokenizer
            func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
                tokenizer
            }
        }
    }
}
