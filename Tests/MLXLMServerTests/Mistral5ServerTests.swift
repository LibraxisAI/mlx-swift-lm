// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMServer

// MARK: - Helpers

private func tinyMistral5ServerConfigJSON(topk: Int = 8, vocabSize: Int = 128) -> Data {
    let json = """
        {
          "dim": 128,
          "hidden_dim": 256,
          "vocab_size": \(vocabSize),
          "n_heads": 2,
          "n_kv_heads": 1,
          "head_dim": 32,
          "n_layers": 6,
          "hybrid_layer_pattern": "M*EM*E",
          "norm_eps": 1e-5,
          "squared_relu_tanh_clamp_scale": 16.0,
          "max_position_embeddings": 4096,
          "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": -20.0}
          },
          "dsa": {
            "topk": \(topk),
            "n_heads": 2,
            "head_dim": 32,
            "norm_eps": 1e-6
          },
          "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_latent_dim": 64,
            "expert_hidden_dim": 128,
            "routed_scale": 3.16,
            "router_bias_space": "score"
          },
          "residual": {
            "wide_residual": {
              "num_residuals": 3,
              "retention": {"max_forget": 0.1}
            }
          }
        }
        """
    return Data(json.utf8)
}

private func makeTinyServerMistral5(topk: Int = 8, seed: UInt64 = 5500) throws -> Mistral5TextModel
{
    let config = try Mistral5TextConfiguration.fromConsolidated(
        paramsData: tinyMistral5ServerConfigJSON(topk: topk))
    MLXRandom.seed(seed)
    let model = Mistral5TextModel(config)
    eval(model.parameters())
    return model
}

private struct Mistral5TestTokenizer: MLXLMCommon.Tokenizer {
    let vocabSize: Int

    init(vocabSize: Int = 128) {
        self.vocabSize = vocabSize
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value) % vocabSize }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { id in
            let scalar = UnicodeScalar(65 + (abs(id) % 26))!
            return String(scalar)
        }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "A" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let rendered = messages.compactMap { $0["content"] as? String }.joined(separator: " ")
        return encode(text: rendered.isEmpty ? "x" : rendered, addSpecialTokens: false)
    }
}

private struct Mistral5TestProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        let messages: [[String: any Sendable]]
        switch input.prompt {
        case .messages(let list): messages = list
        default: messages = DefaultMessageGenerator().generate(from: input)
        }
        let tokens = try Mistral5TestTokenizer().applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private func makeContainerEngine(
    model: Mistral5TextModel,
    enablePrefixCache: Bool = false,
    minPrefixCacheTokens: Int = 8
) -> MLXModelContainerEngine {
    let context = ModelContext(
        configuration: ModelConfiguration(id: "test/mistral5-nano-tiny"),
        model: model,
        processor: Mistral5TestProcessor(),
        tokenizer: Mistral5TestTokenizer())
    return MLXModelContainerEngine(
        modelID: "test/mistral5-nano-tiny",
        model: ModelContainer(context: context),
        modelLimits: MLXModelCardLimits(contextWindow: 4096, maxOutputTokens: 256),
        enablePrefixCache: enablePrefixCache,
        minPrefixCacheTokens: minPrefixCacheTokens)
}

private func collectStreaming(
    format: ReasoningParserFormat,
    chunks: [String]
) -> (content: String, reasoning: String?) {
    var parser = StreamingReasoningParser(format: format)
    var allContent: [String] = []
    var allReasoning: [String] = []
    for chunk in chunks {
        for r in parser.parse(chunk) {
            if !r.content.isEmpty { allContent.append(r.content) }
            if let reasoning = r.reasoningContent, !reasoning.isEmpty {
                allReasoning.append(reasoning)
            }
        }
    }
    for r in parser.finish() {
        if !r.content.isEmpty { allContent.append(r.content) }
        if let reasoning = r.reasoningContent, !reasoning.isEmpty {
            allReasoning.append(reasoning)
        }
    }
    return (
        allContent.joined(),
        allReasoning.isEmpty ? nil : allReasoning.joined()
    )
}

private func collectCompletion(
    engine: any MLXServerEngine,
    prompt: String,
    maxTokens: Int
) async throws -> (text: String, info: ServerGenerationInfo) {
    let request = OpenAIChatCompletionRequest(
        model: "test/mistral5-nano-tiny",
        messages: [.init(role: .user, content: .text(prompt))],
        temperature: 0,
        maxTokens: maxTokens)
    let stream = try await engine.streamChatCompletion(request: request)
    var text = ""
    var info: ServerGenerationInfo?
    for try await event in stream {
        switch event {
        case .content(let piece):
            text += piece
        case .parsed(let parsed):
            text += parsed.content
        case .info(let value):
            info = value
        default:
            break
        }
    }
    return (text, try #require(info))
}

// MARK: - Tests

@Suite("Mistral 5 Server Wiring & [THINK] Parser")
struct Mistral5ServerTests {

    @Test(
        "§2.1 MLXCBv2ServerEngine enables batching for Mistral5TextModel and serves concurrent streams"
    )
    func cbv2ServerEngineConcurrentCompletions() async throws {
        let model = try makeTinyServerMistral5(topk: 8, seed: 6101)
        let fallback = makeContainerEngine(model: model)
        let engine = try await MLXCBv2ServerEngine(
            fallback: fallback,
            maxConcurrency: 4,
            kvCacheMB: 32,
            enablePrefixCache: false)
        #expect(engine.usesBatching == true)

        let results = try await withThrowingTaskGroup(
            of: (String, ServerGenerationInfo).self
        ) { group in
            for i in 0 ..< 3 {
                group.addTask {
                    try await collectCompletion(
                        engine: engine,
                        prompt: String(repeating: Character(UnicodeScalar(97 + i)!), count: 12),
                        maxTokens: 6)
                }
            }
            var collected: [(String, ServerGenerationInfo)] = []
            for try await item in group {
                collected.append(item)
            }
            return collected
        }
        #expect(results.count == 3)
        for (_, info) in results {
            #expect(info.completionTokens == 6)
        }
    }

    @Test(
        "§2.2 ReasoningParser(format: .mistral5) handles standard, unclosed, orphan, and [TOOL_CALLS] cases"
    )
    func nonStreamingMistral5ReasoningParser() {
        let parser = ReasoningParser(format: .mistral5)

        let standard = parser.parse("[THINK]plan[/THINK]answer")
        #expect(standard.reasoningContent == "plan")
        #expect(standard.content == "answer")

        let unclosed = parser.parse("[THINK]cut off")
        #expect(unclosed.reasoningContent == "cut off")
        #expect(unclosed.content == "")

        let implicitTool = parser.parse("[THINK]plan[TOOL_CALLS][{\"name\":\"f\"}]")
        #expect(implicitTool.reasoningContent == "plan")
        #expect(implicitTool.content == "[TOOL_CALLS][{\"name\":\"f\"}]")

        let orphaned = parser.parse("primed[/THINK]answer")
        #expect(orphaned.reasoningContent == "primed")
        #expect(orphaned.content == "answer")

        let orphanThenOpen = parser.parse("primed[/THINK]a[THINK]b[/THINK]c")
        #expect(orphanThenOpen.reasoningContent == "primed\nb")
        #expect(orphanThenOpen.content == "ac")

        let bareTool = parser.parse("plain text [TOOL_CALLS][{\"name\":\"f\"}]")
        #expect(bareTool.reasoningContent == nil)
        #expect(bareTool.content == "plain text [TOOL_CALLS][{\"name\":\"f\"}]")

        let orphanAfterTool = parser.parse("plain text [TOOL_CALLS]args [/THINK]")
        #expect(orphanAfterTool.reasoningContent == nil)
        #expect(orphanAfterTool.content == "plain text [TOOL_CALLS]args [/THINK]")
    }

    @Test(
        "§2.3 StreamingReasoningParser(format: .mistral5) matches non-streaming across 1-byte and awkward splits"
    )
    func streamingMistral5ReasoningParser() {
        let cases:
            [(name: String, input: String, awkward: [String], reasoning: String?, content: String)] =
                [
                    (
                        "standard",
                        "[THINK]plan[/THINK]answer",
                        ["[TH", "INK]", "pl", "an", "[/TH", "INK]", "ans", "wer"],
                        "plan",
                        "answer"
                    ),
                    (
                        "unclosed",
                        "[THINK]cut off",
                        ["[TH", "INK]", "cut ", "off"],
                        "cut off",
                        ""
                    ),
                    (
                        "implicit_tool",
                        "[THINK]plan[TOOL_CALLS][{\"name\":\"f\"}]",
                        ["[TH", "INK]", "plan", "[TOOL_", "CALLS]", "[{\"name\":\"f\"}]"],
                        "plan",
                        "[TOOL_CALLS][{\"name\":\"f\"}]"
                    ),
                    (
                        "orphaned",
                        "primed[/THINK]answer",
                        ["pri", "med", "[/TH", "INK]", "answer"],
                        "primed",
                        "answer"
                    ),
                    (
                        "orphan_then_open",
                        "primed[/THINK]a[THINK]b[/THINK]c",
                        ["primed", "[/TH", "INK]", "a", "[TH", "INK]", "b", "[/TH", "INK]", "c"],
                        "primedb",
                        "ac"
                    ),
                    (
                        "bare_tool",
                        "plain text [TOOL_CALLS][{\"name\":\"f\"}]",
                        ["plain text ", "[TOOL_", "CALLS]", "[{\"name\":\"f\"}]"],
                        nil,
                        "plain text [TOOL_CALLS][{\"name\":\"f\"}]"
                    ),
                    (
                        "orphan_after_tool",
                        "plain text [TOOL_CALLS]args [/THINK]",
                        ["plain text ", "[TOOL_", "CALLS]", "args ", "[/TH", "INK]"],
                        nil,
                        "plain text [TOOL_CALLS]args [/THINK]"
                    ),
                ]

        for testCase in cases {
            let oneByteChunks = testCase.input.map(String.init)
            let byOne = collectStreaming(format: .mistral5, chunks: oneByteChunks)
            #expect(
                byOne.reasoning == testCase.reasoning,
                "1-byte reasoning mismatch for \(testCase.name)")
            #expect(
                byOne.content == testCase.content, "1-byte content mismatch for \(testCase.name)")

            let awkwardResult = collectStreaming(format: .mistral5, chunks: testCase.awkward)
            #expect(
                awkwardResult.reasoning == testCase.reasoning,
                "awkward reasoning mismatch for \(testCase.name)")
            #expect(
                awkwardResult.content == testCase.content,
                "awkward content mismatch for \(testCase.name)")
        }
    }

    @Test("§2.4 taggedReasoningConfig returns matching config or mistral5Reasoning fallback")
    func taggedReasoningConfigMistral5() {
        var defaultConfig = ModelConfiguration(id: "test/mistral5-nil")
        defaultConfig.reasoningConfig = nil
        let resolvedDefault = MLXModelContainerEngine.taggedReasoningConfig(
            for: .mistral5, configuration: defaultConfig)
        #expect(resolvedDefault == ReasoningParserFormat.mistral5Reasoning)
        #expect(resolvedDefault?.startDelimiter == "[THINK]")
        #expect(resolvedDefault?.endDelimiter == "[/THINK]")
        #expect(resolvedDefault?.implicitEndDelimiters == ["[TOOL_CALLS]"])

        let customMatching = ReasoningConfig(
            startDelimiter: "[THINK]",
            endDelimiter: "[/THINK]",
            promptStrategy: .alwaysOn,
            isSpecialToken: true,
            implicitEndDelimiters: ["[TOOL_CALLS]"])
        var matchingConfig = ModelConfiguration(id: "test/mistral5-match")
        matchingConfig.reasoningConfig = customMatching
        #expect(
            MLXModelContainerEngine.taggedReasoningConfig(
                for: .mistral5, configuration: matchingConfig) == customMatching)

        var mismatchedConfig = ModelConfiguration(id: "test/mistral5-mismatch")
        mismatchedConfig.reasoningConfig = ReasoningConfig(
            startDelimiter: "<think>",
            endDelimiter: "</think>",
            promptStrategy: .alwaysOn,
            isSpecialToken: true)
        #expect(
            MLXModelContainerEngine.taggedReasoningConfig(
                for: .mistral5, configuration: mismatchedConfig)
                == ReasoningParserFormat.mistral5Reasoning)
    }

    @Test("§2.5 Multi-chunk prefill tail regression completes cleanly for tail > 0 and tail == 1")
    func multiChunkPrefillTailRegression() async throws {
        let model = try makeTinyServerMistral5(topk: 8, seed: 6105)

        // Direct chunked prepare exercising stepSize = 8 on lengths 20 (tail > 0) and 17 (tail == 1).
        for length in [20, 17] {
            let cache = try model.newCache(parameters: nil)
            let tokens = MLXArray((0 ..< length).map { Int32($0 % 128) })
            let result = try model.prepare(
                LMInput(tokens: tokens),
                cache: cache,
                state: nil,
                prefill: PrefillParameters(stepSize: 8))
            if case .tokens(let remaining) = result {
                let batch = remaining.tokens.ndim == 1 ? remaining[.newAxis, 0...] : remaining
                let totalRemaining = batch.tokens.dim(-1)
                var activeState: LMOutput.State? = nil
                let chunked = try PrefillParameters(stepSize: 8).forEachChunk(
                    total: totalRemaining, reserving: 1
                ) { range in
                    let out = model(batch[0..., range], cache: cache, state: activeState)
                    activeState = out.state
                    eval(cache)
                }
                let tail = chunked > 0 ? batch[0..., chunked...] : batch
                let out = model(tail, cache: cache, state: activeState)
                eval(out.logits)
                #expect(out.logits.shape.last == 128)
            }
        }

        // End-to-end container prefix-cache checkpoint prefill exceeding default 512-token chunk.
        let containerEngine = makeContainerEngine(
            model: model, enablePrefixCache: true, minPrefixCacheTokens: 8)
        for systemLen in [525, 513] {
            let request = OpenAIChatCompletionRequest(
                model: "test/mistral5-nano-tiny",
                messages: [
                    .init(role: .system, content: .text(String(repeating: "S", count: systemLen))),
                    .init(role: .user, content: .text("hi")),
                ],
                temperature: 0,
                maxTokens: 2)
            let stream = try await containerEngine.streamChatCompletion(request: request)
            var sawInfo = false
            for try await event in stream {
                if case .info(let info) = event {
                    #expect(info.completionTokens == 2)
                    sawInfo = true
                }
            }
            #expect(sawInfo)
        }
    }

    @Test(
        "§2.6 Sparse L > topk works on both standalone MLXModelContainerEngine and CBv2 multi-stream"
    )
    func sparseAboveTopKStandaloneAndCBv2() async throws {
        let model = try makeTinyServerMistral5(topk: 8, seed: 6106)
        let promptText = String(repeating: "P", count: 24)  // L = 24 > topk = 8
        let decodeTokens = 10  // Reaches total length 34 > 32

        let standalone = makeContainerEngine(model: model, enablePrefixCache: false)
        let (_, standaloneInfo) = try await collectCompletion(
            engine: standalone, prompt: promptText, maxTokens: decodeTokens)
        #expect(standaloneInfo.promptTokens == 24)
        #expect(standaloneInfo.completionTokens == decodeTokens)

        let cbv2 = try await MLXCBv2ServerEngine(
            fallback: makeContainerEngine(model: model, enablePrefixCache: false),
            maxConcurrency: 2,
            kvCacheMB: 32,
            enablePrefixCache: false)
        #expect(cbv2.usesBatching == true)

        let cbv2Results = try await withThrowingTaskGroup(
            of: (String, ServerGenerationInfo).self
        ) { group in
            for ch in ["Q", "R"] {
                group.addTask {
                    try await collectCompletion(
                        engine: cbv2,
                        prompt: String(repeating: ch, count: 24),
                        maxTokens: decodeTokens)
                }
            }
            var items: [(String, ServerGenerationInfo)] = []
            for try await item in group {
                items.append(item)
            }
            return items
        }
        #expect(cbv2Results.count == 2)
        for (_, info) in cbv2Results {
            #expect(info.promptTokens == 24)
            #expect(info.completionTokens == decodeTokens)
        }
    }
}
