// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMServer

@Suite("MLXModelContainerEngine Prefix Cache")
struct MLXModelContainerEnginePrefixCacheTests {

    private func runStream(
        engine: MLXModelContainerEngine,
        messages: [OpenAIChatMessage]
    ) async throws -> ServerGenerationInfo {
        let request = OpenAIChatCompletionRequest(
            model: "scripted-cache",
            messages: messages,
            tools: nil,
            temperature: 0,
            maxTokens: 2
        )
        let stream = try await engine.streamChatCompletion(request: request)
        var infos: [ServerGenerationInfo] = []
        for try await event in stream {
            if case .info(let info) = event {
                infos.append(info)
            }
        }
        return try #require(infos.first)
    }

    @Test func rotatingCacheReusesSystemPrefixAcrossStatelessTurns() async throws {
        // Simulates Gemma-4's hybrid KVCacheSimple + wrapped RotatingKVCache layout.
        let model = PrefixCacheRecordingModel(useRotatingLayer: true, rotatingWindow: 8)
        let engine = MLXModelContainerEngine(
            modelID: "scripted-cache",
            model: ModelContainer(
                context: ModelContext(
                    configuration: ModelConfiguration(id: "test/scripted-cache"),
                    model: model,
                    processor: PrefixCacheTestProcessor(),
                    tokenizer: PrefixCacheTestTokenizer()
                )
            ),
            enablePrefixCache: true,
            minPrefixCacheTokens: 8
        )

        let longSystem = String(repeating: "S", count: 24)

        // Turn 1: cold miss, checkpoints leading system boundary.
        let t1 = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text(longSystem)),
                .init(role: .user, content: .text("hello")),
            ]
        )
        #expect(t1.cachedPromptTokens == nil)
        #expect(t1.promptTokens > 24)

        // Turn 2a: stateless call with same system prompt and DIFFERENT user turn.
        // RotatingKVCache has already wrapped past window=8, yet the system checkpoint hits!
        model.resetPreparedTokenCount()
        let t2a = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text(longSystem)),
                .init(role: .user, content: .text("different")),
            ]
        )
        let cachedT2a = try #require(t2a.cachedPromptTokens)
        #expect(cachedT2a >= 24)
        #expect(cachedT2a < t2a.promptTokens)
        #expect(model.preparedTokenCount == t2a.promptTokens - cachedT2a)
    }

    @Test func multiTurnContinuationReusesLongUserTurnPrefix() async throws {
        let model = PrefixCacheRecordingModel(useRotatingLayer: true, rotatingWindow: 8)
        let engine = MLXModelContainerEngine(
            modelID: "scripted-cache",
            model: ModelContainer(
                context: ModelContext(
                    configuration: ModelConfiguration(id: "test/scripted-cache"),
                    model: model,
                    processor: PrefixCacheTestProcessor(),
                    tokenizer: PrefixCacheTestTokenizer()
                )
            ),
            enablePrefixCache: true,
            minPrefixCacheTokens: 8
        )

        let longUserDoc = String(repeating: "D", count: 32)
        let t1 = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text("sys")),
                .init(role: .user, content: .text(longUserDoc)),
            ]
        )
        #expect(t1.cachedPromptTokens == nil)

        // Turn 2b: follow-up turn extending [system, longUserDoc] with assistant + user2.
        model.resetPreparedTokenCount()
        let t2b = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text("sys")),
                .init(role: .user, content: .text(longUserDoc)),
                .init(role: .assistant, content: .text("ok")),
                .init(role: .user, content: .text("next")),
            ]
        )
        let cachedT2b = try #require(t2b.cachedPromptTokens)
        #expect(cachedT2b >= 35)
        #expect(model.preparedTokenCount == t2b.promptTokens - cachedT2b)
    }

    @Test func disabledPrefixCacheNeverReusesAcrossRequests() async throws {
        let model = PrefixCacheRecordingModel(useRotatingLayer: false, rotatingWindow: 8)
        let engine = MLXModelContainerEngine(
            modelID: "scripted-cache",
            model: ModelContainer(
                context: ModelContext(
                    configuration: ModelConfiguration(id: "test/scripted-cache"),
                    model: model,
                    processor: PrefixCacheTestProcessor(),
                    tokenizer: PrefixCacheTestTokenizer()
                )
            ),
            enablePrefixCache: false,
            minPrefixCacheTokens: 8
        )

        let longSystem = String(repeating: "S", count: 24)
        _ = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text(longSystem)),
                .init(role: .user, content: .text("one")),
            ]
        )
        model.resetPreparedTokenCount()
        let t2 = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text(longSystem)),
                .init(role: .user, content: .text("two")),
            ]
        )
        #expect(t2.cachedPromptTokens == nil)
        #expect(model.preparedTokenCount == t2.promptTokens)
    }

    @Test func rotatingCacheCompactsToWindowBeforeSnapshotSoLongPromptsFitBudget() async throws {
        // Without compactToWindow(), a 64-token prefill into a window=8 rotating layer
        // pins 64 rows instead of 8 (~8x more bytes). Tight maxBytes proves compaction runs.
        let model = PrefixCacheRecordingModel(useRotatingLayer: true, rotatingWindow: 8)
        let engine = MLXModelContainerEngine(
            modelID: "scripted-cache",
            model: ModelContainer(
                context: ModelContext(
                    configuration: ModelConfiguration(id: "test/scripted-cache"),
                    model: model,
                    processor: PrefixCacheTestProcessor(),
                    tokenizer: PrefixCacheTestTokenizer()
                )
            ),
            enablePrefixCache: true,
            // 1 full layer (64..90 rows * 4 * 2 * 2 = ~1400 B) + 1 compacted rotating layer (8 * 4 * 2 * 2 = 128 B) <= 1800 B;
            // uncompacted rotating layer alone would add ~1400 B and exceed 1800 B!
            promptCacheMaxBytes: 1800,
            minPrefixCacheTokens: 8
        )

        let longSystem = String(repeating: "L", count: 64)
        let t1 = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text(longSystem)),
                .init(role: .user, content: .text("first")),
            ]
        )
        #expect(t1.cachedPromptTokens == nil)

        model.resetPreparedTokenCount()
        let t2 = try await runStream(
            engine: engine,
            messages: [
                .init(role: .system, content: .text(longSystem)),
                .init(role: .user, content: .text("second")),
            ]
        )
        let cached = try #require(t2.cachedPromptTokens)
        #expect(cached >= 64)
        #expect(model.preparedTokenCount == t2.promptTokens - cached)
    }
}

// MARK: - Fixtures

private final class PrefixCacheRecordingModel: Module, LanguageModel, @unchecked Sendable {
    private let useRotatingLayer: Bool
    private let rotatingWindow: Int
    private let lock = NSLock()
    private var _preparedTokenCount = 0

    var preparedTokenCount: Int {
        lock.withLock { _preparedTokenCount }
    }

    func resetPreparedTokenCount() {
        lock.withLock { _preparedTokenCount = 0 }
    }

    init(useRotatingLayer: Bool, rotatingWindow: Int) {
        self.useRotatingLayer = useRotatingLayer
        self.rotatingWindow = rotatingWindow
        super.init()
    }

    private func dummyLogits() -> MLXArray {
        var row = [Float](repeating: 0, count: 8)
        row[1] = 10
        return MLXArray(row).reshaped([1, 1, 8])
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        if useRotatingLayer {
            return [KVCacheSimple(), RotatingKVCache(maxSize: rotatingWindow)]
        }
        return [KVCacheSimple()]
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        let length = input.text.tokens.dim(-1)
        lock.withLock { _preparedTokenCount += length }
        let k = MLXArray.zeros([1, 1, length, 4], dtype: .float16)
        let v = MLXArray.zeros([1, 1, length, 4], dtype: .float16)
        for layer in cache {
            _ = layer.update(keys: k, values: v)
        }
        return .logits(LMOutput(logits: dummyLogits()))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let length = max(1, inputs.dim(-1))
        if let cache {
            let k = MLXArray.zeros([1, 1, length, 4], dtype: .float16)
            let v = MLXArray.zeros([1, 1, length, 4], dtype: .float16)
            for layer in cache {
                _ = layer.update(keys: k, values: v)
            }
        }
        return dummyLogits()
    }
}

private struct PrefixCacheTestTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value) }
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { _ in "ok" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { "ok" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        var rendered = ""
        for message in messages {
            let role = message["role"] as? String ?? "user"
            let content = message["content"] as? String ?? ""
            rendered += "<|\(role)|>\(content)<|end|>"
        }
        rendered += "<|assistant|><|thought|>"
        return encode(text: rendered, addSpecialTokens: false)
    }
}

private struct PrefixCacheTestProcessor: UserInputProcessor {
    func prepare(input: UserInput) throws -> LMInput {
        let messages: [[String: any Sendable]]
        switch input.prompt {
        case .messages(let list): messages = list
        default: messages = DefaultMessageGenerator().generate(from: input)
        }
        let tokens = try PrefixCacheTestTokenizer().applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil)
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count]))
    }
}
