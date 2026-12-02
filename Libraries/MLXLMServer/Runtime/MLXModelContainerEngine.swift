// Copyright © 2026 Eigen Labs Inc.

import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

/// Container-backed serving for language and vision-language models.
public struct MLXModelContainerEngine: MLXServerEngine {
    let modelID: String
    let model: ModelContainer
    private let modelType: String?
    let supportsVision: Bool
    let modelDirectory: URL?
    let guided = MLXServerGuidedGeneration()

    public init(
        modelID: String,
        model: ModelContainer,
        modelType: String? = nil,
        defaultToolCallParser: String? = nil,
        supportsVision: Bool = false,
        modelDirectory: URL? = nil
    ) {
        self.modelID = modelID
        self.model = model
        self.modelType = modelType
        self.supportsVision = supportsVision
        self.modelDirectory = modelDirectory
    }

    public func availableModels() async throws -> [MLXServerModel] {
        [.init(id: modelID)]
    }

    public func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        try Self.validateSamplingControls(request)
        let userInput = try prepareUserInput(for: request)
        do {
            try await model.perform { context in
                try (context.model as? any GenericGenerationValidating)?.validateGenericGeneration()
            }
        } catch let error as GenericGenerationError {
            throw MLXModelContainerEngineError.nativeGenerationRequired(error.localizedDescription)
        }

        try await validateToolParserOverride(for: request)
        let input = try await model.prepare(input: userInput)
        if request.messages.contains(where: { $0.content.hasMedia }), input.image == nil {
            throw MLXModelContainerEngineError.mediaUnsupported
        }
        let configuration = await model.configuration
        let tokenizer = await model.tokenizer
        if let constraint = try await guided.constraint(
            for: request.responseFormat, tokenizer: tokenizer, configuration: configuration)
        {
            return MLXServerGuidedGeneration.serialStream(
                model: model, input: input, parameters: request.generationParameters,
                constraint: constraint)
        }
        let taggedReasoning = Self.taggedReasoningConfig(
            for: request.reasoningParser, configuration: configuration)
        let emitter = taggedReasoning.map {
            Self.reasoningEmitter(
                config: $0, tokenizer: tokenizer,
                promptTail: Array(input.text.tokens.asArray(Int.self).suffix(64)))
        }

        // Declared-tool schemas flow into the streaming ToolCallProcessor
        // (the deleted v1 adapter did this via BatchedToolStreamHandler):
        // with schemas present, parsers reject undeclared function names and
        // JSON-looking non-tool output instead of surfacing them as tool
        // calls.
        let stream = try await model.generate(
            input: input, parameters: request.generationParameters,
            tools: request.tools?.map { $0.toolSpec() })

        return AsyncThrowingStream { continuation in
            let task = Task {
                var reasoning = emitter
                for await item in stream {
                    switch item {
                    case .chunk(let text):
                        if let segments = reasoning?.process(text) {
                            for segment in segments { continuation.yield(segment.serverEvent) }
                        } else {
                            continuation.yield(.content(text))
                        }
                    case .toolCall(let toolCall):
                        if let segments = reasoning?.finalize(), let taggedReasoning {
                            for segment in segments { continuation.yield(segment.serverEvent) }
                            reasoning = .init(config: taggedReasoning, primedInside: false)
                        }
                        continuation.yield(.toolCall(toolCall))
                    case .info(let info):
                        if let segments = reasoning?.finalize() {
                            for segment in segments { continuation.yield(segment.serverEvent) }
                        }
                        continuation.yield(.info(.init(info)))
                    case .rejectedToolCall:
                        // The default frame state machine returns failed calls as
                        // `.chunk` text. A rejection comes only from a request that
                        // selects upstream's recovery state machine; the OpenAI wire
                        // has no field for it.
                        continue
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    func prepareUserInput(for request: OpenAIChatCompletionRequest) throws -> sending UserInput {
        let context: [String: any Sendable]? = try Self.reasoningEffort(for: request).map {
            ["enable_thinking": $0 != "none", "reasoning_effort": $0]
        }
        let tools = request.tools?.map { $0.toolSpec() }
        if supportsVision {
            let images = try MLXServerMediaDecoder.imagesByMessage(request.messages)
            let chat = zip(request.messages, images).map { message, images in
                var entry = message.chatMessage()
                entry.images = images
                entry.templateFields = message.templateMessage()
                return entry
            }
            return UserInput(chat: chat, tools: tools, additionalContext: context)
        }
        if request.messages.contains(where: { $0.content.hasMedia }) {
            throw MLXModelContainerEngineError.mediaUnsupported
        }
        if Self.requiresTemplateMessages(request.messages) {
            return UserInput(
                messages: request.messages.map { $0.templateMessage() },
                tools: tools, additionalContext: context)
        }
        return UserInput(
            chat: request.messages.map { $0.chatMessage() },
            tools: tools, additionalContext: context)
    }

    /// True when any message carries a field that `Chat.Message` (role +
    /// text content only) cannot represent — the signal to render through
    /// `templateMessage()` dictionaries instead of the structured chat.
    /// Covers tool-use history (`tool_calls`, `tool_call_id`,
    /// `reasoning_content`) AND the OpenAI `name` field (named participants /
    /// functions): all are dropped on the `chatMessage()` path, so a plain
    /// history that only sets `name` would otherwise be silently collapsed
    /// to role/content before the template renders. Internal (not private)
    /// so the predicate is directly testable.
    static func requiresTemplateMessages(_ messages: [OpenAIChatMessage]) -> Bool {
        messages.contains {
            ($0.toolCalls?.isEmpty == false) || $0.toolCallID != nil
                || $0.reasoningContent != nil || $0.name != nil
        }
    }

    /// This iterator does not own a request-scoped RNG or logit-bias processor.
    /// Reject unsupported controls here, not in the shared wire validator:
    /// native CBv2 engines implement them and must continue to accept them.
    static func validateSamplingControls(_ request: OpenAIChatCompletionRequest) throws {
        if request.seed != nil {
            throw MLXModelContainerEngineError.unsupportedSamplingControl("seed")
        }
        if request.logitBias?.isEmpty == false {
            throw MLXModelContainerEngineError.unsupportedSamplingControl("logit_bias")
        }
    }

    static func validateReasoningControls(_ request: OpenAIChatCompletionRequest) throws {
        _ = try reasoningEffort(for: request)
    }

    static func reasoningEffort(for request: OpenAIChatCompletionRequest) throws -> String? {
        let effort = request.reasoning?.effort?.lowercased()
        if let effort, !["none", "minimal", "low", "medium", "high", "xhigh"].contains(effort) {
            throw MLXModelContainerEngineError.unsupportedReasoningControl(
                "reasoning.effort (expected none, minimal, low, medium, high, or xhigh)")
        }
        if request.reasoning?.enabled != nil {
            throw MLXModelContainerEngineError.unsupportedReasoningControl("reasoning.enabled")
        }
        return effort
    }

    static func taggedReasoningConfig(
        for parser: ReasoningParserFormat?, configuration: ModelConfiguration
    ) -> ReasoningConfig? {
        guard parser == .qwen3 || parser == .deepseekR1,
            let config = configuration.reasoningConfig,
            config.startDelimiter == "<think>", config.endDelimiter == "</think>"
        else { return nil }
        return config
    }

    static func reasoningEmitter(
        config: ReasoningConfig, tokenizer: any MLXLMCommon.Tokenizer, promptTail: [Int]
    ) -> ReasoningEventEmitter {
        let tail = tokenizer.decode(tokenIds: promptTail, skipSpecialTokens: false)
        return ReasoningEventEmitter(
            config: config, primedInside: ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: tail, config: config))
    }

    public func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        let tokenizer = await model.tokenizer
        return .init(
            tokens: tokenizer.encode(
                text: request.prompt,
                addSpecialTokens: request.addSpecialTokens ?? true
            )
        )
    }

    public func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        let tokenizer = await model.tokenizer
        return .init(
            text: tokenizer.decode(
                tokenIds: request.tokens,
                skipSpecialTokens: request.skipSpecialTokens ?? false
            )
        )
    }

    public func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        // Full wire-type translation (role/content plus name,
        // tool_call_id, tool_calls with decoded arguments, and
        // reasoning_content) so `/apply-template` renders tool-use history
        // exactly like the serving path — not a role+content flattening.
        let messages = request.messages.map { $0.templateMessage() }
        let tools = request.tools?.map { $0.toolSpec() }
        let tokens = try await model.perform { context in
            try context.tokenizer.applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: nil
            )
        }
        return .init(tokens: tokens)
    }

    /// Validate a per-request `tool_call_parser` override WITHOUT mutating
    /// shared model state. The format was pinned once at load time
    /// (`MLXServer.run`); `streamChatCompletion` awaits `prepare` and
    /// `generate` separately, so a `model.update` here would let request B's
    /// parser overwrite the shared `ModelContext.configuration` before
    /// request A's stream snapshots it — parsing A's output with B's grammar.
    /// Accept `nil`/`"auto"` (trust the server) and any override that
    /// RESOLVES to the pinned format; reject a conflicting one, exactly as
    /// the deleted v1 batched adapter did (`validateToolCallParserOverride`).
    func validateToolParserOverride(
        for request: OpenAIChatCompletionRequest
    ) async throws {
        // The pinned format MUST mirror what the generation loop actually
        // parses with: `modelConfiguration.toolCallFormat ?? .json`
        // (`generateTask`). An explicit --tool-call-parser was already
        // resolved into the configuration at load (`MLXServer.run`), and
        // the factory's config-data inference fills it otherwise — so a nil
        // format here means the stream parses `.json`, and the validator
        // must pin `.json` too. Deriving a different fallback (e.g. from
        // --model-type) would wrongly reject a per-request override that
        // MATCHES the stream's real behavior.
        let pinned = await model.configuration.toolCallFormat ?? .json
        try Self.validateToolParserOverride(
            requested: request.toolCallParser, pinned: pinned, modelType: modelType)
    }

    /// Pure validator (mirrors the deleted v1 adapter's static helper, kept
    /// testable without a loaded container): accept `nil`/`"auto"` (trust
    /// the server) and any override that RESOLVES to `pinned`; throw on a
    /// resolved-format mismatch. Internal (not private) so tests can drive it.
    static func validateToolParserOverride(
        requested: String?, pinned: ToolCallFormat, modelType: String?
    ) throws {
        guard let requested else { return }
        if requested.lowercased() == "auto" { return }
        let resolved = try ServerToolParser.resolve(
            requested: requested, modelType: modelType)
        if resolved != pinned {
            throw MLXModelContainerEngineError.unsupportedToolCallParser(
                pinned: pinned, requested: resolved)
        }
    }
}

extension ReasoningEventEmitter.Segment {
    var serverEvent: MLXServerGenerationEvent {
        switch self {
        case .response(let text): .parsed(.init(content: text, reasoningContent: nil))
        case .reasoning(let text): .parsed(.init(content: "", reasoningContent: text))
        }
    }
}

public enum MLXServerModelLoader {
    public static func load(
        configuration: ModelConfiguration
    ) async throws -> ModelContainer {
        try await load(configuration: configuration, toolCallParser: nil, modelType: nil).model
    }

    static func load(
        configuration: ModelConfiguration,
        toolCallParser: String?,
        modelType: String?,
        preferCBv2Text: Bool = false
    ) async throws -> (model: ModelContainer, supportsVision: Bool, modelDirectory: URL) {
        var resolved = try await MLXLMCommon.resolve(
            configuration: configuration, from: #hubDownloader(), useLatest: false,
            progressHandler: { _ in })
        let configURL = resolved.modelDirectory.appendingPathComponent("config.json")
        let kind = try JSONDecoder.json5().decode(
            ModelKind.self, from: Data(contentsOf: configURL))
        let normalizedKind = kind.modelType.lowercased()

        let qwenToolTypes: Set<String> = [
            "qwen3_5", "qwen3_5_moe", "qwen3_5_text",
            "qwen3_8", "qwen3_8_moe", "qwen3_8_text",
            "qwen4_exp", "qwen4_exp_text",
        ]
        if let toolCallParser, toolCallParser.lowercased() != "auto" {
            resolved.toolCallFormat = try ServerToolParser.resolve(
                requested: toolCallParser, modelType: modelType ?? kind.modelType)
        } else if resolved.toolCallFormat == nil,
            qwenToolTypes.contains(normalizedKind)
                || modelType.map({ qwenToolTypes.contains($0.lowercased()) }) == true
        {
            resolved.toolCallFormat = .xmlFunction
        }

        let vlmRegistered = await VLMTypeRegistry.shared.contains(kind.modelType)
        let llmRegistered = await LLMTypeRegistry.shared.contains(kind.modelType)
        // For --batch-v2 on Qwen 3.5/3.8 checkpoints, LLMModelFactory exposes the native
        // CBv2 paged+MTP model (Qwen35Model). Qwen4Exp VLM already embeds Qwen4ExpTextModel.
        let preferLLMForCBv2 =
            preferCBv2Text && llmRegistered
            && ["qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe"].contains(normalizedKind)
        let useVLM = vlmRegistered && !preferLLMForCBv2 && (kind.hasVisionConfig || !llmRegistered)
        let tokenizerLoader = #huggingFaceTokenizerLoader()
        if useVLM {
            let context = try await VLMModelFactory.shared._load(
                configuration: resolved, tokenizerLoader: tokenizerLoader)
            return (
                ModelContainer(context: context),
                !resolved.excludedComponents.contains(.vision),
                resolved.modelDirectory
            )
        }
        let context = try await LLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: tokenizerLoader)
        return (ModelContainer(context: context), false, resolved.modelDirectory)
    }

    /// Load a model and return the raw `MLXLMCommon.ModelContext` for
    /// caller-managed inference without the serial-access `ModelContainer`.
    public static func loadContext(
        configuration: ModelConfiguration
    ) async throws -> sending ModelContext {
        try await #huggingFaceLoadModel(configuration: configuration)
    }

    private struct ModelKind: Decodable {
        let modelType: String
        let hasVisionConfig: Bool

        private enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case visionConfig = "vision_config"
        }

        init(from decoder: any Swift.Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try values.decode(String.self, forKey: .modelType)
            if values.contains(.visionConfig) {
                hasVisionConfig = try !values.decodeNil(forKey: .visionConfig)
            } else {
                hasVisionConfig = false
            }
        }
    }
}
