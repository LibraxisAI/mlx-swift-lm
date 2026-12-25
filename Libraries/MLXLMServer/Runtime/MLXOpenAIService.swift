// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Hummingbird
import MLXLMCommon

public enum MLXOpenAIServiceError: Error, LocalizedError, Equatable, HTTPResponseError {
    case responseNotFound(String)
    case generationNotConfigured
    case embeddingsNotConfigured
    case transcriptionsNotConfigured
    case invalidResponseFormatOutput(String)
    case multipleToolCallsNotAllowed
    /// A `response_format` completion that stopped at `max_tokens` before its
    /// answer was complete: a reasoning model can spend the whole budget
    /// thinking. Not a malformed answer; fixed text that names no request
    /// content.
    case responseFormatCutOffByMaxTokens
    /// A model name outside the served model and its aliases (strict alias mode only).
    case modelNotFound(String)

    public var status: HTTPResponse.Status { httpError.status }

    public func response(from request: Request, context: some RequestContext) throws -> Response {
        let error = httpError
        var response = try context.responseEncoder.encode(
            error.body, from: request, context: context)
        response.status = error.status
        return response
    }

    private var httpError: (status: HTTPResponse.Status, body: OpenAIErrorResponse) {
        let status: HTTPResponse.Status
        let code: String
        let message: String
        switch self {
        case .responseNotFound:
            (status, code, message) = (.notFound, "response_not_found", "Response was not found.")
        case .generationNotConfigured:
            (status, code, message) = (
                .notImplemented, "generation_not_configured",
                "Text generation requires a primary model; this server instance was started in whisper-only mode."
            )
        case .modelNotFound(let requested):
            (status, code, message) = (
                .notFound, "model_not_found", "Model '\(requested)' not found"
            )
        case .responseFormatCutOffByMaxTokens:
            (status, code, message) = (
                .unprocessableContent, "response_format_cut_off_by_max_tokens",
                "The structured response was cut off by the output token limit."
            )
        case .invalidResponseFormatOutput:
            (status, code, message) = (
                .unprocessableContent, "invalid_response_format_output",
                "Generated output did not satisfy response_format."
            )
        case .multipleToolCallsNotAllowed:
            (status, code, message) = (
                .unprocessableContent, "multiple_tool_calls_not_allowed",
                "Generated output contained multiple tool calls while parallel_tool_calls was false."
            )
        case .embeddingsNotConfigured:
            (status, code, message) = (
                .notImplemented, "not_configured", "Embeddings are not configured."
            )
        case .transcriptionsNotConfigured:
            (status, code, message) = (
                .notImplemented, "not_configured", "Transcriptions are not configured."
            )
        }
        return (status, .init(message: message, type: "invalid_request_error", code: code))
    }

    public var errorDescription: String? {
        switch self {
        case .responseNotFound(let id):
            return "Response '\(id)' was not found"
        case .generationNotConfigured:
            return
                "Text generation requires a primary model; this server instance was started in whisper-only mode."
        case .modelNotFound(let requested):
            return "Model '\(requested)' not found"
        case .embeddingsNotConfigured:
            return
                "Embeddings require an embedding model engine; this server instance was started without one."
        case .transcriptionsNotConfigured:
            return
                "Transcriptions require a Whisper model; this server instance was started without --whisper-model."
        case .invalidResponseFormatOutput(let message):
            return "Generated output did not satisfy response_format: \(message)"
        case .responseFormatCutOffByMaxTokens:
            return
                "The output was cut off by max_tokens before the structured (response_format) answer was "
                + "complete. Raise max_tokens or lower the reasoning effort, and retry."
        case .multipleToolCallsNotAllowed:
            return
                "Generated output contained multiple tool calls while parallel_tool_calls was false"
        }
    }
}

public struct MLXOpenAIService: Sendable {
    // Fallback creation of this process's local catalog representation, not a
    // claim about a model artifact's training or publication date.
    private static let modelCatalogCreatedAt = Int(Date().timeIntervalSince1970)

    private struct CollectedChatOutput: Sendable {
        var content: String = ""
        var logprobs = ChatLogprobsBuffer()
        var nativeReasoning: String = ""
        var hasNativeChannels = false
        var toolCalls: [OpenAIToolCall] = []
        var usage: OpenAIUsage?
        var reasoningTokens: Int?
        var finishReason = "stop"
        var guardStoppedGeneration = false
    }

    private struct GuardedResponseTerminalEvent: Encodable {
        let type = "response.incomplete"
        let sequence_number: Int
        let response: OpenAIResponse
    }

    private let engine: (any MLXServerEngine)?
    private let embeddingEngine: (any MLXEmbeddingServerEngine)?
    private let whisperEngine: (any MLXWhisperServerEngine)?
    private let responseStore: InMemoryResponseStore
    private let metrics: ServerMetrics
    private let defaultReasoningParser: ReasoningParserFormat?
    private let servedModelName: String?
    private let modelAliases: [String]
    /// Names the generation routes accept when `modelAliases` is non-empty.
    private let acceptedModelIDs: Set<String>
    private let idProvider: @Sendable (String) -> String

    public init(
        engine: (any MLXServerEngine)? = nil,
        embeddingEngine: (any MLXEmbeddingServerEngine)? = nil,
        whisperEngine: (any MLXWhisperServerEngine)? = nil,
        responseStore: InMemoryResponseStore = .init(),
        metrics: ServerMetrics = .init(),
        defaultReasoningParser: ReasoningParserFormat? = nil,
        servedModelName: String? = nil,
        modelAliases: [String] = [],
        canonicalModelID: String? = nil,
        idProvider: @escaping @Sendable (String) -> String = { prefix in
            "\(prefix)_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24))"
        }
    ) {
        self.engine = engine
        self.embeddingEngine = embeddingEngine
        self.whisperEngine = whisperEngine
        self.responseStore = responseStore
        self.metrics = metrics
        self.defaultReasoningParser = defaultReasoningParser
        self.servedModelName = servedModelName
        self.modelAliases = MLXServerCLI.parseModelAliases(modelAliases.joined(separator: ","))
        self.acceptedModelIDs = Set(self.modelAliases)
            .union([canonicalModelID, servedModelName].compactMap { $0 })
        self.idProvider = idProvider
    }

    public func availableModels() async throws -> OpenAIModelListResponse {
        await metrics.recordOtherRequest()
        var models: [MLXServerModel] = []
        if let engine {
            models = try await engine.availableModels()
            if !modelAliases.isEmpty, let primary = models.first {
                models[0].root = primary.id
                let aliasEntries = modelAliases.filter { $0 != primary.id }.map { alias in
                    MLXServerModel(
                        id: alias, created: primary.created, ownedBy: primary.ownedBy,
                        contextLength: primary.contextLength, root: primary.id)
                }
                models.insert(contentsOf: aliasEntries, at: 1)
            }
        }
        if let embeddingEngine {
            models.append(contentsOf: try await embeddingEngine.availableModels())
        }
        if let whisperEngine {
            models.append(contentsOf: try await whisperEngine.availableModels())
        }
        return .init(
            data: models.map { model in
                var listed = model
                if listed.created == nil { listed.created = Self.modelCatalogCreatedAt }
                return listed
            })
    }

    public func createChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> OpenAIChatCompletionResponse {
        await metrics.recordChatRequest()
        do {
            _ = try requireEngine()
            try await validateRequestedModel(request.model)
            let output = try await collectChatOutput(request: request)
            let response = try chatCompletionResponse(request: request, output: output)
            await metrics.recordUsage(response.usage)
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    public func streamChatCompletionFrames(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<String, Error> {
        try await streamChatCompletionFrames(request: request, frameGenerationErrors: false)
    }

    public func streamChatCompletionFrames(
        request: OpenAIChatCompletionRequest,
        frameGenerationErrors: Bool
    ) async throws -> AsyncThrowingStream<String, Error> {
        await metrics.recordChatRequest()
        let activeEngine: any MLXServerEngine
        do {
            activeEngine = try requireEngine()
            try await validateRequestedModel(request.model)
        } catch {
            await metrics.recordError()
            throw error
        }
        var generationRequest = try OpenAIRequestValidation.preparedRequest(request)
        let responseModel = responseModelName(for: request.model)
        generationRequest.reasoningParser = chatReasoningParser(for: request)
        // Chat streams relay calls as OpenAI `tool_calls` fragments while they
        // are generated; the other surfaces still receive complete calls.
        generationRequest.streamToolCallDeltas = true
        let generation = try await MLXServerGenerationGuard.start(
            engine: activeEngine, request: generationRequest)
        let id = idProvider("chatcmpl")
        let created = Int(Date().timeIntervalSince1970)
        let includeUsage = request.streamOptions?.includeUsage == true

        return AsyncThrowingStream { continuation in
            let task = Task {
                defer { generation.cancel() }
                var usage: OpenAIUsage?
                var finishReason = "stop"
                var nextToolCallIndex = 0
                var logprobs = ChatLogprobsBuffer()
                var structuredContent: String? =
                    request.responseFormat?.requiresJSONOutput == true ? "" : nil
                // Engine delta index -> wire index, and calls not yet completed.
                var streamedToolCallIndices: [Int: Int] = [:]
                var openStreamedToolCalls: Set<Int> = []
                var reasoningParser = StreamingReasoningParser(
                    format: chatReasoningParser(for: request)
                )
                // CBv2 enforces reasoning budgets in the sampler (or keeps them
                // unbounded for chained async decode); non-CBv2 engines enforce
                // the soft reasoning budget here.
                let reasoningBudget =
                    (activeEngine is MLXCBv2ServerEngine)
                    ? nil
                    : Self.reasoningTokenBudget(effort: request.reasoning?.effort)
                var streamedReasoning = ""
                var reasoningBudgetStopped = false
                do {
                    continuation.yield(
                        try ServerSentEventEncoder.encode(
                            OpenAIChatCompletionChunk(
                                id: id,
                                model: responseModel,
                                choices: [
                                    .init(
                                        index: 0,
                                        delta: .init(
                                            role: "assistant",
                                            content: nil,
                                            reasoningContent: nil,
                                            toolCalls: nil
                                        ),
                                        finishReason: nil
                                    )
                                ],
                                usage: nil,
                                created: created
                            )
                        )
                    )

                    func emitParsed(_ parsed: ParsedReasoning) throws {
                        if reasoningBudgetStopped { return }
                        if let reasoning = parsed.reasoningContent, !reasoning.isEmpty {
                            streamedReasoning += reasoning
                            if Self.reasoningBudgetExceeded(
                                text: streamedReasoning, budget: reasoningBudget)
                            {
                                reasoningBudgetStopped = true
                                finishReason = "length"
                                generation.cancel()
                            }
                        }
                        let content = parsed.content.isEmpty ? nil : parsed.content
                        guard content != nil || parsed.reasoningContent != nil else { return }
                        if let content { structuredContent?.append(content) }
                        continuation.yield(
                            try ServerSentEventEncoder.encode(
                                OpenAIChatCompletionChunk(
                                    id: id,
                                    model: responseModel,
                                    choices: [
                                        .init(
                                            index: 0,
                                            delta: .init(
                                                role: nil,
                                                content: content,
                                                reasoningContent: parsed.reasoningContent,
                                                toolCalls: nil
                                            ),
                                            finishReason: nil,
                                            logprobs: content == nil ? nil : logprobs.take()
                                        )
                                    ],
                                    usage: nil,
                                    created: created
                                )
                            )
                        )
                    }
                    func emitToolCall(_ toolCall: OpenAIToolCallDelta) throws {
                        continuation.yield(
                            try ServerSentEventEncoder.encode(
                                OpenAIChatCompletionChunk(
                                    id: id,
                                    model: responseModel,
                                    choices: [
                                        .init(
                                            index: 0,
                                            delta: .init(
                                                role: nil,
                                                content: nil,
                                                reasoningContent: nil,
                                                toolCalls: [toolCall]
                                            ),
                                            finishReason: nil
                                        )
                                    ],
                                    usage: nil,
                                    created: created
                                )
                            )
                        )
                    }
                    do {
                        for try await guardedEvent in generation.events {
                            try Task.checkCancellation()
                            switch guardedEvent {
                            case .limitReached(let reason):
                                finishReason = Self.incompleteReason(for: reason).finishReason
                                continue
                            case .output(let event):
                                switch event {
                                case .logprobs(let entries):
                                    logprobs.append(entries)
                                case .content(let text):
                                    if reasoningBudgetStopped { continue }
                                    for parsed in reasoningParser.parse(text) {
                                        try emitParsed(parsed)
                                    }
                                case .parsed(let parsed):
                                    try emitParsed(parsed)
                                case .toolCall(let toolCall):
                                    if reasoningBudgetStopped { continue }
                                    if request.parallelToolCalls == false,
                                        nextToolCallIndex > 0
                                    {
                                        throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                                    }
                                    finishReason = "tool_calls"
                                    let openAIToolCall = try OpenAIToolCall(
                                        toolCall: toolCall,
                                        id: idProvider("call"),
                                        index: nextToolCallIndex
                                    )
                                    nextToolCallIndex += 1
                                    try emitToolCall(OpenAIToolCallDelta(openAIToolCall))
                                case .toolCallDelta(let delta):
                                    if reasoningBudgetStopped { continue }
                                    if let name = delta.name {
                                        if request.parallelToolCalls == false,
                                            nextToolCallIndex > 0
                                        {
                                            throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                                        }
                                        finishReason = "tool_calls"
                                        streamedToolCallIndices[delta.index] = nextToolCallIndex
                                        openStreamedToolCalls.insert(delta.index)
                                        try emitToolCall(
                                            .init(
                                                index: nextToolCallIndex, id: idProvider("call"),
                                                type: "function",
                                                function: .init(
                                                    name: name, arguments: delta.arguments))
                                        )
                                        nextToolCallIndex += 1
                                    } else if let wireIndex = streamedToolCallIndices[delta.index],
                                        !delta.arguments.isEmpty
                                    {
                                        try emitToolCall(
                                            .init(
                                                index: wireIndex,
                                                function: .init(arguments: delta.arguments)))
                                    }
                                    if delta.completed != nil {
                                        openStreamedToolCalls.remove(delta.index)
                                    }
                                case .info(let info):
                                    usage = .init(
                                        promptTokens: info.promptTokens,
                                        completionTokens: info.completionTokens,
                                        cachedPromptTokens: info.cachedPromptTokens
                                    )
                                    // A call cut off by the token limit keeps the
                                    // engine's reason ("length"), as in OpenAI streams.
                                    if reasoningBudgetStopped {
                                        finishReason = "length"
                                    } else if finishReason != "tool_calls"
                                        || !openStreamedToolCalls.isEmpty
                                    {
                                        finishReason = info.stopReason
                                    }
                                }
                            }
                        }
                    } catch {
                        guard reasoningBudgetStopped, error is CancellationError else {
                            throw error
                        }
                        finishReason = "length"
                    }

                    try Task.checkCancellation()
                    for parsed in reasoningParser.finish() {
                        try emitParsed(parsed)
                    }
                    if let structuredContent, finishReason == "stop" {
                        try OpenAIResponseFormatSupport.validateStreamingContent(
                            structuredContent, for: request.responseFormat)
                    }

                    continuation.yield(
                        try ServerSentEventEncoder.encode(
                            OpenAIChatCompletionChunk(
                                id: id,
                                model: responseModel,
                                choices: [
                                    .init(
                                        index: 0,
                                        delta: .init(
                                            role: nil,
                                            content: nil,
                                            reasoningContent: nil,
                                            toolCalls: nil
                                        ),
                                        finishReason: finishReason
                                    )
                                ],
                                usage: includeUsage ? usage : nil,
                                created: created
                            )
                        )
                    )
                    await metrics.recordUsage(usage)
                    continuation.yield(ServerSentEventEncoder.done)
                    continuation.finish()
                } catch {
                    await metrics.recordError()
                    // Direct service clients retain the throwing contract.
                    // HTTP callers have committed headers and need a complete
                    // error event, not an abruptly truncated transfer. Consumer
                    // cancellation still propagates without a terminal frame.
                    guard frameGenerationErrors, !Task.isCancelled,
                        !(error is CancellationError)
                    else {
                        continuation.finish(throwing: error)
                        return
                    }
                    do {
                        continuation.yield(
                            try ChatStreamFailure.encode(
                                error, id: id, model: responseModel, created: created,
                                usage: includeUsage ? usage : nil))
                        await metrics.recordUsage(usage)
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
            continuation.onTermination = { termination in
                if case .cancelled = termination {
                    generation.cancel()
                    task.cancel()
                }
            }
        }
    }

    public func streamResponseFrames(
        request: OpenAIResponseRequest
    ) async throws -> AsyncThrowingStream<String, Error> {
        await metrics.recordResponseRequest()
        let activeEngine: any MLXServerEngine
        do {
            activeEngine = try requireEngine()
            try await validateRequestedModel(request.model)
        } catch {
            await metrics.recordError()
            throw error
        }
        var generationRequest = try OpenAIRequestValidation.preparedRequest(
            request.chatCompletionRequest)
        let reasoningParser = responseReasoningParser(for: request)
        generationRequest.reasoningParser = reasoningParser
        let generation = try await MLXServerGenerationGuard.start(
            engine: activeEngine, request: generationRequest)
        return AsyncThrowingStream { continuation in
            let task = Task {
                defer { generation.cancel() }
                var responseRequest = request
                responseRequest.model = responseModelName(for: request.model)
                var writer = ResponsesStreamWriter(request: responseRequest, idProvider: idProvider)
                var parser = StreamingReasoningParser(format: reasoningParser)
                var lastInfo: ServerGenerationInfo?
                var guardStoppedGeneration = false
                var guardStopReason: MLXServerGenerationGuard.StopReason?
                var streamedReasoning = ""
                var sentFrames = 0
                let reasoningBudget =
                    (activeEngine is MLXCBv2ServerEngine)
                    ? nil
                    : Self.reasoningTokenBudget(effort: request.reasoning?.effort)

                func emit(_ frames: [String]) {
                    sentFrames += frames.count
                    for frame in frames { continuation.yield(frame) }
                }

                func note(_ parsed: ParsedReasoning) {
                    if let reasoning = parsed.reasoningContent, !reasoning.isEmpty {
                        streamedReasoning += reasoning
                        if !guardStoppedGeneration,
                            Self.reasoningBudgetExceeded(
                                text: streamedReasoning, budget: reasoningBudget)
                        {
                            guardStoppedGeneration = true
                            guardStopReason = nil
                            generation.cancel()
                        }
                    }
                }

                func appendParsed(_ parsed: ParsedReasoning) throws {
                    let alreadyStopped = guardStoppedGeneration
                    note(parsed)
                    if alreadyStopped { return }
                    try writer.append(parsed)
                }

                do {
                    try writer.start()
                    emit(writer.takeFrames())
                    do {
                        for try await guardedEvent in generation.events {
                            try Task.checkCancellation()
                            switch guardedEvent {
                            case .limitReached(let reason):
                                guardStoppedGeneration = true
                                guardStopReason = reason
                                continue
                            case .output(let event):
                                switch event {
                                case .logprobs: break
                                case .content(let text):
                                    if guardStoppedGeneration { continue }
                                    for parsed in parser.parse(text) {
                                        try appendParsed(parsed)
                                    }
                                case .parsed(let parsed):
                                    try appendParsed(parsed)
                                case .toolCall(let call):
                                    if guardStoppedGeneration { continue }
                                    for parsed in parser.finish() {
                                        try appendParsed(parsed)
                                    }
                                    try writer.append(call)
                                case .toolCallDelta(let delta):
                                    // Not requested on this surface; keep whole calls.
                                    if guardStoppedGeneration { continue }
                                    if let call = delta.completed {
                                        for parsed in parser.finish() {
                                            try appendParsed(parsed)
                                        }
                                        try writer.append(call)
                                    }
                                case .info(let info):
                                    var resolved = info
                                    if (resolved.reasoningTokens ?? 0) == 0 {
                                        resolved.reasoningTokens = Self.estimatedReasoningTokens(
                                            from: streamedReasoning,
                                            completionTokens: resolved.completionTokens)
                                    }
                                    lastInfo = resolved
                                    writer.update(resolved)
                                }
                                emit(writer.takeFrames())
                            }
                        }
                    } catch {
                        guard guardStoppedGeneration, error is CancellationError else {
                            throw error
                        }
                    }
                    try Task.checkCancellation()
                    for parsed in parser.finish() {
                        try appendParsed(parsed)
                    }
                    let incompleteReason = Self.incompleteReason(for: guardStopReason)
                    if guardStoppedGeneration {
                        var info =
                            lastInfo
                            ?? .init(
                                promptTokens: 0, completionTokens: 0, promptTime: 0,
                                generationTime: 0, stopReason: incompleteReason.finishReason)
                        info.stopReason = incompleteReason.finishReason
                        if (info.reasoningTokens ?? 0) == 0 {
                            info.reasoningTokens = Self.estimatedReasoningTokens(
                                from: streamedReasoning,
                                completionTokens: info.completionTokens)
                        }
                        writer.update(info)
                    }
                    var response = try writer.finish()
                    var frames = writer.takeFrames()
                    if guardStoppedGeneration {
                        // Keep item framing and finalize the response as incomplete even after a tool call.
                        // Repetition must never surface as response.completed.
                        response.status = .incomplete
                        response.incompleteDetails = .init(reason: incompleteReason.detailReason)
                        if lastInfo == nil, guardStopReason != .repetition {
                            response.usage = nil
                        }
                        let event = GuardedResponseTerminalEvent(
                            sequence_number: sentFrames + frames.count - 1, response: response)
                        frames[frames.count - 1] =
                            "event: \(event.type)\n"
                            + (try ServerSentEventEncoder.encode(event))
                    }
                    if request.store != false { await responseStore.save(response) }
                    if let usage = response.usage { await metrics.recordUsage(usage.chatUsage) }
                    emit(frames)
                    continuation.yield(ServerSentEventEncoder.done)
                    continuation.finish()
                } catch {
                    await metrics.recordError()
                    if Task.isCancelled || error is CancellationError {
                        continuation.finish(throwing: CancellationError())
                        return
                    }
                    do {
                        let response = try writer.fail(error)
                        if request.store != false { await responseStore.save(response) }
                        for frame in writer.takeFrames() { continuation.yield(frame) }
                        continuation.yield(ServerSentEventEncoder.done)
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
            }
            continuation.onTermination = { termination in
                if case .cancelled = termination {
                    generation.cancel()
                    task.cancel()
                }
            }
        }
    }

    public func createResponse(request: OpenAIResponseRequest) async throws -> OpenAIResponse {
        await metrics.recordResponseRequest()
        do {
            _ = try requireEngine()
            try await validateRequestedModel(request.model)
            var chatRequest = request.chatCompletionRequest
            chatRequest.reasoningParser = responseReasoningParser(for: request)
            let output = try await collectChatOutput(request: chatRequest)
            let response = try responseObject(request: request, output: output)
            if request.store != false {
                await responseStore.save(response)
            }
            await metrics.recordUsage(output.usage)
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    public func retrieveResponse(id: String) async throws -> OpenAIResponse {
        guard let response = await responseStore.get(id: id) else {
            throw MLXOpenAIServiceError.responseNotFound(id)
        }
        return response
    }

    public func cancelResponse(id: String) async throws -> OpenAIResponse {
        guard let response = await responseStore.cancel(id: id) else {
            throw MLXOpenAIServiceError.responseNotFound(id)
        }
        return response
    }

    public func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        await metrics.recordOtherRequest()
        return try await requireEngine().tokenize(request)
    }

    public func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        await metrics.recordOtherRequest()
        return try await requireEngine().detokenize(request)
    }

    public func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        await metrics.recordOtherRequest()
        return try await requireEngine().applyTemplate(request)
    }

    public func createEmbedding(
        request: OpenAIEmbeddingRequest
    ) async throws -> OpenAIEmbeddingResponse {
        await metrics.recordOtherRequest()
        guard let embeddingEngine else {
            await metrics.recordError()
            throw MLXOpenAIServiceError.embeddingsNotConfigured
        }
        do {
            let response = try await embeddingEngine.createEmbedding(request: request)
            await metrics.recordUsage(response.usage)
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    public func createTranscription(
        request: OpenAITranscriptionRequest
    ) async throws -> OpenAITranscriptionResponse {
        await metrics.recordOtherRequest()
        guard let whisperEngine else {
            await metrics.recordError()
            throw MLXOpenAIServiceError.transcriptionsNotConfigured
        }
        do {
            let response = try await whisperEngine.createTranscription(request: request)
            await metrics.recordUsage(
                OpenAIUsage(
                    promptTokens: response.usage.promptTokens,
                    completionTokens: response.usage.generationTokens
                ))
            return response
        } catch {
            await metrics.recordError()
            throw error
        }
    }

    /// The generation engine's live telemetry, when it publishes one.
    public var telemetryProvider: (any MLXServerTelemetryProviding)? {
        engine as? any MLXServerTelemetryProviding
    }

    public func metricsSnapshot() async -> ServerMetricsSnapshot {
        await metrics.snapshot()
    }

    public func prometheusMetrics() async -> String {
        await metrics.prometheusText()
    }

    private func collectChatOutput(
        request: OpenAIChatCompletionRequest
    ) async throws -> CollectedChatOutput {
        let activeEngine = try requireEngine()
        let generationRequest = try OpenAIRequestValidation.preparedRequest(request)
        let generation = try await MLXServerGenerationGuard.start(
            engine: activeEngine, request: generationRequest)
        defer { generation.cancel() }
        var output = CollectedChatOutput()
        let reasoningBudget =
            (activeEngine is MLXCBv2ServerEngine)
            ? nil
            : Self.reasoningTokenBudget(effort: request.reasoning?.effort)
        var budgetParser = StreamingReasoningParser(format: chatReasoningParser(for: request))
        var budgetReasoning = ""

        do {
            for try await guardedEvent in generation.events {
                try Task.checkCancellation()
                switch guardedEvent {
                case .limitReached(let reason):
                    output.guardStoppedGeneration = true
                    output.finishReason = Self.incompleteReason(for: reason).finishReason
                    continue
                case .output(let event):
                    switch event {
                    case .logprobs(let entries):
                        output.logprobs.append(entries)
                    case .content(let text):
                        if output.guardStoppedGeneration { continue }
                        output.content += text
                        for parsed in budgetParser.parse(text) {
                            if let reasoning = parsed.reasoningContent, !reasoning.isEmpty {
                                budgetReasoning += reasoning
                            }
                        }
                        if Self.reasoningBudgetExceeded(
                            text: budgetReasoning, budget: reasoningBudget)
                        {
                            output.guardStoppedGeneration = true
                            output.finishReason = "length"
                            generation.cancel()
                        }
                    case .parsed(let parsed):
                        if output.guardStoppedGeneration { continue }
                        output.hasNativeChannels = true
                        output.content += parsed.content
                        output.nativeReasoning += parsed.reasoningContent ?? ""
                        if Self.reasoningBudgetExceeded(
                            text: output.nativeReasoning, budget: reasoningBudget)
                        {
                            output.guardStoppedGeneration = true
                            output.finishReason = "length"
                            generation.cancel()
                        }
                    case .toolCall(let toolCall):
                        if output.guardStoppedGeneration { continue }
                        if request.parallelToolCalls == false,
                            !output.toolCalls.isEmpty
                        {
                            throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                        }
                        output.toolCalls.append(
                            try OpenAIToolCall(toolCall: toolCall, id: idProvider("call"))
                        )
                        output.finishReason = "tool_calls"
                    case .toolCallDelta(let delta):
                        // Not requested on this surface; keep whole calls.
                        if output.guardStoppedGeneration { continue }
                        guard let toolCall = delta.completed else { continue }
                        if request.parallelToolCalls == false,
                            !output.toolCalls.isEmpty
                        {
                            throw MLXOpenAIServiceError.multipleToolCallsNotAllowed
                        }
                        output.toolCalls.append(
                            try OpenAIToolCall(toolCall: toolCall, id: idProvider("call"))
                        )
                        output.finishReason = "tool_calls"
                    case .info(let info):
                        output.usage = .init(
                            promptTokens: info.promptTokens,
                            completionTokens: info.completionTokens,
                            cachedPromptTokens: info.cachedPromptTokens
                        )
                        output.reasoningTokens = info.reasoningTokens
                        if output.finishReason != "tool_calls" && !output.guardStoppedGeneration {
                            output.finishReason = info.stopReason
                        }
                    }
                }
            }
        } catch {
            guard output.guardStoppedGeneration, error is CancellationError else { throw error }
        }

        try Task.checkCancellation()
        return output
    }

    private func chatCompletionResponse(
        request: OpenAIChatCompletionRequest,
        output: CollectedChatOutput
    ) throws -> OpenAIChatCompletionResponse {
        let parsed =
            output.hasNativeChannels
            ? ParsedReasoning(
                content: output.content,
                reasoningContent: output.nativeReasoning.isEmpty ? nil : output.nativeReasoning)
            : ReasoningParser(format: chatReasoningParser(for: request))
                .parse(output.content)
        let content: String
        if output.toolCalls.isEmpty, !output.guardStoppedGeneration {
            do {
                content = try OpenAIResponseFormatSupport.normalizedContent(
                    parsed.content,
                    for: request.responseFormat
                )
            } catch is MLXOpenAIServiceError where output.finishReason == "length" {
                // The generation ended at max_tokens before the answer was
                // complete (or before it began); its content is not a
                // malformed answer, so the caller is told what ended it.
                throw MLXOpenAIServiceError.responseFormatCutOffByMaxTokens
            }
        } else {
            content = parsed.content
        }
        let message = OpenAIChatMessage(
            role: .assistant,
            content: .text(content),
            toolCalls: output.toolCalls.isEmpty ? nil : output.toolCalls,
            reasoningContent: parsed.reasoningContent
        )

        return .init(
            id: idProvider("chatcmpl"),
            model: responseModelName(for: request.model),
            choices: [
                .init(
                    index: 0, message: message, finishReason: output.finishReason,
                    logprobs: output.logprobs.entries.isEmpty
                        ? nil : .init(content: output.logprobs.entries))
            ],
            usage: output.usage ?? .init(promptTokens: 0, completionTokens: 0)
        )
    }

    private func responseObject(
        request: OpenAIResponseRequest,
        output: CollectedChatOutput
    ) throws -> OpenAIResponse {
        let parsed = responseParsedOutput(for: request, output: output)
        let incomplete =
            output.guardStoppedGeneration
            || (output.toolCalls.isEmpty
                && ["length", "content_filter", "repetition_loop"].contains(output.finishReason))
        let content: String
        if output.toolCalls.isEmpty, !incomplete {
            content = try OpenAIResponseFormatSupport.normalizedContent(
                parsed.content, for: request.text?.asResponseFormat())
        } else {
            content = parsed.content
        }
        var outputItems: [OpenAIResponseOutputItem] = []
        if let reasoningContent = parsed.reasoningContent, !reasoningContent.isEmpty {
            outputItems.append(.reasoning(id: idProvider("rs"), text: reasoningContent))
        }
        if !content.isEmpty {
            outputItems.append(.message(id: idProvider("msg"), text: content))
        }
        for toolCall in output.toolCalls {
            outputItems.append(.functionCall(id: idProvider("fc"), toolCall: toolCall))
        }

        let completionTokens = output.usage?.completionTokens ?? 0
        let reasoningTokens =
            (output.reasoningTokens ?? 0) > 0
            ? output.reasoningTokens
            : Self.estimatedReasoningTokens(
                from: parsed.reasoningContent ?? "",
                completionTokens: completionTokens)
        let incompleteDetailReason: String = {
            switch output.finishReason {
            case "length": return "max_output_tokens"
            case "repetition_loop": return "repetition_loop"
            default: return output.finishReason
            }
        }()

        var response = OpenAIResponse(
            id: idProvider("resp"),
            status: incomplete ? .incomplete : .completed,
            model: responseModelName(for: request.model),
            output: outputItems,
            outputText: content,
            usage: output.usage.map {
                OpenAIResponseUsage(
                    inputTokens: $0.promptTokens,
                    outputTokens: $0.completionTokens,
                    cachedInputTokens: $0.promptTokensDetails?.cachedTokens,
                    reasoningTokens: reasoningTokens
                )
            },
            metadata: request.metadata,
            incompleteDetails: incomplete ? .init(reason: incompleteDetailReason) : nil
        )
        response.setToolConfiguration(from: request)
        return response
    }

    /// Alias mode echoes the caller's accepted name; legacy mode keeps the served name.
    private func responseModelName(for requestedModel: String) -> String {
        if !modelAliases.isEmpty {
            return requestedModel
        }
        return servedModelName ?? requestedModel
    }

    private func requireEngine() throws -> any MLXServerEngine {
        guard let engine else {
            throw MLXOpenAIServiceError.generationNotConfigured
        }
        return engine
    }

    /// Strict only when aliases are configured; legacy callers keep the permissive fallback.
    private func validateRequestedModel(_ requestedModel: String) async throws {
        guard !modelAliases.isEmpty, !acceptedModelIDs.contains(requestedModel) else { return }
        if let models = try? await engine?.availableModels(),
            models.contains(where: { $0.id == requestedModel })
        {
            return
        }
        throw MLXOpenAIServiceError.modelNotFound(requestedModel)
    }

    private func responseReasoningParser(for request: OpenAIResponseRequest)
        -> ReasoningParserFormat
    {
        if request.text?.asResponseFormat()?.requiresJSONOutput == true { return .none }
        if request.reasoning?.effort?.lowercased() == "none" { return .none }
        return request.reasoning?.parser ?? defaultReasoningParser ?? .none
    }

    private func chatReasoningParser(for request: OpenAIChatCompletionRequest)
        -> ReasoningParserFormat
    {
        if request.responseFormat?.requiresJSONOutput == true { return .none }
        if request.reasoning?.effort?.lowercased() == "none" { return .none }
        return request.reasoningParser ?? defaultReasoningParser ?? .none
    }

    private func responseParsedOutput(
        for request: OpenAIResponseRequest,
        output: CollectedChatOutput
    ) -> ParsedReasoning {
        if output.hasNativeChannels {
            return .init(
                content: output.content,
                reasoningContent: output.nativeReasoning.isEmpty ? nil : output.nativeReasoning)
        }
        return ReasoningParser(format: responseReasoningParser(for: request)).parse(output.content)
    }

    struct IncompleteReasonMapping: Sendable {
        let finishReason: String
        let detailReason: String
    }

    /// Maps a generation-guard stop into chat `finish_reason` and Responses
    /// `incomplete_details.reason`. Repetition must never look like a normal
    /// length/deadline stop.
    static func incompleteReason(
        for stop: MLXServerGenerationGuard.StopReason?
    ) -> IncompleteReasonMapping {
        switch stop {
        case .repetition:
            return .init(finishReason: "repetition_loop", detailReason: "repetition_loop")
        case .deadline, .none:
            return .init(finishReason: "length", detailReason: "max_output_tokens")
        }
    }

    /// Service-layer estimate when the engine did not report reasoning tokens.
    /// Uses a conservative ~4 UTF-8 bytes/token heuristic, capped by completion.
    static func estimatedReasoningTokens(from text: String, completionTokens: Int) -> Int? {
        guard !text.isEmpty else { return nil }
        let estimate = max(1, (text.utf8.count + 3) / 4)
        if completionTokens > 0 {
            return min(estimate, completionTokens)
        }
        return estimate
    }

    /// Soft reasoning token budget for `none` / `minimal` / `low`. Higher
    /// efforts stay unbounded at this layer (engine hard budgets still apply).
    static func reasoningTokenBudget(
        effort: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int? {
        switch effort?.lowercased() {
        case "none":
            return 0
        case "minimal":
            return MLXCBv2ServerEngine.envBudget(
                "MLX_SERVER_REASONING_BUDGET_MINIMAL", default: 64, environment: environment)
        case "low":
            return MLXCBv2ServerEngine.envBudget(
                "MLX_SERVER_REASONING_BUDGET_LOW", default: 256, environment: environment)
        default:
            return nil
        }
    }

    static func reasoningBudgetExceeded(text: String, budget: Int?) -> Bool {
        guard let budget else { return false }
        let estimate = estimatedReasoningTokens(from: text, completionTokens: 0) ?? 0
        return estimate > budget
    }
}
