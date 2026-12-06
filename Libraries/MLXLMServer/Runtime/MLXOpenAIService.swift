// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

public enum MLXOpenAIServiceError: Error, LocalizedError, Equatable {
    case responseNotFound(String)
    case embeddingsNotConfigured
    case transcriptionsNotConfigured
    case invalidResponseFormatOutput(String)
    case multipleToolCallsNotAllowed
    /// A `response_format` completion that stopped at `max_tokens` before its
    /// answer was complete: a reasoning model can spend the whole budget
    /// thinking. Not a malformed answer; fixed text that names no request
    /// content.
    case responseFormatCutOffByMaxTokens

    public var errorDescription: String? {
        switch self {
        case .responseNotFound:
            return "The requested response was not found."
        case .embeddingsNotConfigured:
            return
                "Embeddings require an embedding model engine; this server instance was started without one."
        case .transcriptionsNotConfigured:
            return
                "Transcriptions require a Whisper model; this server instance was started without --whisper-model."
        case .invalidResponseFormatOutput:
            return "Generated output did not satisfy response_format."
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

    private struct IncompleteStreamEvent: Encodable {
        let type = "response.incomplete"
        let sequenceNumber: Int
        let response: OpenAIResponse

        enum CodingKeys: String, CodingKey {
            case type, response
            case sequenceNumber = "sequence_number"
        }
    }

    private struct CollectedChatOutput: Sendable {
        var content: String = ""
        var logprobs = ChatLogprobsBuffer()
        var nativeReasoning: String = ""
        var hasNativeChannels = false
        var toolCalls: [OpenAIToolCall] = []
        var usage: OpenAIUsage?
        var reasoningTokens: Int?
        var finishReason = "stop"
        var stoppedByGuard = false
    }

    private let engine: any MLXServerEngine
    private let embeddingEngine: (any MLXEmbeddingServerEngine)?
    private let whisperEngine: (any MLXWhisperServerEngine)?
    private let responseStore: InMemoryResponseStore
    private let metrics: ServerMetrics
    private let defaultReasoningParser: ReasoningParserFormat?
    private let servedModelName: String?
    private let idProvider: @Sendable (String) -> String

    public init(
        engine: any MLXServerEngine,
        embeddingEngine: (any MLXEmbeddingServerEngine)? = nil,
        whisperEngine: (any MLXWhisperServerEngine)? = nil,
        responseStore: InMemoryResponseStore = .init(),
        metrics: ServerMetrics = .init(),
        defaultReasoningParser: ReasoningParserFormat? = nil,
        servedModelName: String? = nil,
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
        self.idProvider = idProvider
    }

    public func availableModels() async throws -> OpenAIModelListResponse {
        await metrics.recordOtherRequest()
        var models = try await engine.availableModels()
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
        var generationRequest = try OpenAIRequestValidation.preparedRequest(request)
        let responseModel = responseModelName(for: request.model)
        generationRequest.reasoningParser = chatReasoningParser(for: request)
        // Chat streams relay calls as OpenAI `tool_calls` fragments while they
        // are generated; the other surfaces still receive complete calls.
        generationRequest.streamToolCallDeltas = true
        let generation = try await MLXServerGuardedGeneration.start(
            engine: engine, request: generationRequest)
        let id = idProvider("chatcmpl")
        let created = Int(Date().timeIntervalSince1970)
        let includeUsage = request.streamOptions?.includeUsage == true

        return AsyncThrowingStream { continuation in
            let task = Task {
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
                    let stopped = try await generation.consume { event in
                        switch event {
                        case .logprobs(let entries):
                            logprobs.append(entries)
                        case .content(let text):
                            for parsed in reasoningParser.parse(text) {
                                try emitParsed(parsed)
                            }
                        case .parsed(let parsed):
                            try emitParsed(parsed)
                        case .toolCall(let toolCall):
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
                                        function: .init(name: name, arguments: delta.arguments)))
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
                            if finishReason != "tool_calls" || !openStreamedToolCalls.isEmpty {
                                finishReason = info.stopReason
                            }
                        }
                    }

                    if stopped { finishReason = "length" }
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
            continuation.onTermination = { _ in
                task.cancel()
                generation.cancel()
            }
        }
    }

    public func streamResponseFrames(
        request: OpenAIResponseRequest
    ) async throws -> AsyncThrowingStream<String, Error> {
        await metrics.recordResponseRequest()
        var generationRequest = try OpenAIRequestValidation.preparedRequest(
            request.chatCompletionRequest)
        let reasoningParser = responseReasoningParser(for: request)
        generationRequest.reasoningParser = reasoningParser
        let generation = try await MLXServerGuardedGeneration.start(
            engine: engine, request: generationRequest)
        return AsyncThrowingStream { continuation in
            let task = Task {
                var responseRequest = request
                responseRequest.model = responseModelName(for: request.model)
                var writer = ResponsesStreamWriter(request: responseRequest, idProvider: idProvider)
                var parser = StreamingReasoningParser(format: reasoningParser)
                var sequence = 0
                func drainFrames() {
                    for frame in writer.takeFrames() {
                        continuation.yield(frame)
                        sequence += 1
                    }
                }
                do {
                    try writer.start()
                    drainFrames()
                    let stopped = try await generation.consume { event in
                        try Task.checkCancellation()
                        switch event {
                        case .logprobs: break
                        case .content(let text):
                            for parsed in parser.parse(text) { try writer.append(parsed) }
                        case .parsed(let parsed):
                            try writer.append(parsed)
                        case .toolCall(let call):
                            for parsed in parser.finish() { try writer.append(parsed) }
                            try writer.append(call)
                        case .toolCallDelta(let delta):
                            // Not requested on this surface; keep whole calls.
                            if let call = delta.completed {
                                for parsed in parser.finish() { try writer.append(parsed) }
                                try writer.append(call)
                            }
                        case .info(let info):
                            writer.update(info)
                        }
                        drainFrames()
                    }
                    try Task.checkCancellation()
                    for parsed in parser.finish() { try writer.append(parsed) }
                    let response: OpenAIResponse
                    if stopped {
                        drainFrames()
                        // Snapshot unfinished items without emitting successful item.done events.
                        var partial = try writer.fail(CancellationError())
                        _ = writer.takeFrames()
                        partial.error = nil
                        partial.status = .incomplete
                        partial.incompleteDetails = .init(reason: "max_output_tokens")
                        let terminal = IncompleteStreamEvent(sequenceNumber: sequence, response: partial)
                        continuation.yield(
                            "event: response.incomplete\n" + (try ServerSentEventEncoder.encode(terminal)))
                        response = partial
                    } else {
                        response = try writer.finish()
                    }
                    if request.store != false { await responseStore.save(response) }
                    if let usage = response.usage { await metrics.recordUsage(usage.chatUsage) }
                    drainFrames()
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
            continuation.onTermination = { _ in
                task.cancel()
                generation.cancel()
            }
        }
    }

    public func createResponse(request: OpenAIResponseRequest) async throws -> OpenAIResponse {
        await metrics.recordResponseRequest()
        do {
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
        return try await engine.tokenize(request)
    }

    public func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        await metrics.recordOtherRequest()
        return try await engine.detokenize(request)
    }

    public func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        await metrics.recordOtherRequest()
        return try await engine.applyTemplate(request)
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

    public func metricsSnapshot() async -> ServerMetricsSnapshot {
        await metrics.snapshot()
    }

    public func prometheusMetrics() async -> String {
        await metrics.prometheusText()
    }

    private func collectChatOutput(
        request: OpenAIChatCompletionRequest
    ) async throws -> CollectedChatOutput {
        let generationRequest = try OpenAIRequestValidation.preparedRequest(request)
        let generation = try await MLXServerGuardedGeneration.start(
            engine: engine, request: generationRequest)
        var output = CollectedChatOutput()

        let stopped = try await generation.consume { event in
            switch event {
            case .logprobs(let entries):
                output.logprobs.append(entries)
            case .content(let text):
                output.content += text
            case .parsed(let parsed):
                output.hasNativeChannels = true
                output.content += parsed.content
                output.nativeReasoning += parsed.reasoningContent ?? ""
            case .toolCall(let toolCall):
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
                guard let toolCall = delta.completed else { return }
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
                if output.finishReason != "tool_calls" {
                    output.finishReason = info.stopReason
                }
            }
        }

        if stopped {
            output.stoppedByGuard = true
            output.finishReason = "length"
        }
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
        if output.toolCalls.isEmpty && !output.stoppedByGuard {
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
            output.stoppedByGuard
            || (output.toolCalls.isEmpty && ["length", "content_filter"].contains(output.finishReason))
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
                    reasoningTokens: output.reasoningTokens
                )
            },
            metadata: request.metadata,
            incompleteDetails: incomplete
                ? .init(
                    reason: output.finishReason == "length"
                        ? "max_output_tokens" : output.finishReason) : nil
        )
        response.setToolConfiguration(from: request)
        return response
    }

    private func responseModelName(for requestedModel: String) -> String {
        servedModelName ?? requestedModel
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
}
