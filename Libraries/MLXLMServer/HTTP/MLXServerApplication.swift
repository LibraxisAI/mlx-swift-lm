// Copyright © 2026 Eigen Labs Inc.

import Foundation
import Hummingbird
import Jinja
import MLXLMCommon

public struct ServerHealthResponse: Codable, Sendable, Equatable {
    public var status: String
    public var server: String
    /// Fixed failure code (`engine_step_timeout`, `memory_critical`,
    /// `step_progress_stalled`, `memory_warn`); omitted when ok.
    public var reason: String?

    public init(
        status: String = "ok", server: String = MLXLMServer.defaultServerName,
        reason: String? = nil
    ) {
        self.status = status
        self.server = server
        self.reason = reason
    }
}

public struct ServerEngineCapabilities: Codable, Sendable, Equatable {
    public var maxConcurrency: Int
    public var mtpMode: String
    public var mtpMaxDraft: Int
    public var prefixCacheMode: String
    public var qwen4BatchedQSA: Bool
    public var prefixCacheBytes: Int
    public var mtpConstrainedSpeculation: Bool

    private enum CodingKeys: String, CodingKey {
        case maxConcurrency = "max_concurrency"
        case mtpMode = "mtp_mode"
        case mtpMaxDraft = "mtp_max_draft"
        case prefixCacheMode = "prefix_cache_mode"
        case qwen4BatchedQSA = "qwen4_batched_qsa"
        case prefixCacheBytes = "prefix_cache_bytes"
        case mtpConstrainedSpeculation = "mtp_constrained_speculation"
    }

    public init(
        maxConcurrency: Int,
        mtpMode: String,
        mtpMaxDraft: Int,
        prefixCacheMode: String,
        qwen4BatchedQSA: Bool,
        prefixCacheBytes: Int = 0,
        mtpConstrainedSpeculation: Bool = false
    ) {
        self.maxConcurrency = maxConcurrency
        self.mtpMode = mtpMode
        self.mtpMaxDraft = mtpMaxDraft
        self.prefixCacheMode = prefixCacheMode
        self.qwen4BatchedQSA = qwen4BatchedQSA
        self.prefixCacheBytes = prefixCacheBytes
        self.mtpConstrainedSpeculation = mtpConstrainedSpeculation
    }
}

public struct ServerPropsResponse: Codable, Sendable, Equatable {
    public var server: String
    public var routes: [MLXServerRoute]
    public var supportsChatCompletions: Bool
    public var supportsResponses: Bool
    public var supportsTokenUtilities: Bool
    public var engine: ServerEngineCapabilities?

    private enum CodingKeys: String, CodingKey {
        case server
        case routes
        case supportsChatCompletions = "supports_chat_completions"
        case supportsResponses = "supports_responses"
        case supportsTokenUtilities = "supports_token_utilities"
        case engine
    }

    public init(
        server: String = MLXLMServer.defaultServerName,
        engine: ServerEngineCapabilities? = nil
    ) {
        self.server = server
        self.routes = MLXServerRoute.manifest
        self.supportsChatCompletions = true
        self.supportsResponses = true
        self.supportsTokenUtilities = true
        self.engine = engine
    }
}

public enum MLXServerApplication {
    public static func buildRouter(
        service: MLXOpenAIService,
        engineCapabilities: ServerEngineCapabilities? = nil,
        telemetry: MLXServerTelemetrySampler? = nil,
        apiKey: String? = nil
    ) -> Router<BasicRequestContext> {
        let router = Router()
        router.middlewares.add(ServerErrorMiddleware())
        if let apiKey, !apiKey.isEmpty {
            router.middlewares.add(ServerAPIKeyMiddleware(apiKey: apiKey))
        }
        let sampler =
            telemetry
            ?? MLXServerTelemetrySampler(
                servedModel: "", provider: service.telemetryProvider, memoryGuard: nil)

        let health: @Sendable (Request, BasicRequestContext) async throws -> Response = { _, _ in
            let report = sampler.health()
            return try jsonResponse(
                ServerHealthResponse(status: report.status.rawValue, reason: report.reason),
                status: report.status == .unhealthy ? .serviceUnavailable : .ok)
        }
        router.get("/health", use: health)
        router.get("/v1/health", use: health)
        router.get("/props") { _, _ async throws -> Response in
            let caps: ServerEngineCapabilities?
            if let engineCapabilities {
                caps = engineCapabilities
            } else {
                caps = await service.metricsSnapshot().engine
            }
            return try jsonResponse(ServerPropsResponse(engine: caps))
        }
        router.get("/metrics") { _, _ async -> Response in
            textResponse(
                await service.prometheusMetrics(), contentType: "text/plain; charset=utf-8")
        }
        router.get("/metrics/json") { _, _ async throws -> Response in
            textResponse(try sampler.snapshot().encodedLine(), contentType: "application/json")
        }
        router.get("/v1/internal/telemetry") { request, _ async -> Response in
            let interval = MLXServerTelemetrySampler.intervalMs(
                fromQuery: request.uri.queryParameters.get("interval_ms"))
            return sseResponse(sampler.frames(intervalMs: interval))
        }
        router.get("/models") { _, _ async throws -> Response in
            try jsonResponse(try await service.availableModels())
        }
        router.get("/v1/models") { _, _ async throws -> Response in
            try jsonResponse(try await service.availableModels())
        }

        registerChatRoutes(router, service: service)
        registerCompletionRoutes(router, service: service)
        registerResponseRoutes(router, service: service)
        registerTokenRoutes(router, service: service)
        registerEmbeddingRoutes(router, service: service)
        registerTranscriptionRoutes(router, service: service)

        return router
    }

    public static func buildApplication(
        service: MLXOpenAIService,
        host: String,
        port: Int,
        engineCapabilities: ServerEngineCapabilities? = nil,
        telemetry: MLXServerTelemetrySampler? = nil,
        apiKey: String? = nil
    ) -> Application<RouterResponder<BasicRequestContext>> {
        let router = buildRouter(
            service: service, engineCapabilities: engineCapabilities, telemetry: telemetry,
            apiKey: apiKey)
        return Application(
            router: router,
            configuration: .init(
                address: .hostname(host, port: port),
                serverName: MLXLMServer.defaultServerName
            )
        )
    }

    private static func registerChatRoutes(
        _ router: Router<BasicRequestContext>,
        service: MLXOpenAIService
    ) {
        let handler: @Sendable (Request, BasicRequestContext) async throws -> Response =
            { request, context in
                let chatRequest = try await request.decodeJSONBody(
                    as: OpenAIChatCompletionRequest.self,
                    context: context
                )
                if chatRequest.stream == true {
                    let frames = try await service.streamChatCompletionFrames(
                        request: chatRequest, frameGenerationErrors: true)
                    return sseResponse(frames)
                }
                let completion = try await service.createChatCompletion(request: chatRequest)
                return reasoningWindowHeaders(
                    try jsonResponse(completion),
                    finisherTriggered: completion.usage.reasoningFinisherTriggered,
                    windowTokens: completion.usage.reasoningWindowTokens)
            }

        router.post("/v1/chat/completions", use: handler)
        router.post("/chat/completions", use: handler)
        router.post("/v1/chat/completions/batch") { request, context async throws -> Response in
            let requests = try await request.decodeJSONBody(
                as: [OpenAIChatCompletionRequest].self,
                context: context
            )
            var responses: [OpenAIChatCompletionResponse] = []
            for chatRequest in requests {
                responses.append(try await service.createChatCompletion(request: chatRequest))
            }
            return try jsonResponse(responses)
        }
    }

    private static func registerCompletionRoutes(
        _ router: Router<BasicRequestContext>,
        service: MLXOpenAIService
    ) {
        let handler: @Sendable (Request, BasicRequestContext) async throws -> Response =
            { request, context in
                let completionRequest = try await request.decodeJSONBody(
                    as: OpenAICompletionRequest.self,
                    context: context
                )
                let chatRequest = completionRequest.chatCompletionRequest
                if completionRequest.stream == true {
                    let frames = try await service.streamChatCompletionFrames(
                        request: chatRequest, frameGenerationErrors: true)
                    return sseResponse(frames)
                }
                let chatResponse = try await service.createChatCompletion(request: chatRequest)
                return try jsonResponse(OpenAICompletionResponse(from: chatResponse))
            }

        router.post("/v1/completions", use: handler)
        router.post("/completions", use: handler)
        router.post("/completion", use: handler)
    }

    private static func registerResponseRoutes(
        _ router: Router<BasicRequestContext>,
        service: MLXOpenAIService
    ) {
        let create: @Sendable (Request, BasicRequestContext) async throws -> Response =
            { request, context in
                let responseRequest = try await request.decodeJSONBody(
                    as: OpenAIResponseRequest.self,
                    context: context
                )
                if responseRequest.stream == true {
                    let frames = try await service.streamResponseFrames(request: responseRequest)
                    return sseResponse(frames)
                }
                let response = try await service.createResponse(request: responseRequest)
                return reasoningWindowHeaders(
                    try jsonResponse(response),
                    finisherTriggered: response.usage?.outputTokensDetails
                        .reasoningFinisherTriggered == true,
                    windowTokens: response.usage?.reasoningWindowTokens)
            }

        router.post("/v1/responses", use: create)
        router.post("/responses", use: create)
        router.get("/v1/responses/:response_id") { _, context async throws -> Response in
            let id = try context.parameters.require("response_id")
            return try jsonResponse(try await service.retrieveResponse(id: id))
        }
        router.post("/v1/responses/:response_id/cancel") { _, context async throws -> Response in
            let id = try context.parameters.require("response_id")
            return try jsonResponse(try await service.cancelResponse(id: id))
        }
    }

    private static func registerTokenRoutes(
        _ router: Router<BasicRequestContext>,
        service: MLXOpenAIService
    ) {
        router.post("/tokenize") { request, context async throws -> Response in
            let tokenRequest = try await request.decodeJSONBody(
                as: TokenizeRequest.self, context: context)
            return try jsonResponse(try await service.tokenize(tokenRequest))
        }
        router.post("/detokenize") { request, context async throws -> Response in
            let detokenizeRequest = try await request.decodeJSONBody(
                as: DetokenizeRequest.self,
                context: context
            )
            return try jsonResponse(try await service.detokenize(detokenizeRequest))
        }
        router.post("/apply-template") { request, context async throws -> Response in
            let templateRequest = try await request.decodeJSONBody(
                as: ApplyTemplateRequest.self,
                context: context
            )
            return try jsonResponse(try await service.applyTemplate(templateRequest))
        }
    }

    private static func registerEmbeddingRoutes(
        _ router: Router<BasicRequestContext>,
        service: MLXOpenAIService
    ) {
        let handler: @Sendable (Request, BasicRequestContext) async throws -> Response =
            { request, context in
                let embeddingRequest = try await request.decodeJSONBody(
                    as: OpenAIEmbeddingRequest.self,
                    context: context
                )
                do {
                    return try jsonResponse(
                        try await service.createEmbedding(request: embeddingRequest)
                    )
                } catch MLXOpenAIServiceError.embeddingsNotConfigured {
                    return try jsonResponse(
                        OpenAIErrorResponse(
                            message: MLXOpenAIServiceError.embeddingsNotConfigured
                                .localizedDescription,
                            type: "unsupported_endpoint",
                            code: "embeddings_not_configured"
                        ),
                        status: .notImplemented
                    )
                }
            }
        router.post("/v1/embeddings", use: handler)
        router.post("/embeddings", use: handler)
        router.post("/embedding", use: handler)
    }

    private static func registerTranscriptionRoutes(
        _ router: Router<BasicRequestContext>,
        service: MLXOpenAIService
    ) {
        let handler: @Sendable (Request, BasicRequestContext) async throws -> Response =
            { request, _ in
                let boundary = try MultipartFormParser.boundary(
                    fromContentType: request.headers[.contentType])
                let body = try await collectBody(request, upTo: MultipartFormParser.maxBytes)
                let transcriptionRequest = try MultipartFormParser.transcriptionRequest(
                    from: MultipartFormParser.parse(body: body, boundary: boundary))
                do {
                    let transcription = try await service.createTranscription(
                        request: transcriptionRequest)
                    switch transcription.responseFormat {
                    case .text:
                        return textResponse(
                            transcription.text, contentType: "text/plain; charset=utf-8")
                    case .json:
                        return try jsonResponse(transcription.jsonResponse())
                    case .verboseJSON, .diarizedJSON:
                        return try jsonResponse(transcription.verboseResponse())
                    }
                } catch MLXOpenAIServiceError.transcriptionsNotConfigured {
                    return try jsonResponse(
                        OpenAIErrorResponse(
                            message: MLXOpenAIServiceError.transcriptionsNotConfigured
                                .localizedDescription,
                            type: "unsupported_endpoint",
                            code: "transcriptions_not_configured"
                        ),
                        status: .notImplemented
                    )
                }
            }
        router.post("/v1/audio/transcriptions", use: handler)
        router.post("/audio/transcriptions", use: handler)
    }
}

private struct JSONBodyContext: ChildRequestContext {
    static var maxUploadMiB: Int {
        ProcessInfo.processInfo.environment["MLX_SERVER_MAX_UPLOAD_MIB"]
            .flatMap(Int.init)
            .map { max(1, $0) } ?? 64
    }

    var coreContext: CoreRequestContextStorage
    var maxUploadSize: Int { Self.maxUploadMiB * 1024 * 1024 }

    init(context: BasicRequestContext) {
        coreContext = context.coreContext
    }
}

extension Request {
    fileprivate func decodeJSONBody<Value: Decodable>(
        as type: Value.Type, context: BasicRequestContext
    ) async throws -> Value {
        let jsonContext = JSONBodyContext(context: context)
        if let declared = headers[.contentLength].flatMap(Int.init),
            declared > jsonContext.maxUploadSize
        {
            throw JSONBodyTooLarge()
        }
        do {
            return try await decode(as: type, context: jsonContext)
        } catch let error as any HTTPResponseError where error.status == .contentTooLarge {
            throw JSONBodyTooLarge()
        }
    }
}

private struct JSONBodyTooLarge: HTTPResponseError {
    var status: HTTPResponse.Status { .contentTooLarge }

    func response(from request: Request, context: some RequestContext) throws -> Response {
        let limit = JSONBodyContext.maxUploadMiB
        return try jsonResponse(
            OpenAIErrorResponse(
                message: "The JSON request body exceeds the \(limit) MiB limit.",
                type: "invalid_request_error"),
            status: status)
    }
}

private struct ServerErrorMiddleware: RouterMiddleware {
    func handle(
        _ request: Request,
        context: BasicRequestContext,
        next: (Request, BasicRequestContext) async throws -> Response
    ) async throws -> Response {
        do {
            return try await next(request, context)
        } catch let error where error is any HTTPResponseError || error is CancellationError {
            throw error
        } catch let error as Jinja.TemplateException {
            // Jinja 2.3.6 exposes the exception type but keeps its message internal.
            let message = Mirror(reflecting: error).descendant("message") as? String
            return try jsonResponse(
                OpenAIErrorResponse(
                    message: message ?? "Chat template rejected the request.",
                    type: "invalid_request_error"),
                status: .badRequest
            )
        } catch is Jinja.JinjaError {
            return try jsonResponse(
                OpenAIErrorResponse(
                    message: "Chat template rejected the request.",
                    type: "invalid_request_error"),
                status: .badRequest
            )
        } catch CBv2KVError.capacityExhausted(let needed, let available) {
            if MLXCBv2ServerEngineError.isTemporaryCapacityRejection(
                needed: needed, available: available)
            {
                return try retryableBusyResponse()
            }
            return try contextLengthResponse(
                "The request exceeds the KV admission capacity of "
                    + "\(MLXCBv2ServerEngineError.capacityInMiB(available)).")
        } catch let error as MLXCBv2ServerEngineError {
            if case .contextLengthExceeded = error {
                return try contextLengthResponse(error.localizedDescription)
            }
            if error.isRetryableBusy {
                return try retryableBusyResponse()
            }
            return try jsonResponse(
                OpenAIErrorResponse(message: error.localizedDescription),
                status: .internalServerError)
        } catch CBv2MultimodalError.spanTooLong(let tokens, let limit) {
            return try jsonResponse(
                OpenAIErrorResponse(
                    message:
                        "A media span uses \(tokens) tokens, exceeding the \(limit)-token span limit.",
                    type: "invalid_request_error"),
                status: .badRequest)
        } catch CBv2MultimodalError.invalidSpans {
            return try jsonResponse(
                OpenAIErrorResponse(
                    message: "The request contains invalid media spans.",
                    type: "invalid_request_error"),
                status: .badRequest)
        } catch CBv2MultimodalError.unsupportedModel, CBv2MultimodalError.unsupportedBackend {
            return try jsonResponse(
                OpenAIErrorResponse(
                    message: "The selected model or backend cannot process this media.",
                    type: "invalid_request_error"),
                status: .badRequest)
        } catch {
            logUnhandled(error, request: request, context: context)
            return try jsonResponse(
                OpenAIErrorResponse(message: "Internal server error"), status: .internalServerError)
        }
    }

    private func contextLengthResponse(_ message: String) throws -> Response {
        try jsonResponse(
            OpenAIErrorResponse(
                message: message, type: "invalid_request_error", code: "context_length_exceeded"),
            status: .badRequest)
    }

    private func retryableBusyResponse() throws -> Response {
        var response = try jsonResponse(
            OpenAIErrorResponse(
                message: MLXCBv2ServerEngineError.retryableBusyMessage,
                code: MLXCBv2ServerEngineError.retryableBusyCode),
            status: .serviceUnavailable)
        response.headers[.retryAfter] = "5"
        return response
    }

    private func logUnhandled(_ error: any Error, request: Request, context: BasicRequestContext) {
        let path = context.endpointPath ?? request.uri.path
        let type = String(describing: Swift.type(of: error))
        // Arbitrary error descriptions may embed model input. Keep only the numeric error code.
        let description = "Unexpected error (code \((error as NSError).code))"
        let line =
            "mlx-server: unhandled error on \(request.method.rawValue) \(path): \(type): \(description)"
        let sanitized = line.components(
            separatedBy: CharacterSet.controlCharacters.union(.newlines)
        )
        .joined(separator: " ")
        try? FileHandle.standardError.write(contentsOf: Data((sanitized + "\n").utf8))
    }
}

/// Requires `Authorization: Bearer <key>` or `x-api-key: <key>` on every route
/// except OPTIONS and GET /health, /v1/health. Comparison is constant-time.
struct ServerAPIKeyMiddleware: RouterMiddleware {
    private let expected: [UInt8]

    init(apiKey: String) {
        expected = Array(apiKey.utf8)
    }

    func handle(
        _ request: Request,
        context: BasicRequestContext,
        next: (Request, BasicRequestContext) async throws -> Response
    ) async throws -> Response {
        if Self.isExempt(request) || isAuthorized(request) {
            return try await next(request, context)
        }
        var response = try jsonResponse(
            OpenAIErrorResponse(
                message: "Invalid API key", type: "invalid_request_error",
                code: "invalid_api_key"),
            status: .unauthorized)
        response.headers[.wwwAuthenticate] = "Bearer"
        return response
    }

    static func isExempt(_ request: Request) -> Bool {
        if request.method == .options { return true }
        guard request.method == .get else { return false }
        let path = request.uri.path
        return path == "/health" || path == "/v1/health"
    }

    func isAuthorized(_ request: Request) -> Bool {
        var matched = false
        if let header = request.headers[.authorization] {
            let parts = header.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: true)
            if parts.count == 2, parts[0].lowercased() == "bearer" {
                let token = parts[1].trimmingCharacters(in: .whitespaces)
                matched = Self.constantTimeEquals(Array(token.utf8), expected) || matched
            }
        }
        // Hummingbird does not re-export HTTPField, so match the custom name by value.
        for field in request.headers where field.name.canonicalName == "x-api-key" {
            let token = field.value.trimmingCharacters(in: .whitespaces)
            matched = Self.constantTimeEquals(Array(token.utf8), expected) || matched
        }
        return matched
    }

    /// Time depends only on the longer length, never on where bytes differ.
    static func constantTimeEquals(_ lhs: [UInt8], _ rhs: [UInt8]) -> Bool {
        var difference = UInt64(truncatingIfNeeded: lhs.count ^ rhs.count)
        for index in 0 ..< max(lhs.count, rhs.count) {
            let left = index < lhs.count ? lhs[index] : 0
            let right = index < rhs.count ? rhs[index] : 0
            difference |= UInt64(left ^ right)
        }
        return difference == 0
    }
}

/// Reads the whole request body, refusing one larger than `limit` bytes.
private func collectBody(_ request: Request, upTo limit: Int) async throws -> Data {
    if let declared = request.headers[.contentLength].flatMap({ Int($0) }), declared > limit {
        throw MultipartFormError.bodyTooLarge(limit: limit)
    }
    var data = Data()
    for try await buffer in request.body {
        guard data.count + buffer.readableBytes <= limit else {
            throw MultipartFormError.bodyTooLarge(limit: limit)
        }
        data.append(contentsOf: buffer.readableBytesView)
    }
    return data
}

private func jsonResponse<T: Encodable>(
    _ value: T,
    status: HTTPResponse.Status = .ok
) throws -> Response {
    let data = try JSONEncoder.openAIServer.encode(value)
    return Response(
        status: status,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(bytes: data))
    )
}

/// Non-streaming soft reasoning window observability. SSE headers leave
/// before the finisher can run, so streams carry the flag in usage only.
private func reasoningWindowHeaders(
    _ response: Response, finisherTriggered: Bool, windowTokens: Int?
) -> Response {
    var response = response
    if finisherTriggered, let name = HTTPFields.Element.Name("X-Libraxis-Reasoning-Finisher") {
        response.headers[name] = "triggered"
    }
    if let windowTokens, let name = HTTPFields.Element.Name("X-Libraxis-Reasoning-Window") {
        response.headers[name] = String(windowTokens)
    }
    return response
}

private func textResponse(_ text: String, contentType: String) -> Response {
    Response(
        status: .ok,
        headers: [.contentType: contentType],
        body: .init(byteBuffer: ByteBuffer(string: text))
    )
}

private func sseResponse(_ frames: AsyncThrowingStream<String, Error>) -> Response {
    let body = AsyncThrowingStream<ByteBuffer, Error> { continuation in
        let task = Task {
            do {
                for try await frame in frames {
                    continuation.yield(ByteBuffer(string: frame))
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in
            task.cancel()
        }
    }
    return Response(
        status: .ok,
        headers: [
            .contentType: "text/event-stream; charset=utf-8",
            .cacheControl: "no-cache",
        ],
        body: .init(asyncSequence: body)
    )
}
