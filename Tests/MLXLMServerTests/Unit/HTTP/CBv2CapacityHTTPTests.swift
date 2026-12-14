import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite(.serialized) struct CBv2CapacityHTTPTests {
        @Test(arguments: [false, true])
        func oversizedContextIsAJSONBadRequest(streaming: Bool) async throws {
            let response = try await request(
                throwing: CBv2KVError.capacityExhausted(needed: 9 << 30, available: 8 << 30),
                streaming: streaming)
            #expect(response.status == .badRequest)
            #expect(response.headers[.retryAfter] == nil)
            let error = try decodeError(response)
            #expect(error.type == "invalid_request_error")
            #expect(error.code == "context_length_exceeded")
            #expect(error.message.contains("8192.00 MiB"))
        }

        @Test func contextErrorReportsPromptAndOutputBudgets() async throws {
            let response = try await request(
                throwing: MLXCBv2ServerEngineError.contextLengthExceeded(
                    promptTokens: 30_000, maxTokens: 8_192, capacityBytes: 8 << 30),
                streaming: true)
            #expect(response.status == .badRequest)
            let error = try decodeError(response)
            #expect(error.code == "context_length_exceeded")
            #expect(error.message.contains("30000 tokens"))
            #expect(error.message.contains("8192 tokens"))
            #expect(error.message.contains("8192.00 MiB"))
            #expect(!error.message.contains("test-request-body"))
        }

        @Test(arguments: [false, true])
        func fullQueueIsRetryable(streaming: Bool) async throws {
            let response = try await request(
                throwing: CBv2KVError.capacityExhausted(needed: 1, available: 0),
                streaming: streaming)
            #expect(response.status == .serviceUnavailable)
            #expect(response.headers[.retryAfter] == "5")
            let error = try decodeError(response)
            #expect(error.type == "server_error")
            #expect(error.code == "server_busy")
        }

        @Test(arguments: [false, true])
        func admissionTimeoutIsRetryable(streaming: Bool) async throws {
            let diagnostic = CBv2TerminalCause.admissionTimeout.diagnostic
            let response = try await request(
                throwing: MLXCBv2ServerEngineError.terminal(.admissionTimeout, diagnostic),
                streaming: streaming)
            #expect(response.status == .serviceUnavailable)
            #expect(response.headers[.retryAfter] == "5")
            let error = try decodeError(response)
            #expect(error.type == "server_error")
            #expect(error.code == MLXCBv2ServerEngineError.retryableBusyCode)
            #expect(error.message == MLXCBv2ServerEngineError.retryableBusyMessage)
            #expect(!String(buffer: response.body).contains(diagnostic))
        }

        @Test(arguments: [false, true])
        func otherTerminalCauseStaysInternal(streaming: Bool) async throws {
            let diagnostic = CBv2TerminalCause.decodeStall.diagnostic
            let response = try await request(
                throwing: MLXCBv2ServerEngineError.terminal(.decodeStall, diagnostic),
                streaming: streaming)
            #expect(response.status == .internalServerError)
            #expect(response.headers[.retryAfter] == nil)
            let error = try decodeError(response)
            #expect(error.type == "server_error")
            #expect(error.code == nil)
            #expect(error.message == diagnostic)
        }

        @Test(arguments: [false, true])
        func engineMessageMatchingAdmissionDiagnosticStaysInternal(streaming: Bool) async throws {
            let diagnostic = CBv2TerminalCause.admissionTimeout.diagnostic
            let response = try await request(
                throwing: MLXCBv2ServerEngineError.engine(diagnostic),
                streaming: streaming)
            #expect(response.status == .internalServerError)
            #expect(response.headers[.retryAfter] == nil)
            let error = try decodeError(response)
            #expect(error.type == "server_error")
            #expect(error.code == nil)
            #expect(error.message == diagnostic)
        }

        @Test func committedChatAdmissionTimeoutIsBusySSE() async throws {
            try await assertCommittedChatFailure(
                MLXCBv2ServerEngineError.terminal(
                    .admissionTimeout, CBv2TerminalCause.admissionTimeout.diagnostic),
                code: MLXCBv2ServerEngineError.retryableBusyCode,
                message: MLXCBv2ServerEngineError.retryableBusyMessage)
        }

        @Test func committedChatOtherTerminalStaysSanitizedSSE() async throws {
            try await assertCommittedChatFailure(
                MLXCBv2ServerEngineError.terminal(
                    .decodeStall, CBv2TerminalCause.decodeStall.diagnostic),
                code: "server_error",
                message: "Response generation failed")
        }

        @Test func committedResponsesAdmissionTimeoutIsBusySSE() async throws {
            let diagnostic = CBv2TerminalCause.admissionTimeout.diagnostic
            let app = MLXServerApplication.buildApplication(
                service: .init(
                    engine: StreamThenFailEngine(
                        error: MLXCBv2ServerEngineError.terminal(.admissionTimeout, diagnostic))),
                host: "127.0.0.1", port: 0)
            try await app.test(.router) { client in
                try await client.execute(
                    uri: "/v1/responses", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(
                        string: #"{"model":"fixture","stream":true,"input":"hi"}"#)
                ) { response in
                    #expect(response.status == .ok)
                    let text = String(buffer: response.body)
                    #expect(!text.contains(diagnostic))
                    #expect(text.contains("event: response.failed"))
                    #expect(!text.contains("response.completed"))
                    let frames = try sseJSONObjects(text)
                    let failure = try #require(
                        frames.last { $0["type"] as? String == "response.failed" })
                    let object = try #require(failure["response"] as? [String: Any])
                    let error = try #require(object["error"] as? [String: Any])
                    #expect(error["code"] as? String == MLXCBv2ServerEngineError.retryableBusyCode)
                    #expect(
                        error["message"] as? String == MLXCBv2ServerEngineError.retryableBusyMessage
                    )
                    #expect(object["status"] as? String == "failed")
                }
            }
        }

        @Test func unexpectedErrorReturnsJSONAndLogsOnceToStderr() async throws {
            let logURL = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString)
            try Data().write(to: logURL)
            defer { try? FileManager.default.removeItem(at: logURL) }
            let file = try FileHandle(forWritingTo: logURL)
            defer { try? file.close() }
            let saved = dup(STDERR_FILENO)
            try #require(saved >= 0)
            defer { _ = close(saved) }

            let response: TestResponse
            do {
                try #require(dup2(file.fileDescriptor, STDERR_FILENO) == STDERR_FILENO)
                defer { _ = dup2(saved, STDERR_FILENO) }
                response = try await request(throwing: UnmappedProbeError(), streaming: true)
            }

            #expect(response.status == .internalServerError)
            let error = try decodeError(response)
            #expect(error.type == "server_error")
            #expect(error.code == nil)
            #expect(error.message == "Internal server error")
            let log = try String(contentsOf: logURL, encoding: .utf8)
            let lines = log.split(whereSeparator: \.isNewline).filter {
                $0.contains("UnmappedProbeError")
            }
            #expect(lines.count == 1)
            #expect(
                lines.first?.hasPrefix("mlx-server: unhandled error on POST /v1/responses:") == true
            )
            #expect(lines.first?.contains(": UnmappedProbeError: Unexpected error (code ") == true)
            #expect(!log.contains("test-request-body"))
        }

        @Test func modelDiscoveryGetsJSONForKnownServerErrors() async throws {
            let app = MLXServerApplication.buildApplication(
                service: .init(
                    engine: PreStreamFailureEngine(
                        error: MLXCBv2ServerEngineError.missingEOSToken)), host: "127.0.0.1",
                port: 0)
            let response = try await app.test(.router) { client in
                try await client.executeRequest(
                    uri: "/v1/models", method: .get, headers: [:], body: nil)
            }
            #expect(response.status == .internalServerError)
            let error = try decodeError(response)
            #expect(error.type == "server_error")
            #expect(error.message == "The loaded model does not define an EOS token.")
        }

        @Test func oversizedMediaSpanIsAJSONBadRequest() async throws {
            let response = try await request(
                throwing: CBv2MultimodalError.spanTooLong(
                    blockTokens: 768, maxBatchedTokensPerStep: 512),
                streaming: true)
            #expect(response.status == .badRequest)
            let error = try decodeError(response)
            #expect(error.type == "invalid_request_error")
            #expect(error.message.contains("768 tokens"))
        }

        @Test(arguments: [
            BudgetCase(requested: nil, available: 100_000, expected: 100_000),
            BudgetCase(requested: nil, available: 65_536, expected: 65_536),
            BudgetCase(requested: nil, available: 9_000, expected: 9_000),
            BudgetCase(requested: nil, available: 7_000, expected: 7_000),
            BudgetCase(requested: nil, available: 256, expected: 256),
            BudgetCase(requested: nil, available: 255, expected: 255),
            BudgetCase(requested: nil, available: 0, expected: nil),
            BudgetCase(requested: 8_192, available: 7_000, expected: 8_192),
            BudgetCase(requested: 1, available: 255, expected: 1),
            BudgetCase(requested: 0, available: 0, expected: 0),
            BudgetCase(requested: nil, defaultLimit: 100, available: 256, expected: 100),
            BudgetCase(requested: nil, defaultLimit: 100, available: 99, expected: 99),
            BudgetCase(requested: nil, defaultLimit: Int.max, available: 300, expected: 300),
        ])
        func onlyTheDefaultBudgetIsClamped(test: BudgetCase) {
            let budget = MLXCBv2ServerEngine.fittingOutputTokenLimit(
                test.requested, defaultLimit: test.defaultLimit
            ) {
                #expect(test.requested == nil, "explicit limits must go directly to submit")
                return $0 <= test.available
            }
            #expect(budget == test.expected)
        }

        @Test func capacityProbeAndSubmitShareTheAdmissionBoundary() async throws {
            let model = AdmissionOnlyModel()
            let engine = EngineV2(
                model: model,
                layerKinds: [.init(attention: .full, headDim: 4, kvHeads: 1, queryHeads: 1)],
                backend: CBv2ContiguousKVBackend(config: .init(bytesCapacity: 20_000)),
                cacheProvider: model,
                admissionConfig: .init(watermarkFraction: 0.2, fixedBytesPerRequest: 160))

            // 16 bytes per token with a 160-byte request charge and 20% watermark.
            let prompt = Array(repeating: 1, count: 700)
            let defaultLimit = MLXLMServer.resolvedOutputTokenLimit(nil, environment: [:])
            let budget = MLXCBv2ServerEngine.fittingOutputTokenLimit(
                nil, defaultLimit: defaultLimit
            ) { limit in
                (try? engine.requireRequestCanEverFit(
                    promptTokenCount: prompt.count, maxTokens: limit)) != nil
            }
            #expect(budget == 290)
            #expect(engine.admissibleKVBytesCapacity == 16_000)
            try engine.requireRequestCanEverFit(
                promptTokenCount: 400, maxTokens: 90, concurrentRequests: 2)
            #expect(throws: CBv2KVError.self) {
                try engine.requireRequestCanEverFit(
                    promptTokenCount: 400, maxTokens: 91, concurrentRequests: 2)
            }
            try engine.requireRequestCanEverFit(
                promptTokenCount: prompt.count, maxTokens: #require(budget))
            #expect(throws: CBv2KVError.self) {
                _ = try engine.submit(.init(id: .init(1), promptTokens: prompt, maxTokens: 291))
            }
            await engine.shutdown()
        }

        @Test func segmentedPagedOmittedOutputPreservesFullBudgetAvoidsStarvationAndAdoptsTurn2()
            async throws
        {
            let chunk = 256
            let kinds = [CBv2LayerKind(attention: .full, headDim: 64, kvHeads: 1, queryHeads: 2)]
            let pageBytes = 2 * 1 * 16 * 64 * 2  // 4096 B/page (256 B/token, pageSize=16)
            // 512 pages (2 MiB, 8_192 tokens nominal), 5% watermark -> ~1.9 MiB admissible, 1/4 slot ~486 KiB.
            // A 2_561-token prompt (~640 KiB, > 1/4 of pool so fits(1, 4) == false) with omitted
            // max_output_tokens keeps its full un-truncated output ceiling (> 2_000 tokens), does NOT
            // lock 95% of kv_bytes_reserved up front, lets a concurrent short request finish while it is
            // still running, and still adopts Turn 2 (2_560 cached tokens) without .skippedCapacity.
            let prefixMatched = 10 * chunk
            let prompt = Array(repeating: 1, count: prefixMatched + 1)
            let model = RecurrentAdmissionFixtureModel(
                convBytes: 128, ssmBytes: 128, checkpoints: true)
            let backend = try PagedKVBackend(
                layerKinds: kinds,
                config: .init(
                    capacityBytes: 512 * pageBytes,
                    dtype: .bfloat16,
                    maxPrefillChunk: chunk,
                    nominalMaxSequenceLength: 8192,
                    segmentSizeBytes: 32 * pageBytes,
                    layerDTypes: [.bfloat16]))
            let prefillReady = DispatchSemaphore(value: 0)
            let engine = EngineV2(
                model: model,
                layerKinds: kinds,
                backend: backend,
                cacheProvider: CBv2LayerCacheBank(caches: backend.makeLayerCaches()),
                sampler: CBv2GreedySampler(),
                schedulerConfig: .init(
                    maxConcurrentRequests: 4,
                    maxBatchedTokensPerStep: chunk,
                    prefillChunkSize: chunk,
                    maxWaiting: 8,
                    enablePrefixCache: true),
                admissionConfig: .init(watermarkFraction: 0.05, elementBytes: 2),
                hybridPrefixCache: .init(
                    maximumBytes: 2 << 20, modelID: "fixture",
                    promptContractID: "fixture-template", buildID: "fixture-build",
                    permitsPagedStorage: true))
            #expect(!engine.reservesFullSequenceTokens)
            #expect(
                (try? engine.requireRequestCanEverFit(
                    promptTokenCount: prompt.count, maxTokens: 1, concurrentRequests: 4)) == nil)

            let turn1Budget = try #require(
                MLXCBv2ServerEngine.fittingOutputTokenLimit(
                    nil,
                    defaultLimit: 262_144 - prompt.count
                ) { limit in
                    (try? engine.requireRequestCanEverFit(
                        promptTokenCount: prompt.count, maxTokens: limit)) != nil
                })
            // Output budget reaches the exact pool/allocator ceiling (no 1/slots truncation):
            // turn1Budget + 1 must fail requireRequestCanEverFit.
            #expect(turn1Budget > 1_500)
            #expect(
                (try? engine.requireRequestCanEverFit(
                    promptTokenCount: prompt.count, maxTokens: turn1Budget + 1)) == nil)

            var turn1Request = CBv2Request(
                id: .init(1), promptTokens: prompt, maxTokens: turn1Budget,
                stopTokens: [0], cacheSalt: "konrad", prefixCacheReceiptID: .init(101))
            turn1Request.onPrefillCompleted = { _ in prefillReady.signal() }
            let turn1Stream = try engine.submit(turn1Request)
            let turn1Task = Task { () -> (CBv2FinishReason?, CBv2Usage?) in
                for await event in turn1Stream {
                    if case .finished(let reason, let usage) = event {
                        return (reason, usage)
                    }
                }
                return (nil, nil)
            }

            let signaled = await withCheckedContinuation { continuation in
                DispatchQueue.global().async {
                    continuation.resume(
                        returning: prefillReady.wait(timeout: .now() + 10) == .success)
                }
            }
            #expect(signaled)
            // Turn 1 only reserved its computed prompt (~1/3 of pool), NOT 95% upfront.
            let reservedAfterPrefill = engine.capacity().kvBytesReserved
            #expect(reservedAfterPrefill > 0)
            #expect(reservedAfterPrefill < engine.admissibleKVBytesCapacity * 2 / 3)

            // Concurrent short request must run and FINISH while Turn 1 is still active.
            let shortStream = try engine.submit(.init(
                id: .init(2), promptTokens: [2, 3, 4, 5], maxTokens: 2,
                stopTokens: [99], cacheSalt: "other", prefixCacheReceiptID: .init(102)))
            var shortReason: CBv2FinishReason?
            for await event in shortStream {
                if case .finished(let reason, _) = event {
                    shortReason = reason
                }
            }
            #expect(shortReason == .length)

            model.setEmitZero(true)
            let (turn1Reason, _) = await turn1Task.value
            #expect(turn1Reason == .stop)

            let cache = try #require(engine.hybridPrefixCache)
            let deadline = Date().addingTimeInterval(5)
            while cache.stats.entries == 0 && Date() < deadline {
                try await Task.sleep(for: .milliseconds(10))
            }
            #expect(cache.stats.entries == 1)

            // Turn 2 with omitted maxTokens (full ceiling) adopts the 1_024-token prefix.
            model.setEmitZero(false)
            let turn2Prompt = prompt + [9]
            let turn2Budget = try #require(
                MLXCBv2ServerEngine.fittingOutputTokenLimit(
                    nil,
                    defaultLimit: 262_144 - turn2Prompt.count
                ) { limit in
                    (try? engine.requireRequestCanEverFit(
                        promptTokenCount: turn2Prompt.count, maxTokens: limit)) != nil
                })
            // Output budget on Turn 2 reaches the exact pool ceiling as well.
            #expect(turn2Budget > 1_500)
            #expect(
                (try? engine.requireRequestCanEverFit(
                    promptTokenCount: turn2Prompt.count, maxTokens: turn2Budget + 1)) == nil)
            let turn2PrefillReady = DispatchSemaphore(value: 0)
            var turn2Request = CBv2Request(
                id: .init(3), promptTokens: turn2Prompt, maxTokens: turn2Budget,
                stopTokens: [0], cacheSalt: "konrad", prefixCacheReceiptID: .init(103))
            turn2Request.onPrefillCompleted = { _ in
                turn2PrefillReady.signal()
            }
            let turn2Stream = try engine.submit(turn2Request)
            _ = await withCheckedContinuation { continuation in
                DispatchQueue.global().async {
                    continuation.resume(
                        returning: turn2PrefillReady.wait(timeout: .now() + 10) == .success)
                }
            }
            model.setEmitZero(true)

            var turn2Outcome: CBv2PrefixCacheOutcome?
            var turn2Saved = 0
            for await event in turn2Stream {
                if case .finished(_, let usage) = event {
                    turn2Outcome = usage.prefixCacheOutcome
                    turn2Saved = usage.prefixCachePrefillTokensSaved
                }
            }
            #expect(turn2Outcome == .hit)
            #expect(turn2Saved == prefixMatched)
            #expect(engine.runtimeTelemetrySnapshot().prefixCacheHits == 1)
            #expect(engine.runtimeTelemetrySnapshot().prefixCacheSavedTokens == prefixMatched)

            await engine.shutdown()
        }

        struct BudgetCase: Sendable {
            let requested: Int?
            var defaultLimit: Int?
            let available: Int
            let expected: Int?
        }

        private func request(throwing error: any Error, streaming: Bool) async throws
            -> TestResponse
        {
            let app = MLXServerApplication.buildApplication(
                service: .init(engine: PreStreamFailureEngine(error: error)), host: "127.0.0.1",
                port: 0)
            return try await app.test(.router) { client in
                try await client.executeRequest(
                    uri: "/v1/responses", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(
                        string:
                            #"{"model":"fixture","stream":\#(streaming),"input":"test-request-body"}"#
                    ))
            }
        }

        private func decodeError(_ response: TestResponse) throws -> OpenAIErrorResponse.Payload {
            #expect(response.headers[.contentType] == "application/json")
            return try JSONDecoder().decode(
                OpenAIErrorResponse.self, from: Data(buffer: response.body)
            )
            .error
        }

        private func assertCommittedChatFailure(
            _ error: MLXCBv2ServerEngineError, code: String, message: String
        ) async throws {
            let diagnostic: String
            if case .terminal(_, let text) = error {
                diagnostic = text
            } else {
                diagnostic = error.localizedDescription
            }
            let app = MLXServerApplication.buildApplication(
                service: .init(engine: StreamThenFailEngine(error: error)), host: "127.0.0.1",
                port: 0)
            try await app.test(.router) { client in
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"],
                    body: ByteBuffer(
                        string:
                            #"{"model":"fixture","stream":true,"messages":[{"role":"user","content":"hi"}]}"#
                    )
                ) { response in
                    #expect(response.status == .ok)
                    let text = String(buffer: response.body)
                    #expect(!text.contains(diagnostic))
                    #expect(
                        !text.contains("[DONE]"),
                        "failed generation is not a successful completion")
                    let frames = try sseJSONObjects(text)
                    let failure = try #require(frames.last)
                    let detail = try #require(failure["error"] as? [String: Any])
                    #expect(detail["code"] as? String == code)
                    #expect(detail["message"] as? String == message)
                    let choices = try #require(failure["choices"] as? [[String: Any]])
                    #expect(choices.first?["finish_reason"] as? String == "error")
                }
            }
        }

        private func sseJSONObjects(_ text: String) throws -> [[String: Any]] {
            try text.components(separatedBy: "\n")
                .filter { $0.hasPrefix("data: ") && $0 != "data: [DONE]" }
                .map {
                    try #require(
                        JSONSerialization.jsonObject(with: Data($0.dropFirst(6).utf8))
                            as? [String: Any])
                }
        }

    }
}

private struct UnmappedProbeError: LocalizedError {
    var errorDescription: String? { "Engine rejected input:\ntest-request-body" }
}

private struct StreamThenFailEngine: MLXServerEngine {
    let error: any Error

    func availableModels() async throws -> [MLXServerModel] { [.init(id: "fixture")] }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        AsyncThrowingStream { continuation in
            continuation.yield(.parsed(.init(content: "partial", reasoningContent: nil)))
            continuation.finish(throwing: error)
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

private struct PreStreamFailureEngine: MLXServerEngine {
    let error: any Error

    func availableModels() async throws -> [MLXServerModel] { throw error }
    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        throw error
    }
    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { throw error }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse { throw error }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        throw error
    }
}

private final class AdmissionOnlyModel: CBv2SteppableModel, CBv2LayerCacheProvider {
    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        fatalError("The admission test must not execute a model.")
    }

    func layerCaches(rowStates: [[CBv2SequenceKV?]]) -> [CBv2AttendingLayerCache] {
        fatalError("The admission test must not allocate cache arrays.")
    }
}

private final class RecurrentAdmissionFixtureModel: CBv2RecurrentSteppableModel {
    let cbv2Capabilities: CBv2ModelCapabilities
    let recurrentStateSpec: CBv2RecurrentStateSpec?
    private let lock = NSLock()
    private var emitZero = false

    init(convBytes: Int, ssmBytes: Int, checkpoints: Bool) {
        var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        capabilities.supportsRecurrentCheckpointReuse = checkpoints
        capabilities.supportsPagedKV = true
        capabilities.requiresNativePagedKV = true
        self.cbv2Capabilities = capabilities
        let convElems = max(1, convBytes / (3 * 4))
        let ssmElems = max(1, ssmBytes / (3 * 4))
        self.recurrentStateSpec = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0,
                convShape: [1, 1, convElems], convDType: .float32,
                ssmShape: [1, 1, 1, ssmElems], ssmDType: .float32)
        ])
    }

    func setEmitZero(_ enabled: Bool) {
        lock.withLock { emitZero = enabled }
    }

    func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
        preconditionFailure("fixture requires recurrent forward")
    }

    func forward(
        tokens: MLXArray, caches: [CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        let batch = tokens.dim(0)
        let seqLen = tokens.dim(1)
        let q = MLXArray.zeros([batch, 2, seqLen, 64], dtype: .bfloat16)
        let kv = MLXArray.zeros([batch, 1, seqLen, 64], dtype: .bfloat16)
        for cache in caches {
            _ = cache.updateAndAttend(queries: q, keys: kv, values: kv, scale: 1, sinks: nil)
        }
        let spec = recurrentStateSpec!.layers[0]
        for evaluation in recurrentState {
            let prev = evaluation.inputState(modelLayerIndex: 0)
            let conv = (prev?.conv ?? MLXArray.zeros(spec.convShape, dtype: .float32)) + 1
            let ssm = (prev?.ssm ?? MLXArray.zeros(spec.ssmShape, dtype: .float32)) + 1
            try! evaluation.stage(modelLayerIndex: 0, conv: conv, ssm: ssm)
        }
        let token0 = lock.withLock { emitZero }
        let logits: [Float] = token0 ? [1, 0] : [0, 1]
        return broadcast(MLXArray(logits).reshaped(1, 1, 2), to: [batch, seqLen, 2])
    }
}
