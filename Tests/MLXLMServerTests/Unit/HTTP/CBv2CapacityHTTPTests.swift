import Darwin
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite struct CBv2CapacityHTTPTests {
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

    }
}

private struct UnmappedProbeError: LocalizedError {
    var errorDescription: String? { "Engine rejected input:\ntest-request-body" }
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
