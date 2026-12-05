// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMServer

@Suite("Libraxis Engine V1: CLI, SSRF Media Guard & /v1/responses Parity")
struct LibraxisEngineV1AcceptanceTests {
    // 1x1 transparent PNG (67 bytes)
    private static let tinyPNGDataURI =
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="

    @Test("CLI parses --served-model-name, --batch-v2, --max-concurrency, --kv-cache-mb")
    func cliParsesEngineV1Flags() throws {
        let cmd = try MLXServerCLI.parse(
            arguments: [
                "mlx-server",
                "--model", "/tmp/local-snapshot",
                "--served-model-name", "grant-ai/Qwen3.8-27B-Abliterated-MTPLX-6bit",
                "--batch-v2",
                "--max-concurrency", "8",
                "--kv-cache-mb", "8192",
                "--port", "8105",
            ],
            environment: [:]
        )
        guard case .run(let cfg) = cmd else {
            Issue.record("Expected .run command")
            return
        }
        #expect(cfg.servedModelName == "grant-ai/Qwen3.8-27B-Abliterated-MTPLX-6bit")
        #expect(cfg.batchV2 == true)
        #expect(cfg.maxConcurrency == 8)
        #expect(cfg.kvCacheMB == 8192)
        #expect(cfg.port == 8105)
    }

    @Test("MLXServerMediaDecoder blocks remote HTTP/HTTPS/file URLs (SSRF guard) and accepts inline base64 PNG")
    func mediaDecoderSSRFAndInlinePNG() throws {
        for forbidden in [
            "https://example.com/secret.png",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
            "data:text/plain;base64,SGVsbG8=",
        ] {
            let msg = OpenAIChatMessage(
                role: .user, content: .parts([.text("check"), .imageURL(forbidden)]))
            #expect(throws: Error.self) {
                _ = try MLXServerMediaDecoder.imagesByMessage([msg])
            }
        }

        let validMsg = OpenAIChatMessage(
            role: .user, content: .parts([.text("describe"), .imageURL(Self.tinyPNGDataURI)]))
        let decoded = try MLXServerMediaDecoder.imagesByMessage([validMsg])
        #expect(decoded.count == 1)
        #expect(decoded[0].count == 1)

        // 20-image high-detail batch accepted
        let twenty = Array(
            repeating: OpenAIContentPart.imageURLDetail(Self.tinyPNGDataURI, detail: "high"),
            count: 20)
        let batchMsg = OpenAIChatMessage(role: .user, content: .parts(twenty))
        let decodedBatch = try MLXServerMediaDecoder.imagesByMessage([batchMsg])
        #expect(decodedBatch.count == 1)
        #expect(decodedBatch[0].count == 20)
        #expect(decodedBatch[0].allSatisfy { $0.detail == "high" })

        // > 64 images rejected
        let sixtyFive = Array(repeating: OpenAIContentPart.imageURL(Self.tinyPNGDataURI), count: 65)
        let tooMany = OpenAIChatMessage(role: .user, content: .parts(sixtyFive))
        #expect(throws: Error.self) {
            _ = try MLXServerMediaDecoder.imagesByMessage([tooMany])
        }
    }

    @Test("/v1/responses decodes text.format.json_schema and emits usage token details + [DONE]")
    func responsesTextFormatAndUsageDetails() async throws {
        let jsonBody = """
        {
          "model": "grant-ai/Qwen3.8-27B-Abliterated-MTPLX-6bit",
          "input": "Generate SOAP JSON",
          "stream": true,
          "reasoning": { "effort": "none" },
          "text": {
            "format": {
              "type": "json_schema",
              "name": "soap_note",
              "strict": true,
              "schema": {
                "type": "object",
                "properties": { "subjective": { "type": "string" } },
                "required": ["subjective"]
              }
            }
          }
        }
        """
        let decoded = try JSONDecoder().decode(OpenAIResponseRequest.self, from: Data(jsonBody.utf8))
        #expect(decoded.text?.format?.type == .jsonSchema)
        #expect(decoded.text?.format?.name == "soap_note")
        #expect(decoded.chatCompletionRequest.responseFormat?.type == .jsonSchema)

        let service = MLXOpenAIService(
            engine: AcceptanceStubEngine(),
            servedModelName: "grant-ai/Qwen3.8-27B-Abliterated-MTPLX-6bit"
        )
        let app = MLXServerApplication.buildApplication(service: service, host: "127.0.0.1", port: 8105)
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/v1/responses", method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: jsonBody)
            ) { response in
                #expect(response.status == .ok)
                let text = String(buffer: response.body)
                #expect(text.contains("event: response.completed"))
                #expect(text.contains("\"input_tokens_details\""))
                #expect(text.contains("\"cached_tokens\":3755"))
                #expect(text.contains("\"output_tokens_details\""))
                #expect(text.contains("\"reasoning_tokens\":14"))
                #expect(text.contains("data: [DONE]"))
                #expect(text.contains("grant-ai/Qwen3.8-27B-Abliterated-MTPLX-6bit"))
            }
        }
    }

    @Test("MLXCBv2ServerEngine clamps maxConcurrency to Qwen4 batch capability rows")
    func cbv2ClampsConcurrencyForQwen4BatchPolicy() {
        let serialQwen4 = StubQwen4BatchModel(batchedEnabled: false)
        let batchedQwen4 = StubQwen4BatchModel(batchedEnabled: true)
        let plainModel = StubPlainModel()

        #expect(
            MLXCBv2ServerEngine.effectiveMaxConcurrency(
                requested: 8, contextModel: serialQwen4, hooksModel: serialQwen4) == 1)
        #expect(
            MLXCBv2ServerEngine.effectiveMaxConcurrency(
                requested: 8, contextModel: batchedQwen4, hooksModel: batchedQwen4)
                == CBv2Qwen4BatchPolicy.maximumCandidateRows)
        #expect(
            MLXCBv2ServerEngine.effectiveMaxConcurrency(
                requested: 2, contextModel: batchedQwen4, hooksModel: batchedQwen4) == 2)
        #expect(
            MLXCBv2ServerEngine.effectiveMaxConcurrency(
                requested: 8, contextModel: plainModel, hooksModel: serialQwen4) == 1)
        #expect(
            MLXCBv2ServerEngine.effectiveMaxConcurrency(
                requested: 8, contextModel: plainModel, hooksModel: plainModel) == 8)
    }

    @Test("MLXServer.advertisedModelID strips local filesystem paths without leaking host dirs")
    func advertisedModelIDSanitizesLocalPaths() {
        #expect(
            MLXServer.advertisedModelID(
                for: "/Users/polyversai/.cache/huggingface/hub/models--libraxisai--whisper-large-v3-mlx-q8/snapshots/5d93afbef880702ff2a7f102353b133068444990"
            ) == "libraxisai/whisper-large-v3-mlx-q8")
        #expect(
            MLXServer.advertisedModelID(for: "/tmp/local-whisper-model") == "local-whisper-model")
        #expect(
            MLXServer.advertisedModelID(for: "libraxisai/whisper-large-v3-mlx-q8")
                == "libraxisai/whisper-large-v3-mlx-q8")
    }
}

private final class StubPlainModel: Module, LanguageModel, KVCacheDimensionProvider {
    var kvHeads: [Int] { [1] }
    var kvCacheStart: KVCacheStart { .deferred }
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }
}

private final class StubQwen4BatchModel: Module, LanguageModel, KVCacheDimensionProvider,
    CBv2Qwen4BatchCapabilityConfiguring
{
    var kvHeads: [Int] { [1] }
    var kvCacheStart: KVCacheStart { .deferred }
    var cbv2Qwen4BatchedAttentionEnabled: Bool
    init(batchedEnabled: Bool) { self.cbv2Qwen4BatchedAttentionEnabled = batchedEnabled }
    func cbv2ConfigureQwen4BatchedAttention(enabled: Bool) throws {
        cbv2Qwen4BatchedAttentionEnabled = enabled
    }
    func cbv2InstallQwen4BatchedAttention(enabled: Bool) throws {
        cbv2Qwen4BatchedAttentionEnabled = enabled
    }
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult { .tokens(input.text) }
}

private struct AcceptanceStubEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] {
        [.init(id: "grant-ai/Qwen3.8-27B-Abliterated-MTPLX-6bit")]
    }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(.content(#"{"subjective":"patient stable"}"#))
            continuation.yield(
                .info(
                    .init(
                        promptTokens: 3762,
                        completionTokens: 20,
                        promptTime: 0.15,
                        generationTime: 0.4,
                        stopReason: "stop",
                        cachedPromptTokens: 3755,
                        reasoningTokens: 14
                    )
                )
            )
            continuation.finish()
        }
    }

    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse { .init(text: "ok") }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse { .init(tokens: [1]) }
}
