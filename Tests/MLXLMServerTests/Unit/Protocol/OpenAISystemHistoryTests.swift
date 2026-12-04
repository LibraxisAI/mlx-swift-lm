import Foundation
import Hummingbird
import HummingbirdTesting
import Jinja
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct OpenAISystemHistoryTests {
        @Test func replayHoistsOnlyInstructionsAndKeepsCallOutputOrder() throws {
            let request = try JSONDecoder().decode(
                OpenAIResponseRequest.self,
                from: Data(
                    """
                    {
                      "model": "fixture",
                      "instructions": " top rule ",
                      "input": [
                        {"role":"user","content":"ask"},
                        {"role":"assistant","content":"checking"},
                        {"type":"function_call","name":"lookup","call_id":"a","arguments":"{}"},
                        {"role":"system","content":" replay rule "},
                        {"role":"system","content":"   "},
                        {"role":"developer","content":[{"type":"input_text","text":"developer rule"}]},
                        {"role":"system","content":"top rule"},
                        {"type":"function_call_output","call_id":"a","output":"first"},
                        {"type":"function_call","name":"lookup","call_id":"b","arguments":"{}"},
                        {"type":"function_call_output","call_id":"b","output":"second"},
                        {"role":"developer","content":"replay rule"},
                        {"role":"user","content":"continue"}
                      ]
                    }
                    """.utf8))
            let messages = request.chatCompletionRequest.messages
            #expect(
                messages.map(\.role) == [
                    .system, .user, .assistant, .assistant, .tool,
                    .assistant, .tool, .user,
                ])
            #expect(
                messages.map(\.textContent) == [
                    "top rule\n\nreplay rule\n\ndeveloper rule", "ask", "checking", "", "first", "",
                    "second",
                    "continue",
                ])
            #expect(messages.compactMap { $0.toolCalls?.first?.id } == ["a", "b"])
            #expect(messages.compactMap(\.toolCallID) == ["a", "b"])
        }

        @Test func emptyInstructionsDoNotCreateASystemTurn() {
            let user = OpenAIChatMessage(role: .user, content: .text(" hi "))
            let input = OpenAIResponseInput.messages([
                .init(role: .system, content: .text("\n \t")), user,
                .init(role: .system, content: .null), .init(role: .system, content: .parts([])),
            ])
            #expect(input.messages(instructions: " \r\n") == [user])
            #expect(OpenAIResponseInput.text(" hi ").messages(instructions: " \n") == [user])
        }

        @Test func structuredOutputSharesTheLeadingSystemWithChatHistory() throws {
            let request = try JSONDecoder().decode(
                OpenAIChatCompletionRequest.self,
                from: Data(
                    """
                    {
                      "model": "fixture",
                      "messages": [
                        {"role":"developer","name":"owner","content":" first "},
                        {"role":"user","content":"ask"},
                        {"role":"system","content":" second "},
                        {"role":"developer","content":"first"}
                      ],
                      "response_format": {"type":"json_object"}
                    }
                    """.utf8))
            let prepared = try OpenAIRequestValidation.preparedRequest(request)
            #expect(prepared.messages.map(\.role) == [.system, .user])
            #expect(prepared.messages.first?.name == "owner")
            #expect(
                prepared.messages.first?.textContent.hasPrefix(
                    "first\n\nsecond\n\nYou must respond with a single valid JSON object.") == true)
            #expect(prepared.messages.last == request.messages[1])
        }

        @Test func richSystemPartsReachTheExistingMediaAndPartValidation() throws {
            let input = OpenAIResponseInput.messages([
                .init(role: .user, content: .text("ask")),
                .init(
                    role: .system,
                    content: .parts([
                        .imageURL("fixture"), .text(" rules "), .unsupported(type: "file"),
                    ])),
            ])
            let messages = input.messages(instructions: "rules")
            #expect(
                messages.first?.content
                    == .parts([
                        .text("rules"), .imageURL("fixture"), .unsupported(type: "file"),
                    ]))
            let request = OpenAIChatCompletionRequest(model: "fixture", messages: messages)
            #expect(throws: OpenAIRequestValidationError.unsupportedContentPart(type: "file")) {
                try OpenAIRequestValidation.preparedRequest(request)
            }
        }

        @Test(arguments: ["/v1/responses", "/v1/chat/completions"], [false, true])
        func templateRejectionIsAJSONBadRequest(path: String, streaming: Bool) async throws {
            let app = MLXServerApplication.buildApplication(
                service: .init(engine: TemplateEngine()), host: "127.0.0.1", port: 0)
            try await app.test(.router) { client in
                let key = path == "/v1/responses" ? "input" : "messages"
                let body =
                    #"{"model":"fixture","stream":\#(streaming),"\#(key)":[{"role":"user","content":"reject"}]}"#
                try await client.execute(
                    uri: path, method: .post,
                    headers: [.contentType: "application/json"], body: ByteBuffer(string: body)
                ) { response in
                    #expect(response.status == .badRequest)
                    #expect(response.headers[.contentType] == "application/json")
                    let error = try JSONDecoder().decode(
                        OpenAIErrorResponse.self, from: Data(response.body.readableBytesView))
                    #expect(error.error.type == "invalid_request_error")
                    #expect(error.error.message == "Template rejected the conversation.")
                }
            }
        }

        @Test(arguments: ["/v1/responses", "/v1/chat/completions"])
        func normalizesBeforeRenderAndOtherJinjaFailuresRemainServerErrors(path: String)
            async throws
        {
            let app = MLXServerApplication.buildApplication(
                service: .init(engine: TemplateEngine()), host: "127.0.0.1", port: 0)
            try await app.test(.router) { client in
                let key = path == "/v1/responses" ? "input" : "messages"
                let chat = """
                    {"model":"fixture","\(key)":[
                        {"role":"system","content":"first"},
                        {"role":"user","content":"ask"},
                        {"role":"developer","content":"second"}]}
                    """
                try await client.execute(
                    uri: path, method: .post,
                    headers: [.contentType: "application/json"], body: ByteBuffer(string: chat)
                ) { response in
                    #expect(response.status == .ok)
                }

                let broken = #"{"model":"fixture","\#(key)":[{"role":"user","content":"broken"}]}"#
                try await client.execute(
                    uri: path, method: .post,
                    headers: [.contentType: "application/json"], body: ByteBuffer(string: broken)
                ) { response in
                    #expect(response.status == .internalServerError)
                }
            }
        }
    }
}

private struct TemplateEngine: MLXServerEngine {
    func availableModels() async throws -> [MLXServerModel] { [.init(id: "fixture")] }

    func streamChatCompletion(request: OpenAIChatCompletionRequest) async throws
        -> AsyncThrowingStream<MLXServerGenerationEvent, Error>
    {
        let template = try Template(
            """
            {% for message in messages %}
              {% if message.role == 'system' and not loop.first %}
                {{ raise_exception('System message must be at the beginning.') }}
              {% elif message.content == 'reject' %}
                {{ raise_exception('Template rejected the conversation.') }}
              {% elif message.content == 'broken' %}
                {{ range(0, 5, 0) }}
              {% endif %}
            {% endfor %}
            """)
        _ = try template.render([
            "messages": Value(any: request.messages.map { $0.templateMessage() })
        ])
        return AsyncThrowingStream { continuation in
            continuation.yield(.content("ok"))
            continuation.finish()
        }
    }

    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse { .init(tokens: []) }
    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        .init(text: "")
    }
    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        .init(tokens: [])
    }
}
