import Foundation

/// HTTP-only terminal failure framing. Never serialize an arbitrary error's
/// description: it may contain request data, paths, credentials or backend text.
enum ChatStreamFailure {
    private struct Frame: Encodable {
        let id: String
        let object = "chat.completion.chunk"
        let created: Int
        let model: String
        let choices: [OpenAIChatCompletionChunk.Choice]
        let usage: OpenAIUsage?
        let error: OpenAIErrorResponse.Payload
    }

    static func encode(
        _ error: any Error, id: String, model: String, created: Int, usage: OpenAIUsage?
    ) throws -> String {
        let (code, message) = publicFailure(for: error)
        return try ServerSentEventEncoder.encode(
            Frame(
                id: id, created: created, model: model,
                choices: [
                    .init(
                        index: 0,
                        delta: .init(role: nil, content: "", reasoningContent: nil, toolCalls: nil),
                        finishReason: "error")
                ],
                usage: usage,
                error: OpenAIErrorResponse(message: message, code: code).error))
    }

    /// Wire codes for a stream that already sent headers. Arbitrary error
    /// descriptions stay off the wire; typed admission busy is the busy contract.
    static func publicFailure(for error: any Error) -> (code: String, message: String) {
        if error as? MLXOpenAIServiceError == .multipleToolCallsNotAllowed {
            return ("tool_noncompliance", "Response generation failed")
        }
        if let error = error as? MLXCBv2ServerEngineError, error.isRetryableBusy {
            return (
                MLXCBv2ServerEngineError.retryableBusyCode,
                MLXCBv2ServerEngineError.retryableBusyMessage
            )
        }
        return ("server_error", "Response generation failed")
    }
}
