import Foundation
import MLXLMCommon

/// Tokenizer decorator that overrides the default chat template while forwarding
/// all encoding, decoding, and streaming detokenization directly to `base`.
struct ChatTemplateOverrideTokenizer: Tokenizer {
    let base: any Tokenizer
    let chatTemplate: String

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        base.convertIdToToken(id)
    }

    func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        base.makeStreamingDetokenizer()
    }

    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(
            messages: messages,
            chatTemplate: chatTemplate,
            tools: tools,
            additionalContext: additionalContext)
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        chatTemplate: String
    ) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, chatTemplate: chatTemplate)
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        chatTemplate: String,
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(
            messages: messages,
            chatTemplate: chatTemplate,
            tools: tools,
            additionalContext: additionalContext)
    }
}

/// TokenizerLoader decorator that wraps loaded tokenizers with `ChatTemplateOverrideTokenizer`.
struct ChatTemplateOverridingTokenizerLoader: TokenizerLoader {
    let base: any TokenizerLoader
    let chatTemplate: String

    func load(from directory: URL) async throws -> any Tokenizer {
        ChatTemplateOverrideTokenizer(
            base: try await base.load(from: directory),
            chatTemplate: chatTemplate)
    }
}
