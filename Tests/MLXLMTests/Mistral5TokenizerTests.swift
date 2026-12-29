import Foundation
import MLXHuggingFace
import MLXLMCommon
import Testing
import Tokenizers

/// Token ids recorded from the reference tokenizer for the converted Nano folder.
struct Mistral5TokenizerTests {
    struct Reference: Decodable {
        struct Plain: Decodable {
            let text: String
            let ids: [Int]
        }
        struct Chat: Decodable {
            let messages: [[String: String]]
            let reasoning_effort: String
            let ids: [Int]
        }
        let plain: [Plain]
        let chat: [Chat]
    }

    static let environment = ProcessInfo.processInfo.environment
    static let model = URL(
        fileURLWithPath: environment["MISTRAL5_MODEL"] ?? "/Volumes/ML-FT/mistral5-nano-mlx")
    static let reference = URL(
        fileURLWithPath: environment["MISTRAL5_FIXTURES"]
            ?? "/Volumes/ML-FT/mistral5-oracle/fixtures"
    ).appendingPathComponent("tokenizer.json")
    static let available =
        FileManager.default.fileExists(
            atPath: model.appendingPathComponent("tokenizer.json").path)
        && FileManager.default.fileExists(atPath: reference.path)

    @Test(.enabled(if: available))
    func matchesReferenceIds() async throws {
        let expected = try JSONDecoder().decode(
            Reference.self, from: Data(contentsOf: Self.reference))
        let tokenizer = try await #huggingFaceTokenizerLoader().load(from: Self.model)
        for sample in expected.plain {
            let ids = tokenizer.encode(text: sample.text, addSpecialTokens: false)
            #expect(ids == sample.ids, "\(sample.text)")
            #expect(tokenizer.decode(tokenIds: sample.ids, skipSpecialTokens: false) == sample.text)
        }
        for sample in expected.chat {
            let ids = try tokenizer.applyChatTemplate(
                messages: sample.messages, tools: nil,
                additionalContext: ["reasoning_effort": sample.reasoning_effort])
            #expect(ids == sample.ids, "\(sample.reasoning_effort)")
        }
    }
}
