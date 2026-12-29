// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

public enum ReasoningParserFormat: String, Codable, Sendable, CaseIterable {
    case none
    case deepseekR1 = "deepseek_r1"
    case qwen3
    case harmony
    case gemma4
    case mistral5

    /// Mistral 5 thinking markers. `[TOOL_CALLS]` ends reasoning and stays in the answer.
    static let mistral5Reasoning = ReasoningConfig(
        startDelimiter: "[THINK]",
        endDelimiter: "[/THINK]",
        promptStrategy: .alwaysOn,
        isSpecialToken: true,
        implicitEndDelimiters: ["[TOOL_CALLS]"]
    )

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")

        switch raw {
        case "none", "off", "disabled":
            self = .none
        case "deepseek_r1", "deepseek", "r1", "think":
            self = .deepseekR1
        case "qwen3", "qwen":
            self = .qwen3
        case "harmony", "gpt_oss", "openai_harmony":
            self = .harmony
        case "gemma4", "gemma_4", "gemma":
            self = .gemma4
        case "mistral5", "mistral_5":
            self = .mistral5
        default:
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported reasoning parser '\(raw)'"
            )
        }
    }
}

public struct ParsedReasoning: Sendable, Equatable {
    public var content: String
    public var reasoningContent: String?

    public init(content: String, reasoningContent: String?) {
        self.content = content
        self.reasoningContent = reasoningContent
    }
}

public struct ReasoningParser: Sendable {
    public var format: ReasoningParserFormat

    public init(format: ReasoningParserFormat) {
        self.format = format
    }

    public func parse(_ text: String) -> ParsedReasoning {
        switch format {
        case .none:
            return .init(content: text, reasoningContent: nil)
        case .deepseekR1, .qwen3:
            return parseThinkTags(text)
        case .mistral5:
            let markers = ReasoningParserFormat.mistral5Reasoning
            return parseThinkTags(
                text, opening: markers.startDelimiter, closing: markers.endDelimiter,
                implicitEndDelimiters: markers.implicitEndDelimiters)
        case .harmony:
            return parseHarmony(text)
        case .gemma4:
            return parseGemma4(text)
        }
    }

    /// Implicit end delimiters close a block but stay in the content.
    private func parseThinkTags(
        _ text: String,
        opening: String = "<think>",
        closing: String = "</think>",
        implicitEndDelimiters: [String] = []
    ) -> ParsedReasoning {
        let effectiveImplicit = implicitEndDelimiters.filter {
            !$0.isEmpty && $0 != opening && $0 != closing
        }
        var remaining = text
        var reasoning: [String] = []

        // Handle an unambiguous orphan closing marker before the first opening marker,
        // unless an implicit content marker (e.g. `[TOOL_CALLS]`) precedes it.
        if let firstClose = remaining.range(of: closing),
            remaining.range(of: opening).map({ firstClose.lowerBound < $0.lowerBound }) ?? true,
            firstRange(
                ofAny: effectiveImplicit, in: remaining,
                range: remaining.startIndex ..< firstClose.lowerBound) == nil
        {
            reasoning.append(String(remaining[..<firstClose.lowerBound]))
            remaining.removeSubrange(remaining.startIndex ..< firstClose.upperBound)
        }

        while let start = remaining.range(of: opening) {
            guard
                let end = firstRange(
                    ofAny: [closing] + effectiveImplicit, in: remaining,
                    range: start.upperBound ..< remaining.endIndex)
            else {
                // A length stop can leave a generated or prompt-seeded block
                // open. Its remainder is reasoning, never answer content.
                reasoning.append(String(remaining[start.upperBound...]))
                remaining.removeSubrange(start.lowerBound ..< remaining.endIndex)
                break
            }
            reasoning.append(String(remaining[start.upperBound ..< end.lowerBound]))
            let contentStart = remaining[end] == closing ? end.upperBound : end.lowerBound
            remaining.removeSubrange(start.lowerBound ..< contentStart)
        }

        let reasoningText = reasoning.joined(separator: "\n").trimmedForReasoning
        return .init(
            content: remaining.trimmedForReasoning,
            reasoningContent: reasoningText.isEmpty ? nil : reasoningText
        )
    }

    private func parseGemma4(_ text: String) -> ParsedReasoning {
        if StreamingGemma4ReasoningParser.reopenedThoughtsEnabled {
            var parser = StreamingGemma4ReasoningParser()
            let pieces = parser.parse(text) + parser.finish()
            let reasoning = pieces.compactMap(\.reasoningContent).joined().trimmedForReasoning
            return .init(
                content: pieces.map(\.content).joined().trimmedForReasoning,
                reasoningContent: reasoning.isEmpty ? nil : reasoning)
        }
        let channelOpen = "<|channel>"
        let channelClose = "<channel|>"
        let thoughtPrefix = "thought\n"
        let trailingMarkers = ["<turn|>", "<eos>"]

        guard let closeRange = text.range(of: channelClose) else {
            // No close marker -- check for an unclosed thinking block
            var remaining = text
            if let openRange = remaining.range(of: channelOpen) {
                var thinking = String(remaining[openRange.upperBound...])
                if thinking.hasPrefix(thoughtPrefix) {
                    thinking = String(thinking.dropFirst(thoughtPrefix.count))
                }
                let r = thinking.trimmedForReasoning
                return .init(content: "", reasoningContent: r.isEmpty ? nil : r)
            }
            // Strip bare thought\n prefix
            if remaining.hasPrefix(thoughtPrefix) {
                remaining = String(remaining.dropFirst(thoughtPrefix.count))
            }
            return .init(content: remaining.trimmedForReasoning, reasoningContent: nil)
        }

        var thinkingBlock = String(text[..<closeRange.lowerBound])
        var answer = String(text[closeRange.upperBound...])

        if let openRange = thinkingBlock.range(of: channelOpen) {
            thinkingBlock = String(thinkingBlock[openRange.upperBound...])
        }
        if thinkingBlock.hasPrefix(thoughtPrefix) {
            thinkingBlock = String(thinkingBlock.dropFirst(thoughtPrefix.count))
        }

        for marker in trailingMarkers {
            answer = answer.replacingOccurrences(of: marker, with: "")
        }

        let r = thinkingBlock.trimmedForReasoning
        return .init(
            content: answer.trimmedForReasoning,
            reasoningContent: r.isEmpty ? nil : r
        )
    }

    private func parseHarmony(_ text: String) -> ParsedReasoning {
        let channelMarker = "<|channel|>"
        let messageMarker = "<|message|>"
        let endMarkers = ["<|end|>", "<|return|>", "<|call|>"]
        var final: [String] = []
        var analysis: [String] = []
        var cursor = text.startIndex

        while let channelStart = text.range(of: channelMarker, range: cursor ..< text.endIndex) {
            let channelNameStart = channelStart.upperBound
            guard
                let messageStart = text.range(
                    of: messageMarker,
                    range: channelNameStart ..< text.endIndex
                )
            else { break }

            let channel = String(text[channelNameStart ..< messageStart.lowerBound])
            let contentStart = messageStart.upperBound
            let contentEnd = firstRange(
                ofAny: endMarkers, in: text, range: contentStart ..< text.endIndex)
            let messageEnd = contentEnd?.lowerBound ?? text.endIndex
            let content = String(text[contentStart ..< messageEnd]).removingHarmonyRoleMarkers

            switch channel {
            case "analysis":
                analysis.append(content)
            case "final":
                final.append(content)
            default:
                break
            }

            cursor = contentEnd?.upperBound ?? text.endIndex
        }

        if final.isEmpty && analysis.isEmpty {
            return .init(content: text, reasoningContent: nil)
        }

        let reasoningText = analysis.joined(separator: "\n").trimmedForReasoning
        return .init(
            content: final.joined(separator: "\n").trimmedForReasoning,
            reasoningContent: reasoningText.isEmpty ? nil : reasoningText
        )
    }
}
