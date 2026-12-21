// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

/// Thought-marker protocol a soft reasoning window can finish.
enum ReasoningWindowFamily: String, Sendable { case qwen3, qwenTagged, gemma4, harmony }

/// Per-family soft reasoning windows for the CBv2 serving path. A window
/// never masks logits; it only finishes a thought that outgrew its tier.
enum ReasoningWindowPolicy {
    static func isEnabled(environment: [String: String]) -> Bool {
        guard let raw = environment["MLX_SERVER_REASONING_WINDOW"]?.lowercased() else {
            return true
        }
        return !["0", "false", "off", "no"].contains(raw)
    }

    static func answerReserve(maxTokens: Int) -> Int {
        min(4096, max(0, maxTokens) / 4)
    }

    static func tierTokens(effort: String, environment: [String: String]) -> Int? {
        let effort = effort.lowercased()
        let defaultValue: Int
        switch effort {
        case "minimal": defaultValue = 1024
        case "low": defaultValue = 2048
        case "medium": defaultValue = 8192
        case "high": defaultValue = 32768
        case "xhigh", "max": defaultValue = 65536
        default: return nil
        }
        let key = "MLX_SERVER_REASONING_WINDOW_\(effort.uppercased())"
        guard let raw = environment[key], let value = Int(raw), value >= 0 else {
            return defaultValue
        }
        return value
    }

    static func softWindow(effort: String, maxTokens: Int, environment: [String: String]) -> Int? {
        guard let tier = tierTokens(effort: effort, environment: environment) else { return nil }
        return min(tier, max(0, maxTokens - answerReserve(maxTokens: maxTokens)))
    }

    static func graceTokens(maxTokens: Int, environment: [String: String]) -> Int {
        let configured =
            environment["MLX_SERVER_REASONING_WINDOW_GRACE"].flatMap { Int($0) }
            ?? CBv2ReasoningWindow.maximumGraceTokens
        let clamped = min(max(0, configured), CBv2ReasoningWindow.maximumGraceTokens)
        return min(clamped, answerReserve(maxTokens: maxTokens) / 4)
    }

    static func minOutputTokensForReasoning(environment: [String: String]) -> Int {
        guard let raw = environment["MLX_SERVER_REASONING_MIN_OUTPUT_TOKENS"],
            let value = Int(raw), value >= 0
        else { return 128 }
        return value
    }

    /// First match wins. Live local checkpoints often have no `reasoningConfig`,
    /// so the concrete model type is checked before any configuration.
    static func family(
        model: any LanguageModel, configuration: ModelConfiguration,
        reasoningParser: ReasoningParserFormat?
    ) -> ReasoningWindowFamily? {
        if model is any Qwen4ExpMTPTargeting || model is MLXLLM.Qwen4ExpModel
            || model is MLXLLM.Qwen4ExpTextModel || model is MLXVLM.Qwen4Exp
            || model is MLXLLM.Qwen35Model || model is MLXLLM.Qwen35TextModel
            || model is MLXLLM.Qwen35MoEModel || model is MLXVLM.Qwen35
            || model is MLXVLM.Qwen35MoE || model is MLXLLM.PrismHadamardQwen35TextModel
            || model is MLXVLM.PrismHadamardQwen35 || model is MLXLLM.Qwen3NextModel
            || model is MLXVLM.Qwen3VL || model is MLXVLM.Qwen3VLMoE
        {
            return .qwenTagged
        }
        if model is MLXLLM.Qwen3Model || model is MLXLLM.Qwen3MoEModel { return .qwen3 }
        if model is MLXLLM.Gemma4TextModel || model is MLXLLM.Gemma4Model
            || model is MLXVLM.Gemma4 || model is MLXVLM.Gemma4Unified
        {
            return .gemma4
        }
        if model is MLXLLM.GPTOSSModel { return .harmony }

        switch reasoningParser {
        case .some(.gemma4): return .gemma4
        case .some(.harmony): return .harmony
        case .some(.qwen3), .some(.deepseekR1): return .qwenTagged
        default: break
        }

        guard let config = configuration.reasoningConfig else { return nil }
        if config.startDelimiter == "<think>", config.endDelimiter == "</think>" {
            return config == QwenReasoningProtocol.qwen3 ? .qwen3 : .qwenTagged
        }
        if config.startDelimiter == "<|channel>", config.endDelimiter == "<channel|>" {
            return .gemma4
        }
        if config.startDelimiter.hasPrefix("<|channel|>analysis") { return .harmony }
        return nil
    }

    static func window(
        effort: String?,
        family: ReasoningWindowFamily?,
        tokenizer: any MLXLMCommon.Tokenizer,
        promptTokens: [Int],
        maxTokens: Int,
        stopTokens: Set<Int>,
        environment: [String: String]
    ) -> CBv2ReasoningWindow? {
        let familyName = family?.rawValue ?? "unknown"
        func off(_ reason: String) -> CBv2ReasoningWindow? {
            OffLog.shared.once(family: familyName, reason: reason)
            return nil
        }
        guard isEnabled(environment: environment) else { return off("disabled") }
        guard let effort = effort?.lowercased(), effort != "none" else {
            return off("effort_none")
        }
        guard
            let rawSoftWindow = softWindow(
                effort: effort, maxTokens: maxTokens, environment: environment)
        else { return off("effort_unknown") }
        guard let family else { return off("family_unknown") }

        let markers = Markers(family)
        guard let openIDs = compile(markers.open, tokenizer: tokenizer),
            let closeIDs = compile(markers.close, tokenizer: tokenizer),
            let beforeIDs = compile(markers.beforeClose, tokenizer: tokenizer),
            let afterIDs = compile(markers.afterClose, tokenizer: tokenizer)
        else { return off("marker_unresolved") }
        let implicitIDs = markers.implicitEnds.compactMap { compile($0, tokenizer: tokenizer) }
        let finisherTokens = beforeIDs + closeIDs + afterIDs
        guard !finisherTokens.contains(where: { stopTokens.contains($0) }) else {
            return off("finisher_stop_token")
        }

        // The finisher must commit before max_tokens: shrink grace, then the window.
        let overhead = finisherTokens.count + CBv2ReasoningWindow.unicodeCompletionTokens + 2
        guard overhead <= maxTokens else { return off("max_tokens_too_small") }
        var softWindowTokens = rawSoftWindow
        var grace = graceTokens(maxTokens: maxTokens, environment: environment)
        var excess = softWindowTokens + grace + overhead - maxTokens
        if excess > 0 {
            let graceCut = min(grace, excess)
            grace -= graceCut
            excess -= graceCut
            softWindowTokens = max(0, softWindowTokens - excess)
        }

        let promptTail = tokenizer.decode(
            tokenIds: Array(promptTokens.suffix(64)), skipSpecialTokens: false)
        let startsInsideThought = ReasoningEventEmitter.promptEndsInsideReasoning(
            renderedPromptTail: promptTail,
            config: ReasoningConfig(
                startDelimiter: markers.open.text, endDelimiter: markers.close.text,
                promptStrategy: .none,
                implicitEndDelimiters: markers.implicitEnds.map(\.text)))

        do {
            return try CBv2ReasoningWindow(
                softWindowTokens: softWindowTokens,
                graceTokens: grace,
                reopenWindowTokens: min(256, softWindowTokens),
                startsInsideThought: startsInsideThought,
                openSequence: openIDs,
                closeSequences: [closeIDs] + implicitIDs,
                finisherTokens: finisherTokens,
                classifyCut: { tail in ReasoningWindowPolicy.classify(tail, tokenizer: tokenizer) })
        } catch {
            return off("invalid_window")
        }
    }

    // MARK: Markers

    private enum Part {
        case special(String)
        case text(String)
    }

    private struct Marker {
        var parts: [Part]
        var text: String {
            parts.map {
                switch $0 {
                case .special(let value), .text(let value): value
                }
            }.joined()
        }
        static func special(_ value: String) -> Marker { .init(parts: [.special(value)]) }
        static func text(_ value: String) -> Marker { .init(parts: [.text(value)]) }
    }

    private struct Markers {
        var open: Marker
        var close: Marker
        var implicitEnds: [Marker]
        var beforeClose: Marker
        var afterClose: Marker

        init(_ family: ReasoningWindowFamily) {
            switch family {
            case .qwen3:
                open = .special("<think>")
                close = .special("</think>")
                implicitEnds = [.special("<tool_call>")]
                let transition = QwenReasoningProtocol.qwen3.budgetTransition
                beforeClose = .text(transition?.beforeEndDelimiter ?? "\n\n")
                afterClose = .text(transition?.afterEndDelimiter ?? "\n\n")
            case .qwenTagged:
                open = .special("<think>")
                close = .special("</think>")
                implicitEnds = [.special("<tool_call>")]
                beforeClose = .text(
                    "\n\nI have enough context to provide a direct, complete final answer now.\n")
                afterClose = .text("\n\n")
            case .gemma4:
                open = .special("<|channel>")
                close = .special("<channel|>")
                implicitEnds = [.special("<|tool_call>")]
                beforeClose = .text(
                    "\nI have enough reasoning to provide a clear, direct final answer now.\n")
                afterClose = .text("")
            case .harmony:
                open = .init(parts: [
                    .special("<|channel|>"), .text("analysis"), .special("<|message|>"),
                ])
                close = .special("<|end|>")
                implicitEnds = []
                beforeClose = .text("\n")
                afterClose = .init(parts: [
                    .special("<|start|>"), .text("assistant"), .special("<|channel|>"),
                    .text("final"), .special("<|message|>"),
                ])
            }
        }
    }

    /// Special parts resolve to one verified token id; text parts never
    /// carry special tokens, so they cannot split one into BPE pieces.
    private static func compile(_ marker: Marker, tokenizer: any MLXLMCommon.Tokenizer)
        -> [Int]?
    {
        var ids: [Int] = []
        for part in marker.parts {
            switch part {
            case .special(let value):
                guard let id = MLXCBv2ServerEngine.atomicTokenID(value, tokenizer: tokenizer),
                    tokenizer.decode(tokenIds: [id], skipSpecialTokens: false) == value
                else { return nil }
                ids.append(id)
            case .text(let value):
                guard !value.isEmpty else { continue }
                let encoded = tokenizer.encode(text: value, addSpecialTokens: false)
                guard !encoded.isEmpty else { return nil }
                ids += encoded
            }
        }
        return ids
    }

    // MARK: Cut classifier

    private static let sentenceTerminators: Set<Character> = [
        "\n", "\r\n", ".", "!", "?", "。", "！", "？", "…",
    ]

    static func classify(
        _ tail: [Int], tokenizer: any MLXLMCommon.Tokenizer
    ) -> CBv2ReasoningWindowCut {
        let text = tokenizer.decode(tokenIds: tail, skipSpecialTokens: false)
        if text.unicodeScalars.last?.value == 0xFFFD { return .incomplete }
        var trimmed = Substring(text)
        while let last = trimmed.last, last == " " || last == "\t" {
            trimmed = trimmed.dropLast()
        }
        guard let last = trimmed.last else { return .safe }
        return sentenceTerminators.contains(last) ? .sentenceEnd : .safe
    }

    // MARK: Off log

    private final class OffLog: @unchecked Sendable {
        static let shared = OffLog()
        private let lock = NSLock()
        private var seen: Set<String> = []

        func once(family: String, reason: String) {
            let key = "\(family):\(reason)"
            let first = lock.withLock { seen.insert(key).inserted }
            guard first else { return }
            FileHandle.standardError.write(
                Data("mlx-server: reasoning_window=off family=\(family) reason=\(reason)\n".utf8))
        }
    }
}
