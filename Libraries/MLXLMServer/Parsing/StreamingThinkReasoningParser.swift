// Copyright © 2026 Eigen Labs Inc.

struct StreamingThinkReasoningParser: Sendable {
    private enum State: Sendable {
        case undecided
        case reasoning
        case content
    }

    private let opening: String
    private let closing: String
    /// Markers that end reasoning but stay in the content, such as a tool-call marker.
    private let implicitEndDelimiters: [String]

    private var state: State = .undecided
    private var buffer = ""

    init(
        opening: String = "<think>",
        closing: String = "</think>",
        implicitEndDelimiters: [String] = []
    ) {
        self.opening = opening
        self.closing = closing
        self.implicitEndDelimiters = implicitEndDelimiters.filter {
            !$0.isEmpty && $0 != opening && $0 != closing
        }
    }

    mutating func parse(_ chunk: String) -> [ParsedReasoning] {
        buffer += chunk
        return drain(final: false)
    }

    mutating func finish() -> [ParsedReasoning] {
        drain(final: true)
    }

    private mutating func drain(final: Bool) -> [ParsedReasoning] {
        let reasoningEnds = [closing] + implicitEndDelimiters
        var output: [ParsedReasoning] = []
        var shouldContinue = true

        while shouldContinue {
            switch state {
            case .undecided:
                let open = buffer.range(of: opening)
                let close = buffer.range(of: closing)
                let implicit = firstRange(
                    ofAny: implicitEndDelimiters, in: buffer,
                    range: buffer.startIndex ..< buffer.endIndex)
                if let implicit,
                    open.map({ implicit.lowerBound < $0.lowerBound }) ?? true,
                    close.map({ implicit.lowerBound < $0.lowerBound }) ?? true
                {
                    appendContent(String(buffer[..<implicit.upperBound]), to: &output)
                    buffer.removeSubrange(buffer.startIndex ..< implicit.upperBound)
                    state = .content
                } else if let open,
                    close.map({ open.lowerBound <= $0.lowerBound }) ?? true
                {
                    appendContent(String(buffer[..<open.lowerBound]), to: &output)
                    buffer.removeSubrange(buffer.startIndex ..< open.upperBound)
                    state = .reasoning
                } else if let close {
                    appendReasoning(String(buffer[..<close.lowerBound]), to: &output)
                    buffer.removeSubrange(buffer.startIndex ..< close.upperBound)
                    state = .content
                } else if final {
                    appendContent(buffer, to: &output)
                    buffer.removeAll(keepingCapacity: true)
                    state = .content
                } else {
                    shouldContinue = false
                }
            case .reasoning:
                if let end = firstRange(
                    ofAny: reasoningEnds, in: buffer, range: buffer.startIndex ..< buffer.endIndex)
                {
                    appendReasoning(String(buffer[..<end.lowerBound]), to: &output)
                    let contentStart = buffer[end] == closing ? end.upperBound : end.lowerBound
                    buffer.removeSubrange(buffer.startIndex ..< contentStart)
                    state = .content
                } else {
                    let reasoning = consumeSafePrefix(
                        from: &buffer,
                        preservingPotentialPrefixOfAny: reasoningEnds,
                        final: final
                    )
                    appendReasoning(reasoning, to: &output)
                    shouldContinue = false
                }
            case .content:
                if let open = buffer.range(of: opening) {
                    appendContent(String(buffer[..<open.lowerBound]), to: &output)
                    buffer.removeSubrange(buffer.startIndex ..< open.upperBound)
                    state = .reasoning
                } else {
                    let content = consumeSafePrefix(
                        from: &buffer,
                        preservingPotentialPrefixOf: opening,
                        final: final
                    )
                    appendContent(content, to: &output)
                    shouldContinue = false
                }
            }
        }

        return output
    }
}
