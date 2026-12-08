import Foundation

/// Potential-based shallow-fusion vocabulary bias for the MLX Whisper decoder.
///
/// Each term earns `boost * d / L` as the decoder advances through its subword
/// spelling (with a leading space for running text and without for segment starts).
/// Control/timestamp tokens at or above `textLimit` (`<|endoftext|>`) are never
/// matched or biased, and already-masked (`-infinity`) logits stay masked.
public struct WhisperHotwordLogitProcessor: Sendable {
    private struct Node: Sendable {
        var children: [Int: Int] = [:]
        var potential: Float = 0
    }

    private static let maxTermTokens = 16
    private static let wordRoot = 0
    private static let segmentRoot = 1

    private var nodes: [Node]
    private let textLimit: Int
    private var longest: Int

    public init?(tokenizer: WhisperTokenizer, hotwords: [WhisperHotword]) {
        let textLimit = tokenizer.endOfTextId
        var nodes = [Node(), Node()]
        var longest = 0

        func insert(root: Int, tokens: [Int], boost: Float) {
            guard !tokens.isEmpty,
                tokens.count <= Self.maxTermTokens,
                tokens.allSatisfy({ $0 >= 0 && $0 < textLimit })
            else {
                return
            }
            let length = Float(tokens.count)
            var nodeIndex = root
            for (index, token) in tokens.enumerated() {
                let nextIndex: Int
                if let existing = nodes[nodeIndex].children[token] {
                    nextIndex = existing
                } else {
                    nextIndex = nodes.count
                    nodes.append(Node())
                    nodes[nodeIndex].children[token] = nextIndex
                }
                let potential = boost * Float(index + 1) / length
                if potential > nodes[nextIndex].potential {
                    nodes[nextIndex].potential = potential
                }
                nodeIndex = nextIndex
            }
            if tokens.count > longest {
                longest = tokens.count
            }
        }

        for hotword in hotwords {
            let term = hotword.term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !term.isEmpty, hotword.boost.isFinite, hotword.boost > 0 else { continue }
            for (root, spelling) in [(Self.wordRoot, " " + term), (Self.segmentRoot, term)] {
                let ids = tokenizer.inner.encode(text: spelling, addSpecialTokens: false)
                guard !ids.isEmpty else { continue }
                let decoded = tokenizer.inner.decode(tokens: ids, skipSpecialTokens: false)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if decoded == term {
                    insert(root: root, tokens: ids, boost: hotword.boost)
                }
            }
        }

        guard longest > 0 else { return nil }
        self.nodes = nodes
        self.textLimit = textLimit
        self.longest = longest
    }

    private func unfinished(root: Int, tokens: ArraySlice<Int>) -> Int? {
        var nodeIndex = root
        for token in tokens {
            guard let next = nodes[nodeIndex].children[token] else { return nil }
            nodeIndex = next
        }
        return nodes[nodeIndex].children.isEmpty ? nil : nodeIndex
    }

    private func openTerms(generated: [Int]) -> [Int] {
        let runStart: Int
        if let lastControl = generated.lastIndex(where: { $0 >= textLimit }) {
            runStart = lastControl + 1
        } else {
            runStart = 0
        }
        let run = generated[runStart...]
        let maxLen = min(run.count, longest)
        guard maxLen > 0 else { return [] }
        var open: [Int] = []
        for length in 1 ... maxLen {
            let startIdx = run.endIndex - length
            let suffix = run[startIdx ..< run.endIndex]
            if let node = unfinished(root: Self.wordRoot, tokens: suffix) {
                open.append(node)
            }
            if length == run.count, let node = unfinished(root: Self.segmentRoot, tokens: suffix) {
                open.append(node)
            }
        }
        return open
    }

    public func apply(generated: [Int], logits: inout [Float]) {
        let atSegmentStart = generated.last.map { $0 >= textLimit } ?? true
        var origins = openTerms(generated: generated)
        origins.append(Self.wordRoot)
        if atSegmentStart {
            origins.append(Self.segmentRoot)
        }

        var bonuses: [Int: Float] = [:]
        for origin in origins {
            for (token, childIndex) in nodes[origin].children {
                let potential = nodes[childIndex].potential
                if let existing = bonuses[token] {
                    if potential > existing {
                        bonuses[token] = potential
                    }
                } else {
                    bonuses[token] = potential
                }
            }
        }

        let vocabCount = logits.count
        for (token, bonus) in bonuses {
            guard token >= 0, token < vocabCount, logits[token].isFinite else { continue }
            logits[token] += bonus
        }
    }
}
