import Foundation

#if canImport(Accelerate)
import Accelerate
#endif

/// Acoustic-gated shallow-fusion vocabulary bias for the MLX Whisper decoder.
///
/// Multi-token terms use front-loaded potential `boost * sqrt(d / L)` with a
/// conservative cap (`0.55 * boost`) on short/ambiguous incomplete prefixes,
/// smart first-letter capitalization for lowercase entries, and a flat-top
/// tapered acoustic deficit gate against the max finite logit (including
/// `<|endoftext|>` and timestamps). Control/timestamp tokens at or above
/// `textLimit` and non-finite logits are never modified.
public struct WhisperHotwordLogitProcessor: Sendable {
    private struct Edge: Sendable {
        let token: Int
        let child: Int
    }

    private struct Node: Sendable {
        let edgeStart: Int
        let edgeEnd: Int
        let potential: Float
    }

    private struct BuildNode {
        var children: [Int: Int] = [:]
        var potential: Float = 0
    }

    private static let maxTermTokens = 16
    private static let wordRoot = 0
    private static let segmentRoot = 1

    static let shortPrefixCapFactor: Float = 0.55
    static let rootAcousticMargin: Float = 2.5
    static let rootAcousticFullCutoff: Float = 1.5
    static let continuationAcousticMargin: Float = 3.5
    static let continuationAcousticFullCutoff: Float = 2.1
    static let maxNonTopOvershoot: Float = 1.5

    private let nodes: [Node]
    private let edges: [Edge]
    private let textLimit: Int
    private let longest: Int

    public init?(tokenizer: WhisperTokenizer, hotwords: [WhisperHotword]) {
        let textLimit = tokenizer.endOfTextId
        guard textLimit > 0 else { return nil }

        var wordEntries: [(tokens: [Int], decodedPrefixes: [String], boost: Float)] = []
        var segmentEntries: [(tokens: [Int], decodedPrefixes: [String], boost: Float)] = []

        for hotword in hotwords {
            let term = hotword.term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !term.isEmpty, hotword.boost.isFinite, hotword.boost > 0 else { continue }

            for variant in Self.caseVariants(for: term) {
                for (isWord, spelling) in [(true, " " + variant), (false, variant)] {
                    let ids = tokenizer.inner.encode(text: spelling, addSpecialTokens: false)
                    guard !ids.isEmpty,
                        ids.count <= Self.maxTermTokens,
                        ids.allSatisfy({ $0 >= 0 && $0 < textLimit })
                    else {
                        continue
                    }
                    let decoded = tokenizer.inner.decode(tokens: ids, skipSpecialTokens: false)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    guard decoded == variant else { continue }

                    var prefixes: [String] = []
                    if ids.count >= 2 {
                        prefixes.reserveCapacity(ids.count - 1)
                        for idx in 0 ..< (ids.count - 1) {
                            let prefix = tokenizer.inner.decode(
                                tokens: Array(ids[0 ... idx]),
                                skipSpecialTokens: false
                            )
                            prefixes.append(prefix)
                        }
                    }

                    if isWord {
                        wordEntries.append(
                            (tokens: ids, decodedPrefixes: prefixes, boost: hotword.boost)
                        )
                    } else {
                        segmentEntries.append(
                            (tokens: ids, decodedPrefixes: prefixes, boost: hotword.boost)
                        )
                    }
                }
            }
        }

        self.init(
            textLimit: textLimit,
            wordEntries: wordEntries,
            segmentEntries: segmentEntries
        )
    }

    init?(
        textLimit: Int,
        wordEntries: [(tokens: [Int], decodedPrefixes: [String], boost: Float)] = [],
        segmentEntries: [(tokens: [Int], decodedPrefixes: [String], boost: Float)] = []
    ) {
        guard textLimit > 0 else { return nil }
        var buildNodes = [BuildNode(), BuildNode()]
        var longest = 0

        func insert(
            root: Int,
            tokens: [Int],
            decodedPrefixes: [String],
            boost: Float
        ) {
            guard !tokens.isEmpty,
                tokens.count <= Self.maxTermTokens,
                boost.isFinite,
                boost > 0,
                tokens.allSatisfy({ $0 >= 0 && $0 < textLimit })
            else {
                return
            }
            var nodeIndex = root
            let length = tokens.count
            for (index, token) in tokens.enumerated() {
                let nextIndex: Int
                if let existing = buildNodes[nodeIndex].children[token] {
                    nextIndex = existing
                } else {
                    nextIndex = buildNodes.count
                    buildNodes.append(BuildNode())
                    buildNodes[nodeIndex].children[token] = nextIndex
                }
                let isShortPrefix =
                    index + 1 < length
                    && index < decodedPrefixes.count
                    && Self.isShortAmbiguousPrefix(decodedPrefixes[index], stepIndex: index)
                let potential = Self.nodePotential(
                    step: index + 1,
                    length: length,
                    boost: boost,
                    isShortPrefix: isShortPrefix
                )
                if potential > buildNodes[nextIndex].potential {
                    buildNodes[nextIndex].potential = potential
                }
                nodeIndex = nextIndex
            }
            if length > longest {
                longest = length
            }
        }

        for entry in wordEntries {
            insert(
                root: Self.wordRoot,
                tokens: entry.tokens,
                decodedPrefixes: entry.decodedPrefixes,
                boost: entry.boost
            )
        }
        for entry in segmentEntries {
            insert(
                root: Self.segmentRoot,
                tokens: entry.tokens,
                decodedPrefixes: entry.decodedPrefixes,
                boost: entry.boost
            )
        }

        guard longest > 0 else { return nil }

        var totalEdges = 0
        for node in buildNodes {
            totalEdges += node.children.count
        }
        var flatEdges: [Edge] = []
        flatEdges.reserveCapacity(totalEdges)
        var flatNodes: [Node] = []
        flatNodes.reserveCapacity(buildNodes.count)
        for node in buildNodes {
            let start = flatEdges.count
            if !node.children.isEmpty {
                for (token, child) in node.children.sorted(by: { $0.key < $1.key }) {
                    flatEdges.append(Edge(token: token, child: child))
                }
            }
            flatNodes.append(
                Node(edgeStart: start, edgeEnd: flatEdges.count, potential: node.potential)
            )
        }

        self.nodes = flatNodes
        self.edges = flatEdges
        self.textLimit = textLimit
        self.longest = longest
    }

    static func caseVariants(for term: String) -> [String] {
        guard let first = term.first, first.isLowercase else {
            return [term]
        }
        // Keep mixed-case/camelCase terms (e.g. "pH", "mRNA", "iPhone") untouched.
        if term.dropFirst().contains(where: { $0.isUppercase }) {
            return [term]
        }
        let capitalized = String(first).uppercased() + String(term.dropFirst())
        if capitalized == term {
            return [term]
        }
        return [term, capitalized]
    }

    static func isShortAmbiguousPrefix(_ decodedPrefix: String, stepIndex: Int) -> Bool {
        let trimmed = decodedPrefix.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return true
        }
        if trimmed.unicodeScalars.contains("\u{FFFD}") {
            // Incomplete UTF-8 lead bytes (e.g. split Polish letters) carry little disambiguation.
            let resolved = trimmed.replacingOccurrences(of: "\u{FFFD}", with: "")
            return resolved.count <= 1 || (stepIndex == 0 && resolved.utf8.count <= 2)
        }
        if trimmed.count <= 1 {
            return true
        }
        return stepIndex == 0 && trimmed.utf8.count <= 2
    }

    static func nodePotential(
        step: Int,
        length: Int,
        boost: Float,
        isShortPrefix: Bool
    ) -> Float {
        guard step > 0, length > 0, boost.isFinite, boost > 0 else { return 0 }
        let clampedStep = min(step, length)
        if clampedStep == length {
            return boost
        }
        var potential = boost * sqrt(Float(clampedStep) / Float(length))
        if isShortPrefix {
            potential = min(potential, boost * shortPrefixCapFactor)
        }
        return min(boost, potential)
    }

    static func acousticGate(deficit: Float, isContinuation: Bool) -> Float {
        guard deficit.isFinite else { return 0 }
        let clampedDeficit = max(0, deficit)
        let margin = isContinuation ? continuationAcousticMargin : rootAcousticMargin
        let fullCutoff =
            isContinuation ? continuationAcousticFullCutoff : rootAcousticFullCutoff
        if clampedDeficit <= fullCutoff {
            return 1
        }
        if clampedDeficit >= margin {
            return 0
        }
        return (margin - clampedDeficit) / (margin - fullCutoff)
    }

    private static func maxFiniteLogit(in logits: [Float]) -> Float {
        let length = logits.count
        guard length > 0 else { return -.infinity }
        #if canImport(Accelerate)
        var maxVal: Float = -.infinity
        logits.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_maxv(base, 1, &maxVal, vDSP_Length(length))
        }
        if maxVal.isFinite {
            return maxVal
        }
        #endif
        var fallback: Float = -.infinity
        for value in logits where value.isFinite && value > fallback {
            fallback = value
        }
        return fallback
    }

    private func child(of nodeIndex: Int, token: Int) -> Int? {
        let node = nodes[nodeIndex]
        let count = node.edgeEnd - node.edgeStart
        if count == 0 { return nil }
        if count <= 8 {
            for idx in node.edgeStart ..< node.edgeEnd {
                let edge = edges[idx]
                if edge.token == token { return edge.child }
                if edge.token > token { return nil }
            }
            return nil
        }
        var low = node.edgeStart
        var high = node.edgeEnd - 1
        while low <= high {
            let mid = low + (high - low) / 2
            let edge = edges[mid]
            if edge.token == token {
                return edge.child
            } else if edge.token < token {
                low = mid + 1
            } else {
                high = mid - 1
            }
        }
        return nil
    }

    private func unfinished(root: Int, tokens: [Int], start: Int) -> Int? {
        var nodeIndex = root
        for idx in start ..< tokens.count {
            guard let next = child(of: nodeIndex, token: tokens[idx]) else { return nil }
            nodeIndex = next
        }
        let node = nodes[nodeIndex]
        return node.edgeStart < node.edgeEnd ? nodeIndex : nil
    }

    public func apply(generated: [Int], logits: inout [Float]) {
        let vocabCount = logits.count
        guard vocabCount > 0 else { return }
        let maxLogit = Self.maxFiniteLogit(in: logits)
        guard maxLogit.isFinite else { return }

        let effectiveLimit = min(textLimit, vocabCount)
        let runStart: Int
        if let lastControl = generated.lastIndex(where: { $0 >= textLimit }) {
            runStart = lastControl + 1
        } else {
            runStart = 0
        }
        let runCount = generated.count - runStart
        let atSegmentStart = runCount == 0

        var firstToken = -1
        var firstBonus: Float = 0
        var secondToken = -1
        var secondBonus: Float = 0
        var overflow: [Int: Float]? = nil

        func record(token: Int, bonus: Float) {
            if overflow != nil {
                if let existing = overflow?[token] {
                    if bonus > existing { overflow?[token] = bonus }
                } else {
                    overflow?[token] = bonus
                }
                return
            }
            if firstToken == -1 || firstToken == token {
                firstToken = token
                if bonus > firstBonus { firstBonus = bonus }
                return
            }
            if secondToken == -1 || secondToken == token {
                secondToken = token
                if bonus > secondBonus { secondBonus = bonus }
                return
            }
            overflow = [
                firstToken: firstBonus,
                secondToken: secondBonus,
                token: bonus,
            ]
        }

        func visitOrigin(_ origin: Int, isContinuation: Bool) {
            let node = nodes[origin]
            for edgeIdx in node.edgeStart ..< node.edgeEnd {
                let edge = edges[edgeIdx]
                let token = edge.token
                guard token >= 0, token < effectiveLimit else { continue }
                let rawLogit = logits[token]
                guard rawLogit.isFinite else { continue }
                let deficit = max(0, maxLogit - rawLogit)
                let gate = Self.acousticGate(deficit: deficit, isContinuation: isContinuation)
                guard gate > 0 else { continue }
                var bonus = nodes[edge.child].potential * gate
                if deficit > 0 {
                    bonus = min(bonus, deficit + Self.maxNonTopOvershoot)
                }
                guard bonus.isFinite, bonus > 0 else { continue }
                record(token: token, bonus: bonus)
            }
        }

        visitOrigin(Self.wordRoot, isContinuation: false)
        if atSegmentStart {
            visitOrigin(Self.segmentRoot, isContinuation: false)
        }

        let maxLen = min(runCount, longest - 1)
        if maxLen > 0 {
            for length in 1 ... maxLen {
                let startIdx = generated.count - length
                if let node = unfinished(root: Self.wordRoot, tokens: generated, start: startIdx) {
                    visitOrigin(node, isContinuation: true)
                }
                if length == runCount,
                    let node = unfinished(
                        root: Self.segmentRoot, tokens: generated, start: startIdx)
                {
                    visitOrigin(node, isContinuation: true)
                }
            }
        }

        if let overflow {
            for (token, bonus) in overflow {
                logits[token] += bonus
            }
        } else {
            if firstToken >= 0 {
                logits[firstToken] += firstBonus
            }
            if secondToken >= 0 {
                logits[secondToken] += secondBonus
            }
        }
    }
}
