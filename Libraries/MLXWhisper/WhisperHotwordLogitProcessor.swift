import Foundation

#if canImport(Accelerate)
import Accelerate
#endif

/// Acoustic-gated shallow-fusion vocabulary bias for the MLX Whisper decoder.
///
/// Multi-token terms use front-loaded potential `boost * sqrt(d / L)` with a
/// conservative cap (`0.55 * boost`) on short/ambiguous incomplete prefixes,
/// smart first-letter capitalization for lowercase entries, and a 3-tier
/// flat-top tapered acoustic deficit gate against the max finite logit
/// (`shortRoot` 1.0/1.8, `root` 1.5/2.5, `continuation` 2.1/3.5). If the
/// greedy argmax token is a control/timestamp token (`>= textLimit`), the
/// step is returned untouched. Boosted non-top candidates are clamped to
/// `maxLogit + maxNonTopOvershoot`. Control/timestamp tokens at or above
/// `textLimit` and non-finite logits are never modified.
public struct WhisperHotwordLogitProcessor: Sendable {
    enum GateTier: Sendable, Equatable {
        case shortRoot
        case root
        case continuation
    }

    private struct Edge: Sendable {
        let token: Int
        let child: Int
    }

    private struct Node: Sendable {
        let edgeStart: Int
        let edgeEnd: Int
        let potential: Float
        let tier: GateTier
    }

    private struct BuildNode {
        var children: [Int: Int] = [:]
        var potential: Float = 0
        var hasShortRoot = false
        var hasRegularRoot = false
    }

    private static let maxTermTokens = 16
    private static let wordRoot = 0
    private static let segmentRoot = 1

    static let shortPrefixCapFactor: Float = 0.55
    static let shortRootAcousticFullCutoff: Float = 1.0
    static let shortRootAcousticMargin: Float = 1.8
    static let rootAcousticFullCutoff: Float = 1.5
    static let rootAcousticMargin: Float = 2.5
    static let continuationAcousticFullCutoff: Float = 2.1
    static let continuationAcousticMargin: Float = 3.5
    static let maxNonTopOvershoot: Float = 0.75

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
                if index == 0 {
                    if isShortPrefix {
                        buildNodes[nextIndex].hasShortRoot = true
                    } else {
                        buildNodes[nextIndex].hasRegularRoot = true
                    }
                }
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
        for (nodeIndex, node) in buildNodes.enumerated() {
            let start = flatEdges.count
            if !node.children.isEmpty {
                for (token, child) in node.children.sorted(by: { $0.key < $1.key }) {
                    flatEdges.append(Edge(token: token, child: child))
                }
            }
            let tier: GateTier
            if nodeIndex < 2 {
                tier = .root
            } else if node.hasShortRoot && !node.hasRegularRoot {
                tier = .shortRoot
            } else if node.hasRegularRoot {
                tier = .root
            } else {
                tier = .continuation
            }
            flatNodes.append(
                Node(
                    edgeStart: start,
                    edgeEnd: flatEdges.count,
                    potential: node.potential,
                    tier: tier
                )
            )
        }

        self.nodes = flatNodes
        self.edges = flatEdges
        self.textLimit = textLimit
        self.longest = longest
    }

    static func caseVariants(for term: String) -> [String] {
        let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let first = trimmed.first, first.isLowercase else {
            return trimmed.isEmpty ? [] : [trimmed]
        }
        // Keep mixed-case/camelCase terms (e.g. "pH", "mRNA", "iPhone") untouched.
        if trimmed.dropFirst().contains(where: { $0.isUppercase }) {
            return [trimmed]
        }
        let capitalized = String(first).uppercased() + String(trimmed.dropFirst())
        if capitalized == trimmed {
            return [trimmed]
        }
        return [trimmed, capitalized]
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

    static func acousticGate(deficit: Float, tier: GateTier) -> Float {
        guard deficit.isFinite else { return 0 }
        let clampedDeficit = max(0, deficit)
        let fullCutoff: Float
        let margin: Float
        switch tier {
        case .shortRoot:
            fullCutoff = shortRootAcousticFullCutoff
            margin = shortRootAcousticMargin
        case .root:
            fullCutoff = rootAcousticFullCutoff
            margin = rootAcousticMargin
        case .continuation:
            fullCutoff = continuationAcousticFullCutoff
            margin = continuationAcousticMargin
        }
        if clampedDeficit <= fullCutoff {
            return 1
        }
        if clampedDeficit >= margin {
            return 0
        }
        return (margin - clampedDeficit) / (margin - fullCutoff)
    }

    private static func maxFiniteLogitAndIndex(in logits: [Float]) -> (value: Float, index: Int) {
        let length = logits.count
        guard length > 0 else { return (-.infinity, 0) }
        #if canImport(Accelerate)
        var maxVal: Float = -.infinity
        var maxIdx: vDSP_Length = 0
        logits.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_maxvi(base, 1, &maxVal, &maxIdx, vDSP_Length(length))
        }
        if maxVal.isFinite, let idx = Int(exactly: maxIdx), idx >= 0, idx < length,
            logits[idx] == maxVal
        {
            return (maxVal, idx)
        }
        #endif
        var bestVal: Float = -.infinity
        var bestIdx = 0
        for idx in 0 ..< length {
            let value = logits[idx]
            if value.isFinite && value > bestVal {
                bestVal = value
                bestIdx = idx
            }
        }
        return (bestVal, bestIdx)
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
        let (maxLogit, argmax) = Self.maxFiniteLogitAndIndex(in: logits)
        // Earliest max wins ties, matching greedy decoding; skip step when control token leads.
        guard maxLogit.isFinite, argmax < textLimit else { return }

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
                let childNode = nodes[edge.child]
                let deficit = max(0, maxLogit - rawLogit)
                let tier: GateTier = isContinuation ? .continuation : childNode.tier
                let gate = Self.acousticGate(deficit: deficit, tier: tier)
                guard gate > 0 else { continue }
                let bonus = childNode.potential * gate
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

        let maxAllowed = maxLogit + Self.maxNonTopOvershoot
        func applyBonus(token: Int, bonus: Float) {
            let rawLogit = logits[token]
            let biased = rawLogit < maxLogit ? min(rawLogit + bonus, maxAllowed) : rawLogit + bonus
            if biased.isFinite, biased > rawLogit {
                logits[token] = biased
            }
        }

        if let overflow {
            for (token, bonus) in overflow {
                applyBonus(token: token, bonus: bonus)
            }
        } else {
            if firstToken >= 0 {
                applyBonus(token: firstToken, bonus: firstBonus)
            }
            if secondToken >= 0 {
                applyBonus(token: secondToken, bonus: secondBonus)
            }
        }
    }
}
