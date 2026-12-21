public enum CBv2ReasoningWindowCut: Sendable, Equatable {
    case sentenceEnd
    case safe
    case incomplete
}

public enum CBv2ReasoningWindowError: Error, Sendable, Equatable {
    case invalid(String)
}

public struct CBv2ReasoningWindow: Sendable {
    public static let maximumGraceTokens = 64
    public static let unicodeCompletionTokens = 3
    public static let classifierTailTokens = 8

    public var softWindowTokens: Int
    public var graceTokens: Int
    public var reopenWindowTokens: Int
    public var startsInsideThought: Bool
    public var openSequence: [Int]
    /// The first sequence is the explicit close. Later entries are implicit ends.
    public var closeSequences: [[Int]]
    public var finisherTokens: [Int]
    public var classifyCut: @Sendable (_ tail: [Int]) -> CBv2ReasoningWindowCut

    public init(
        softWindowTokens: Int,
        graceTokens: Int,
        reopenWindowTokens: Int,
        startsInsideThought: Bool,
        openSequence: [Int],
        closeSequences: [[Int]],
        finisherTokens: [Int],
        classifyCut: @escaping @Sendable (_ tail: [Int]) -> CBv2ReasoningWindowCut
    ) throws {
        guard softWindowTokens >= 0, reopenWindowTokens >= 0,
            (0 ... Self.maximumGraceTokens).contains(graceTokens)
        else { throw CBv2ReasoningWindowError.invalid("Invalid reasoning window token counts") }
        guard !openSequence.isEmpty, let close = closeSequences.first,
            closeSequences.allSatisfy({ !$0.isEmpty })
        else { throw CBv2ReasoningWindowError.invalid("Missing reasoning marker") }
        guard
            finisherTokens.indices.contains(where: {
                finisherTokens[$0...].starts(with: close)
            })
        else {
            throw CBv2ReasoningWindowError.invalid("Finisher must contain the explicit close")
        }

        self.softWindowTokens = softWindowTokens
        self.graceTokens = graceTokens
        self.reopenWindowTokens = reopenWindowTokens
        self.startsInsideThought = startsInsideThought
        self.openSequence = openSequence
        self.closeSequences = closeSequences
        self.finisherTokens = finisherTokens
        self.classifyCut = classifyCut
    }
}

struct CBv2ReasoningWindowState {
    enum Phase: Equatable {
        case passive
        case grace(used: Int)
        case unicode(used: Int)
        case forcing(next: Int)
    }

    private let window: CBv2ReasoningWindow
    private let markerWidth: Int
    private var markerSuffix: [Int] = []

    private(set) var phase: Phase = .passive
    private(set) var inside: Bool
    private(set) var consumed = 0
    private(set) var allowance: Int
    private(set) var finisherTriggered = false

    init(window: CBv2ReasoningWindow) {
        self.window = window
        self.inside = window.startsInsideThought
        self.allowance = window.softWindowTokens
        self.markerWidth = max(
            window.openSequence.count, window.closeSequences.map(\.count).max() ?? 0)
    }

    var tailActive: Bool { phase != .passive }

    var pendingOverride: Int? {
        guard case .forcing(let next) = phase else { return nil }
        return window.finisherTokens[next]
    }

    /// Advance once per confirmed token. The classifier only reads the tail at the window boundary and beyond.
    mutating func advance(_ token: Int, tail: () -> [Int]) {
        if case .forcing(let next) = phase, token == window.finisherTokens[next] {
            finisherTriggered = true
            if next + 1 == window.finisherTokens.count {
                closeThought()
                markerSuffix.removeAll(keepingCapacity: true)
            } else {
                phase = .forcing(next: next + 1)
            }
            return
        }

        // Atomic markers need no rolling buffer.
        if markerWidth > 1 {
            if markerSuffix.count == markerWidth { markerSuffix.removeFirst() }
            markerSuffix.append(token)
        }
        let justOpened: Bool
        if inside {
            justOpened = false
            if window.closeSequences.contains(where: { matches($0, token: token) }) {
                closeThought()
            }
        } else {
            justOpened = matches(window.openSequence, token: token)
            if justOpened { inside = true }
        }

        guard inside else { return }
        if !justOpened { consumed += 1 }

        switch phase {
        case .passive:
            guard consumed >= allowance else { return }
            let cut = window.classifyCut(tail())
            if cut == .sentenceEnd {
                phase = .forcing(next: 0)
            } else if window.graceTokens == 0 {
                phase = phaseAfterGrace(cut)
            } else {
                phase = .grace(used: 0)
            }
        case .grace(let used):
            let nextUsed = used + 1
            let cut = window.classifyCut(tail())
            if cut == .sentenceEnd || nextUsed >= window.graceTokens {
                phase = phaseAfterGrace(cut)
            } else {
                phase = .grace(used: nextUsed)
            }
        case .unicode(let used):
            let nextUsed = used + 1
            if window.classifyCut(tail()) != .incomplete
                || nextUsed >= CBv2ReasoningWindow.unicodeCompletionTokens
            {
                phase = .forcing(next: 0)
            } else {
                phase = .unicode(used: nextUsed)
            }
        case .forcing:
            break
        }
    }

    private func matches(_ marker: [Int], token: Int) -> Bool {
        marker.count == 1
            ? marker.first == token
            : markerSuffix.suffix(marker.count).elementsEqual(marker)
    }

    private func phaseAfterGrace(_ cut: CBv2ReasoningWindowCut) -> Phase {
        cut == .incomplete ? .unicode(used: 0) : .forcing(next: 0)
    }

    private mutating func closeThought() {
        inside = false
        let (reopenedAllowance, overflow) = consumed.addingReportingOverflow(
            window.reopenWindowTokens)
        allowance = max(allowance, overflow ? Int.max : reopenedAllowance)
        phase = .passive
    }
}
