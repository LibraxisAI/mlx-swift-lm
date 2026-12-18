// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation

struct MLXServerGenerationGuard: Sendable {
    enum StopReason: String, Sendable, Error {
        case deadline
        case repetition
    }

    enum Event: Sendable {
        case output(MLXServerGenerationEvent)
        case limitReached(StopReason)
    }

    let events: AsyncThrowingStream<Event, Error>
    private let task: Task<Void, Never>

    func cancel() {
        task.cancel()
    }

    static func start(
        engine: any MLXServerEngine,
        request: OpenAIChatCompletionRequest,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) async throws -> Self {
        try Task.checkCancellation()
        let (ready, readiness) = AsyncThrowingStream<Void, Error>.makeStream()
        let (events, output) = AsyncThrowingStream<Event, Error>.makeStream()
        let clock = ContinuousClock()
        let deadline = clock.now + MLXLMServer.resolvedGenerationDeadline(environment: environment)
        let task = Task {
            await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    try await clock.sleep(until: deadline)
                    throw StopReason.deadline
                }
                group.addTask {
                    try Task.checkCancellation()
                    let stream = try await engine.streamChatCompletion(request: request)
                    readiness.finish()
                    let enabled = environment["MLX_SERVER_REPETITION_ABORT"] != "0"
                    var content = MLXServerRepetitionGuard(
                        structured: request.responseFormat?.requiresJSONOutput == true)
                    var reasoning = MLXServerRepetitionGuard(structured: false)
                    for try await event in stream {
                        try Task.checkCancellation()
                        if case .terminated = output.yield(.output(event)) {
                            throw CancellationError()
                        }
                        guard enabled else { continue }
                        switch event {
                        case .content(let text):
                            if content.append(text) { throw StopReason.repetition }
                        case .parsed(let parsed):
                            if content.append(parsed.content)
                                || reasoning.append(parsed.reasoningContent ?? "")
                            {
                                throw StopReason.repetition
                            }
                        default: break
                        }
                    }
                    try Task.checkCancellation()
                }

                do {
                    _ = try await group.next()
                    group.cancelAll()
                    output.finish()
                } catch let stop as StopReason where !Task.isCancelled {
                    group.cancelAll()
                    try? FileHandle.standardError.write(
                        contentsOf: Data("mlx-server: generation stopped (\(stop.rawValue))\n".utf8)
                    )
                    output.yield(.limitReached(stop))
                    output.finish()
                    readiness.finish()
                } catch {
                    group.cancelAll()
                    readiness.finish(throwing: error)
                    output.finish(throwing: error)
                }
            }
        }
        output.onTermination = { termination in
            if case .cancelled = termination { task.cancel() }
        }
        do {
            // Setup errors can still set the HTTP status before SSE begins.
            try await withTaskCancellationHandler {
                var iterator = ready.makeAsyncIterator()
                _ = try await iterator.next()
                try Task.checkCancellation()
            } onCancel: {
                task.cancel()
            }
        } catch {
            task.cancel()
            throw error
        }
        return Self(events: events, task: task)
    }
}

/// Sliding-window repetition detector that keeps working across newlines,
/// commas, and other punctuation that previously reset the period check.
struct MLXServerRepetitionGuard {
    private static let windowSize = 2_048
    private static let checkStride = 64
    private static let minimumPeriod = 12
    private static let maximumPeriod = 256
    private static let minimumPeriodRepeats = 4
    private static let minimumPeriodSpan = 192
    private static let minimumLineLength = 16
    private static let consecutiveLineRepeats = 5
    private static let alternatingCycleRepeats = 4
    private static let collapseWindow = 512
    private static let collapseMinChars = 256
    private static let collapseUniqueRatio = 0.18
    private static let lineLimit = 2_048

    let structured: Bool
    private var tail: [Character] = []
    private var sinceCheck = 0
    private var line: [Character] = []
    private var lineTooLong = false
    private var recentLines: [String] = []
    private var consecutiveLineHits = 0
    private var alternatingHits = 0
    private var insideJSONString = false
    private var escaped = false

    init(structured: Bool) {
        self.structured = structured
    }

    mutating func append(_ text: String) -> Bool {
        guard !text.isEmpty else { return false }
        for character in text {
            trackJSONState(character)
            if appendLineCharacter(character) { return true }
            if structured, !insideJSONString, character == "}" || character == "]" {
                tail.removeAll(keepingCapacity: true)
                sinceCheck = 0
                continue
            }
            tail.append(character)
            sinceCheck += 1
            if tail.count > Self.windowSize {
                tail.removeFirst(tail.count - Self.windowSize)
            }
            if sinceCheck >= Self.checkStride {
                sinceCheck = 0
                if detectPeriodLoop() { return true }
                if !structured, detectUniqueCollapse() { return true }
            }
        }
        return false
    }

    private mutating func trackJSONState(_ character: Character) {
        guard structured else { return }
        if escaped {
            escaped = false
            return
        }
        if insideJSONString, character == "\\" {
            escaped = true
            return
        }
        if character == "\"" { insideJSONString.toggle() }
    }

    private mutating func appendLineCharacter(_ character: Character) -> Bool {
        if !character.isNewline {
            if line.count < Self.lineLimit {
                line.append(character)
            } else {
                lineTooLong = true
            }
            return false
        }
        let trimmed = String(line).trimmingCharacters(in: .whitespaces)
        defer {
            line.removeAll(keepingCapacity: true)
            lineTooLong = false
        }
        guard !lineTooLong, trimmed.count >= Self.minimumLineLength else {
            consecutiveLineHits = 0
            alternatingHits = 0
            return false
        }
        if structured, looksStructured(trimmed) {
            consecutiveLineHits = 0
            alternatingHits = 0
            return false
        }
        if let previous = recentLines.last, previous == trimmed {
            consecutiveLineHits += 1
            alternatingHits = 0
            pushLine(trimmed)
            return consecutiveLineHits >= Self.consecutiveLineRepeats
        }
        consecutiveLineHits = 1
        if recentLines.count >= 2 {
            let a = recentLines[recentLines.count - 2]
            let b = recentLines[recentLines.count - 1]
            if a != b, a == trimmed {
                alternatingHits += 1
                pushLine(trimmed)
                return alternatingHits >= Self.alternatingCycleRepeats
            }
        }
        alternatingHits = 0
        pushLine(trimmed)
        return false
    }

    private mutating func pushLine(_ line: String) {
        recentLines.append(line)
        if recentLines.count > 8 {
            recentLines.removeFirst(recentLines.count - 8)
        }
    }

    private func detectPeriodLoop() -> Bool {
        guard tail.count >= Self.minimumPeriodSpan else { return false }
        let upper = min(Self.maximumPeriod, tail.count / Self.minimumPeriodRepeats)
        guard upper >= Self.minimumPeriod else { return false }
        for period in Self.minimumPeriod ... upper {
            let span = period * Self.minimumPeriodRepeats
            guard span <= tail.count, span >= Self.minimumPeriodSpan else { continue }
            let start = tail.count - span
            var matched = true
            var index = start + period
            while index < tail.count {
                if tail[index] != tail[index - period] {
                    matched = false
                    break
                }
                index += 1
            }
            if matched { return true }
        }
        return false
    }

    private func detectUniqueCollapse() -> Bool {
        guard tail.count >= Self.collapseMinChars else { return false }
        let window = Array(tail.suffix(Self.collapseWindow))
        guard window.count >= Self.collapseMinChars else { return false }
        if looksLikeMarkdownTable(window) || looksLikeCodeFence(window) { return false }

        var grams = Set<UInt32>()
        var total = 0
        if window.count >= 4 {
            for index in 0 ... (window.count - 4) {
                let a = UInt32(window[index].unicodeScalars.first?.value ?? 0)
                let b = UInt32(window[index + 1].unicodeScalars.first?.value ?? 0)
                let c = UInt32(window[index + 2].unicodeScalars.first?.value ?? 0)
                let d = UInt32(window[index + 3].unicodeScalars.first?.value ?? 0)
                grams.insert((a &<< 24) ^ (b &<< 16) ^ (c &<< 8) ^ d)
                total += 1
            }
        }
        guard total >= 64 else { return false }
        let gramRatio = Double(grams.count) / Double(total)

        let words = String(window)
            .split(whereSeparator: { $0.isWhitespace || $0.isPunctuation })
            .filter { $0.count >= 2 }
        guard words.count >= 24 else { return gramRatio < Self.collapseUniqueRatio }
        let uniqueWords = Set(words.map { String($0).lowercased() })
        let wordRatio = Double(uniqueWords.count) / Double(words.count)
        return gramRatio < Self.collapseUniqueRatio && wordRatio < 0.25
    }

    private func looksStructured(_ line: String) -> Bool {
        if line.first == "{" || line.first == "[" || line.first == "\"" { return true }
        if line.contains("|") && line.filter({ $0 == "|" }).count >= 2 { return true }
        if line.hasPrefix("```") { return true }
        return false
    }

    private func looksLikeMarkdownTable(_ window: [Character]) -> Bool {
        let text = String(window)
        let pipeLines = text.split(separator: "\n").filter { $0.contains("|") }
        return pipeLines.count >= 3
    }

    private func looksLikeCodeFence(_ window: [Character]) -> Bool {
        String(window).contains("```")
    }
}
