// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation

struct MLXServerGenerationGuard: Sendable {
    enum Event: Sendable {
        case output(MLXServerGenerationEvent)
        case limitReached
    }

    private enum Stop: String, Error {
        case deadline
        case repetition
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
                    throw Stop.deadline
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
                            if content.append(text) { throw Stop.repetition }
                        case .parsed(let parsed):
                            if content.append(parsed.content)
                                || reasoning.append(parsed.reasoningContent ?? "")
                            {
                                throw Stop.repetition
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
                } catch let stop as Stop where !Task.isCancelled {
                    group.cancelAll()
                    try? FileHandle.standardError.write(
                        contentsOf: Data("mlx-server: generation stopped (\(stop.rawValue))\n".utf8))
                    output.yield(.limitReached)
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

struct MLXServerRepetitionGuard {
    private static let minimumWindow = 2_048
    private static let maximumPeriod = 256
    private static let minimumRepeats = 12
    private static let windowSize = max(minimumWindow, maximumPeriod * minimumRepeats)
    private static let checkStride = 256
    private static let lineLimit = 1_024

    let structured: Bool
    private var line: [Character] = []
    private var lineTooLong = false
    private var previousLine = ""
    private var lineRepeats = 0
    private var tail: [Character] = []
    private var sinceCheck = 0
    private var insideJSONString = false
    private var escaped = false

    init(structured: Bool) {
        self.structured = structured
    }

    mutating func append(_ text: String) -> Bool {
        for character in text {
            if shouldCheckPeriod(character), appendPeriodCharacter(character) { return true }
            if !structured, appendLineCharacter(character) { return true }
        }
        return false
    }

    private mutating func shouldCheckPeriod(_ character: Character) -> Bool {
        if structured {
            if escaped {
                escaped = false
                return true
            }
            if insideJSONString, character == "\\" {
                escaped = true
                return true
            }
            if character == "\"" { insideJSONString.toggle() }
            if insideJSONString, character != "\"" { return true }
        } else if !character.isNewline, !"|,\t[]{}".contains(character) {
            return true
        }
        tail.removeAll(keepingCapacity: true)
        sinceCheck = 0
        return false
    }

    private mutating func appendPeriodCharacter(_ character: Character) -> Bool {
        tail.append(character)
        sinceCheck += 1
        guard sinceCheck == Self.checkStride else { return false }
        sinceCheck = 0
        if tail.count > Self.windowSize {
            tail.removeFirst(tail.count - Self.windowSize)
        }
        guard tail.count >= Self.minimumWindow else { return false }

        for period in 8...Self.maximumPeriod {
            let size = max(Self.minimumWindow, period * Self.minimumRepeats)
            guard size <= tail.count else { break }
            let start = tail.count - size + period
            if (start..<tail.count).allSatisfy({ tail[$0] == tail[$0 - period] }) {
                return true
            }
        }
        return false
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
        // Exclude JSON-like and delimited rows from the whole-line check.
        guard !lineTooLong, trimmed.count >= 8,
            !trimmed.contains(where: { "|,\t[]{}".contains($0) }),
            trimmed.first != "\""
        else {
            previousLine = ""
            lineRepeats = 0
            return false
        }
        lineRepeats = trimmed == previousLine ? lineRepeats + 1 : 1
        previousLine = trimmed
        return lineRepeats >= Self.minimumRepeats
    }
}
