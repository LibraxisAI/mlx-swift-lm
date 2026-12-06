// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation

/// Tracks repetition across engine chunks with bounded request-local storage.
struct MLXServerRepetitionGuard {
    private let enabled: Bool
    private var line = ""
    private var longLine = false
    private var previousLine = ""
    private var repeats = 0
    private var tail: [Character] = []
    private var sinceCheck = 0

    init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        enabled = environment["MLX_SERVER_REPETITION_ABORT"] != "0"
    }

    mutating func append(_ text: String) -> Bool {
        guard enabled else { return false }
        for character in text {
            if character.isNewline {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if !longLine && trimmed.count >= 8 && Self.isProse(trimmed) {
                    repeats = trimmed == previousLine ? repeats + 1 : 1
                    previousLine = trimmed
                    if repeats >= 12 { return true }
                } else {
                    repeats = 0
                }
                line = ""
                longLine = false
            } else if !longLine {
                line.append(character)
                longLine = line.utf8.count > 4096
            }
            tail.append(character)
            sinceCheck += 1
            if sinceCheck == 256 {
                sinceCheck = 0
                if tail.count > 3072 { tail.removeFirst(tail.count - 3072) }
                if tail.count >= 2048 && hasPeriodicTail() { return true }
            }
        }
        return false
    }

    private static func isProse<S: StringProtocol>(_ text: S) -> Bool {
        text.contains(where: { $0.isLetter || $0.isNumber })
            && !text.contains(where: { "\"{}[],|\t".contains($0) })
    }

    private func hasPeriodicTail() -> Bool {
        // Prefix lengths of the reversed window describe periods ending at its last character.
        let reversed = Array(tail.reversed())
        var prefix = Array(repeating: 0, count: reversed.count)
        for i in 1 ..< reversed.count {
            var matched = prefix[i - 1]
            while matched > 0 && reversed[i] != reversed[matched] { matched = prefix[matched - 1] }
            if reversed[i] == reversed[matched] { matched += 1 }
            prefix[i] = matched
            let length = i + 1
            let period = length - matched
            if length >= 2048, period <= 256, length >= max(8, period) * 12,
                Self.isProse(String(reversed.prefix(period)))
            {
                return true
            }
        }
        return false
    }
}

private enum GenerationStop: String, Error {
    case deadline, repetition
}

/// Setup errors precede HTTP headers. The same watchdog spans setup and iteration.
struct MLXServerGuardedGeneration: Sendable {
    private let events: AsyncThrowingStream<MLXServerGenerationEvent, Error>
    private let worker: Task<Void, Never>
    private let watchdog: Task<Void, Never>

    static func start(engine: any MLXServerEngine, request: OpenAIChatCompletionRequest) async throws
        -> Self
    {
        let ready = AsyncThrowingStream<Void, Error>.makeStream()
        let output = AsyncThrowingStream<MLXServerGenerationEvent, Error>.makeStream()
        let readySignal = ready.continuation
        let relay = output.continuation
        let deadline = ContinuousClock.now.advanced(by: MLXLMServer.resolvedGenerationDeadline())
        let worker = Task {
            do {
                let source = try await engine.streamChatCompletion(request: request)
                readySignal.finish()
                for try await event in source {
                    if case .terminated = relay.yield(event) { break }
                }
                try Task.checkCancellation()
                relay.finish()
            } catch {
                readySignal.finish(throwing: error)
                relay.finish(throwing: error)
            }
        }
        let watchdog = Task {
            do { try await ContinuousClock().sleep(until: deadline) } catch { return }
            readySignal.finish()
            relay.finish(throwing: GenerationStop.deadline)
            worker.cancel()
        }
        let generation = Self(events: output.stream, worker: worker, watchdog: watchdog)
        do {
            for try await _ in ready.stream {}
            try Task.checkCancellation()
            return generation
        } catch {
            generation.cancel()
            throw error
        }
    }

    func cancel() {
        watchdog.cancel()
        worker.cancel()
    }

    func consume(_ body: (MLXServerGenerationEvent) throws -> Void) async throws -> Bool {
        defer { cancel() }
        var guardState = MLXServerRepetitionGuard()
        do {
            for try await event in events {
                try Task.checkCancellation()
                try body(event)
                let repeated: Bool
                switch event {
                case .content(let text):
                    repeated = guardState.append(text)
                case .parsed(let parsed):
                    repeated = guardState.append(parsed.reasoningContent ?? "")
                        || guardState.append(parsed.content)
                case .toolCallDelta(let delta):
                    repeated = guardState.append(delta.arguments)
                default:
                    repeated = false
                }
                if repeated { throw GenerationStop.repetition }
            }
            try Task.checkCancellation()
            return false
        } catch let reason as GenerationStop {
            try Task.checkCancellation()
            let notice = "mlx-server: generation stopped (\(reason.rawValue))\n"
            FileHandle.standardError.write(Data(notice.utf8))
            return true
        }
    }
}
