import Foundation
import MLX
import MLXAudioVAD
import MLXLMCommon

struct MLXSortformerDiarizer: Sendable {
    private let model: SerialAccessContainer<SortformerModel>
    private let sampleRate: Int

    init(directory: URL, sampleRate: Int) throws {
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.isRegularFileKey])
        guard
            try files.contains(where: {
                guard $0.pathExtension == "safetensors" else { return false }
                return try $0.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey])
                    .isRegularFile == true
            })
        else {
            throw ConfigurationError.missingWeights
        }
        let loadedModel = try SortformerModel.fromModelDirectory(directory)
        guard loadedModel.config.processorConfig.samplingRate == sampleRate else {
            throw ConfigurationError.invalidSampleRate
        }
        model = SerialAccessContainer(loadedModel)
        self.sampleRate = sampleRate
    }

    private enum ConfigurationError: LocalizedError {
        case missingWeights
        case invalidSampleRate

        var errorDescription: String? {
            switch self {
            case .missingWeights:
                "The Sortformer directory must contain safetensors weights."
            case .invalidSampleRate:
                "The Sortformer checkpoint must use Whisper's 16 kHz sample rate."
            }
        }
    }

    func diarize(pcm16kMono: [Float]) async throws -> SpeakerTimeline {
        guard !pcm16kMono.isEmpty else { return SpeakerTimeline(turns: [], duration: 0) }
        return try await model.read { model in
            try Task.checkCancellation()
            let duration = Double(pcm16kMono.count) / Double(sampleRate)
            // Centered STFT needs a window of input, even for a very short upload.
            let padding = max(0, model.config.processorConfig.nFft - pcm16kMono.count)
            let samples =
                padding > 0
                ? pcm16kMono + [Float](repeating: 0, count: padding)
                : pcm16kMono
            let waveform = MLXArray(samples)
            var turns: [OpenAITranscriptionDiarization.Turn] = []
            for try await chunk in model.generateStream(audio: waveform, sampleRate: sampleRate) {
                turns.append(
                    contentsOf: chunk.segments.map {
                        .init(
                            speaker: "speaker_\($0.speaker)", start: Double($0.start),
                            end: Double($0.end))
                    })
            }
            try Task.checkCancellation()
            return SpeakerTimeline(turns: turns, duration: duration)
        }
    }
}

struct SpeakerTimeline: Sendable {
    typealias Turn = OpenAITranscriptionDiarization.Turn

    let speakers: [String]
    let diarization: OpenAITranscriptionDiarization
    private let turnsBySpeaker: [String: [Turn]]

    init(turns: [Turn], duration: Double) {
        let clamped = turns.compactMap { turn -> Turn? in
            guard turn.start.isFinite, turn.end.isFinite else { return nil }
            let start = (max(0, turn.start) * 1000).rounded() / 1000
            let end = min(duration, (turn.end * 1000).rounded() / 1000)
            guard end > start else { return nil }
            return .init(speaker: turn.speaker, start: start, end: end)
        }
        let grouped = Dictionary(grouping: clamped, by: \.speaker).mapValues { group in
            var merged: [Turn] = []
            for turn in group.sorted(by: { $0.start < $1.start }) {
                if let last = merged.last, turn.start <= last.end {
                    merged[merged.count - 1].end = max(last.end, turn.end)
                } else {
                    merged.append(turn)
                }
            }
            return merged
        }
        let ordered = grouped.values.flatMap { $0 }.sorted {
            if $0.start == $1.start { return $0.speaker < $1.speaker }
            return $0.start < $1.start
        }
        var seen: Set<String> = []
        speakers = ordered.compactMap { seen.insert($0.speaker).inserted ? $0.speaker : nil }
        diarization = .init(engine: "sortformer", turns: ordered)
        turnsBySpeaker = grouped
    }

    func speaker(start: Double, end: Double) -> String? {
        var dominant: String?
        var best = 0.0
        for speaker in speakers {
            guard let turns = turnsBySpeaker[speaker] else { continue }
            // Per-speaker intervals are sorted and disjoint. Skip turns before this word.
            var lower = 0
            var upper = turns.count
            while lower < upper {
                let middle = (lower + upper) / 2
                if turns[middle].end <= start {
                    lower = middle + 1
                } else {
                    upper = middle
                }
            }
            var overlap = 0.0
            while lower < turns.count, turns[lower].start < end {
                overlap += max(0.0, min(turns[lower].end, end) - max(turns[lower].start, start))
                lower += 1
            }
            if overlap > best {
                best = overlap
                dominant = speaker
            }
        }
        return dominant
    }
}
