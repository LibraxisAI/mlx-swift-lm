import Foundation

/// Normalizes raw diarizer output into the contract's speaker turns.
public enum MLXSpeakerTimeline {
    /// Drops non-finite and empty turns, clamps them to `[0, duration]` at
    /// millisecond precision, merges overlapping turns of the same speaker, orders
    /// them by start, and renumbers speakers from 0 by first appearance.
    public static func normalize(
        _ raw: [(speaker: Int, start: Double, end: Double)], duration: Double
    ) -> [MLXSpeakerTurn] {
        guard duration.isFinite, duration > 0 else { return [] }
        let clamped = raw.compactMap { turn -> (speaker: Int, start: Double, end: Double)? in
            guard turn.start.isFinite, turn.end.isFinite else { return nil }
            let start = (max(0, turn.start) * 1000).rounded() / 1000
            let end = (min(duration, turn.end) * 1000).rounded() / 1000
            guard end > start else { return nil }
            return (turn.speaker, start, end)
        }
        var merged: [(speaker: Int, start: Double, end: Double)] = []
        for (_, group) in Dictionary(grouping: clamped, by: \.speaker) {
            var runs: [(speaker: Int, start: Double, end: Double)] = []
            for turn in group.sorted(by: { $0.start < $1.start }) {
                if let last = runs.last, turn.start <= last.end {
                    runs[runs.count - 1].end = max(last.end, turn.end)
                } else {
                    runs.append(turn)
                }
            }
            merged.append(contentsOf: runs)
        }
        merged.sort { $0.start == $1.start ? $0.speaker < $1.speaker : $0.start < $1.start }
        var numbering: [Int: Int] = [:]
        return merged.map { turn in
            let speaker = numbering[turn.speaker] ?? numbering.count
            numbering[turn.speaker] = speaker
            return MLXSpeakerTurn(speaker: speaker, start: turn.start, end: turn.end)
        }
    }
}
