import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// CPU-side Whisper logit processing, timestamp rules, `no_speech` probability,
/// window splitting, and repetition/cycle loop guard.
///
/// Running masking directly on the evaluated `[Float]` logit buffer avoids allocating
/// a 207 KB GPU mask array on every autoregressive token step.
public enum WhisperDecoding {
    /// Compute softmax probability of `targetId` from raw logits (before suppression).
    public static func tokenProbability(logits: [Float], tokenId: Int) -> Float {
        guard tokenId >= 0, tokenId < logits.count, !logits.isEmpty else { return 0 }
        var maxVal = -Float.infinity
        for v in logits where v > maxVal {
            maxVal = v
        }
        guard maxVal.isFinite else { return 0 }
        var sumExp: Double = 0
        for v in logits {
            sumExp += exp(Double(v - maxVal))
        }
        guard sumExp > 0 else { return 0 }
        return Float(exp(Double(logits[tokenId] - maxVal)) / sumExp)
    }

    /// Suppress specific token IDs in-place.
    public static func suppress(_ logits: inout [Float], ids: [Int]) {
        let count = logits.count
        for id in ids where id >= 0 && id < count {
            logits[id] = -.infinity
        }
    }

    /// Suppress a contiguous range of token IDs in-place.
    public static func suppress(_ logits: inout [Float], range: Range<Int>) {
        let clamped = range.clamped(to: 0 ..< logits.count)
        guard !clamped.isEmpty else { return }
        for i in clamped {
            logits[i] = -.infinity
        }
    }

    /// Apply OpenAI Whisper's `ApplyTimestampRules` in-place on CPU Float32 logits.
    public static func applyTimestampRules(
        _ logits: inout [Float],
        generated: [Int],
        timestampBegin: Int,
        endOfText: Int,
        noTimestamps: Int,
        maxInitialTimestampIndex: Int? = nil,
        maxWindowTimestampIndex: Int? = nil
    ) {
        let length = logits.count
        guard timestampBegin < length else { return }

        suppress(&logits, range: noTimestamps ..< (noTimestamps + 1))

        if let maxWindowIdx = maxWindowTimestampIndex {
            let cutoff = timestampBegin + maxWindowIdx + 1
            if cutoff < length {
                suppress(&logits, range: cutoff ..< length)
            }
        }

        let lastWasTimestamp = (generated.last ?? -1) >= timestampBegin
        let penultimateWasTimestamp =
            generated.count < 2 || generated[generated.count - 2] >= timestampBegin

        if lastWasTimestamp {
            if penultimateWasTimestamp {
                // Two consecutive timestamps (or opening timestamp) -> must emit text or EOT.
                suppress(&logits, range: timestampBegin ..< length)
            } else {
                // Closed a segment -> next must be a timestamp or EOT.
                suppress(&logits, range: 0 ..< endOfText)
            }
        }

        if let lastTimestamp = generated.last(where: { $0 >= timestampBegin }) {
            let firstAllowed =
                (lastWasTimestamp && !penultimateWasTimestamp)
                ? lastTimestamp
                : lastTimestamp + 1
            suppress(&logits, range: timestampBegin ..< firstAllowed)
        }

        if generated.isEmpty {
            // Must begin with a timestamp token.
            suppress(&logits, range: 0 ..< timestampBegin)
            if let maxInitial = maxInitialTimestampIndex {
                let cutoff = timestampBegin + maxInitial + 1
                if cutoff < length {
                    suppress(&logits, range: cutoff ..< length)
                }
            }
            return
        }

        // Force a timestamp when the total probability mass of timestamps outweighs
        // any single text/EOT token.
        #if canImport(Accelerate)
        var maxVal: Float = -.infinity
        var maxText: Float = -.infinity
        logits.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_maxv(base, 1, &maxVal, vDSP_Length(length))
            if timestampBegin > 0 {
                vDSP_maxv(base, 1, &maxText, vDSP_Length(timestampBegin))
            }
        }
        guard maxVal.isFinite else { return }

        var shifted = [Float](repeating: 0, count: length)
        var negMax = -maxVal
        logits.withUnsafeBufferPointer { src in
            shifted.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                vDSP_vsadd(s, 1, &negMax, d, 1, vDSP_Length(length))
                var n = Int32(length)
                vvexpf(d, d, &n)
            }
        }
        var sumAllF: Float = 0
        var sumTsF: Float = 0
        shifted.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_sve(base, 1, &sumAllF, vDSP_Length(length))
            let tsCount = length - timestampBegin
            if tsCount > 0 {
                vDSP_sve(base.advanced(by: timestampBegin), 1, &sumTsF, vDSP_Length(tsCount))
            }
        }
        let sumAll = Double(sumAllF)
        let sumTs = Double(sumTsF)
        guard sumAll > 0, sumTs > 0 else { return }
        let logZ = Double(maxVal) + log(sumAll)
        let timestampLogprob = Double(maxVal) + log(sumTs) - logZ
        let maxTextLogprob = Double(maxText) - logZ
        #else
        var maxVal = -Float.infinity
        for v in logits where v > maxVal {
            maxVal = v
        }
        guard maxVal.isFinite else { return }

        var sumAll: Double = 0
        var sumTs: Double = 0
        var maxText = -Float.infinity
        for i in 0 ..< length {
            let v = logits[i]
            if v == -.infinity { continue }
            let e = exp(Double(v - maxVal))
            sumAll += e
            if i >= timestampBegin {
                sumTs += e
            } else if v > maxText {
                maxText = v
            }
        }
        guard sumAll > 0, sumTs > 0 else { return }
        let logZ = Double(maxVal) + log(sumAll)
        let timestampLogprob = Double(maxVal) + log(sumTs) - logZ
        let maxTextLogprob = Double(maxText) - logZ
        #endif

        if timestampLogprob > maxTextLogprob {
            suppress(&logits, range: 0 ..< timestampBegin)
        }
    }

    /// Pick argmax (greedy, `temperature <= 0`) or sample from temperature-scaled softmax.
    public static func sampleToken(logits: [Float], temperature: Float) -> Int {
        guard !logits.isEmpty else { return 0 }
        if temperature <= 0 {
            var bestIdx = 0
            var bestVal = -Float.infinity
            for i in 0 ..< logits.count {
                let v = logits[i]
                if v > bestVal {
                    bestVal = v
                    bestIdx = i
                }
            }
            return bestIdx
        }

        let invT = Double(1.0 / temperature)
        var maxScaled = -Double.infinity
        for v in logits where v.isFinite {
            let s = Double(v) * invT
            if s > maxScaled { maxScaled = s }
        }
        guard maxScaled.isFinite else { return 0 }

        var weights = [Double](repeating: 0, count: logits.count)
        var total: Double = 0
        for i in 0 ..< logits.count {
            let v = logits[i]
            guard v.isFinite else { continue }
            let w = exp(Double(v) * invT - maxScaled)
            weights[i] = w
            total += w
        }
        guard total > 0 else { return 0 }
        var r = Double.random(in: 0 ..< total)
        for i in 0 ..< weights.count {
            r -= weights[i]
            if r <= 0 { return i }
        }
        return logits.count - 1
    }

    /// Detect degenerate greedy repetition loops (1-token runaway or 2..8-token periodic cycles)
    /// on non-timestamp tokens. Thresholds stay high enough that legitimate repeated speech
    /// (e.g. "pięć, pięć, pięć, pięć, pięć") is never clipped.
    /// Returns the number of trailing text tokens to trim when triggered.
    public static func detectRepetitionLoop(
        textTokens: [Int],
        minSingleRepeat: Int = 12,
        minCycleRepeat: Int = 8,
        maxCycleLength: Int = 8
    ) -> Int? {
        let n = textTokens.count
        if n >= minSingleRepeat {
            let last = textTokens[n - 1]
            var run = 1
            while run < n && textTokens[n - 1 - run] == last {
                run += 1
            }
            if run >= minSingleRepeat {
                return run - 1
            }
        }

        for period in 2 ... maxCycleLength {
            let needed = period * minCycleRepeat
            guard n >= needed else { continue }
            var matched = true
            for offset in 0 ..< (needed - period) {
                if textTokens[n - 1 - offset] != textTokens[n - 1 - offset - period] {
                    matched = false
                    break
                }
            }
            if matched {
                return period * (minCycleRepeat - 1)
            }
        }
        return nil
    }

    public struct WindowSegment: Sendable, Equatable {
        public let start: Double
        public let end: Double
        public let tokens: [Int]
    }

    /// Split a timestamped window after each paired timestamp boundary (`[start, text..., end]`).
    ///
    /// Fixes two upstream defects:
    /// 1. Single-segment windows (`cuts.isEmpty`) now honor their actual opening timestamp instead
    ///    of hardcoding `start = 0`.
    /// 2. All segment timestamps are clamped to `[0, windowSeconds]` with `end >= start`.
    public static func splitWindow(
        tokens: [Int],
        timestampBegin: Int,
        segmentFrames: Int
    ) -> (segments: [WindowSegment], seekFrames: Int) {
        guard !tokens.isEmpty else { return ([], segmentFrames) }

        let timePrecision = WhisperAudioConfig.timePrecision
        let inputStride = WhisperAudioConfig.inputStride
        let windowSeconds =
            Double(segmentFrames * WhisperAudioConfig.hopLength) / Double(WhisperAudioConfig.sampleRate)

        let isTimestamp = tokens.map { $0 >= timestampBegin }
        let singleTimestampEnding =
            tokens.count >= 2 && !isTimestamp[tokens.count - 2] && isTimestamp[tokens.count - 1]
        var cuts = (1 ..< max(tokens.count, 1)).filter { isTimestamp[$0 - 1] && isTimestamp[$0] }

        guard !cuts.isEmpty else {
            var start = 0.0
            if let firstTs = tokens.first(where: { $0 >= timestampBegin }) {
                start = min(windowSeconds, max(0.0, Double(firstTs - timestampBegin) * timePrecision))
            }
            var end = windowSeconds
            if let lastTs = tokens.last(where: { $0 >= timestampBegin }),
                let firstTs = tokens.first(where: { $0 >= timestampBegin }),
                lastTs > firstTs
            {
                end = min(windowSeconds, max(start, Double(lastTs - timestampBegin) * timePrecision))
            } else if let lastTs = tokens.last(where: { $0 >= timestampBegin }),
                tokens.first(where: { $0 >= timestampBegin }) == lastTs,
                tokens.last == lastTs,
                tokens.count > 1,
                lastTs > timestampBegin
            {
                // Window had no opening timestamp, only a closing one.
                start = 0.0
                end = min(windowSeconds, Double(lastTs - timestampBegin) * timePrecision)
            }
            return ([WindowSegment(start: start, end: end, tokens: tokens)], segmentFrames)
        }

        if singleTimestampEnding {
            cuts.append(tokens.count)
        }

        var segments: [WindowSegment] = []
        var lastCut = 0
        for cut in cuts {
            let slice = Array(tokens[lastCut ..< cut])
            guard !slice.isEmpty else {
                lastCut = cut
                continue
            }
            let rawStart =
                slice[0] >= timestampBegin
                ? Double(slice[0] - timestampBegin) * timePrecision
                : 0.0
            let rawEnd =
                slice[slice.count - 1] >= timestampBegin
                ? Double(slice[slice.count - 1] - timestampBegin) * timePrecision
                : windowSeconds
            let clampedStart = min(windowSeconds, max(0.0, rawStart))
            let clampedEnd = min(windowSeconds, max(clampedStart, rawEnd))
            segments.append(WindowSegment(start: clampedStart, end: clampedEnd, tokens: slice))
            lastCut = cut
        }

        if singleTimestampEnding {
            return (segments, segmentFrames)
        }

        let lastTsToken = tokens[lastCut - 1]
        let seekFrames = max(0, (lastTsToken - timestampBegin) * inputStride)
        return (segments, seekFrames > 0 ? seekFrames : segmentFrames)
    }

    /// Compute the incremental text suffix between two decoded strings (UTF-8 safe).
    public static func transcriptDelta(from previous: String, to current: String, complete: Bool = false)
        -> String?
    {
        guard current.count > previous.count, current.hasPrefix(previous) else {
            return complete && current != previous ? current : nil
        }
        let delta = String(current.dropFirst(previous.count))
        return delta.isEmpty ? nil : delta
    }
}
