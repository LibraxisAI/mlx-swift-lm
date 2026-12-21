import Foundation

#if canImport(Accelerate)
import Accelerate
#endif
#if canImport(Compression)
import Compression
#endif

/// CPU-side Whisper logit processing, timestamp rules, `no_speech` probability,
/// window splitting, quality flags, and repetition/cycle loop guard.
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

    /// Compute log-softmax probability of `tokenId` from post-mask unbiased logits.
    /// Returns `-Float.infinity` when `tokenId` is masked or logits are invalid.
    public static func tokenLogProbability(logits: [Float], tokenId: Int) -> Float {
        let length = logits.count
        guard tokenId >= 0, tokenId < length, length > 0 else { return -.infinity }
        let target = logits[tokenId]
        guard target.isFinite else { return -.infinity }
        #if canImport(Accelerate)
        var maxVal: Float = -.infinity
        logits.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_maxv(base, 1, &maxVal, vDSP_Length(length))
        }
        guard maxVal.isFinite else { return -.infinity }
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
        shifted.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_sve(base, 1, &sumAllF, vDSP_Length(length))
        }
        let sumAll = Double(sumAllF)
        guard sumAll > 0, sumAll.isFinite else { return -.infinity }
        return Float(Double(target - maxVal) - log(sumAll))
        #else
        var maxVal = -Float.infinity
        for v in logits where v > maxVal {
            maxVal = v
        }
        guard maxVal.isFinite else { return -.infinity }
        var sumAll: Double = 0
        for v in logits where v.isFinite {
            sumAll += exp(Double(v - maxVal))
        }
        guard sumAll > 0, sumAll.isFinite else { return -.infinity }
        return Float(Double(target - maxVal) - log(sumAll))
        #endif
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
                suppress(&logits, range: timestampBegin ..< length)
            } else {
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
            suppress(&logits, range: 0 ..< timestampBegin)
            if let maxInitial = maxInitialTimestampIndex {
                let cutoff = timestampBegin + maxInitial + 1
                if cutoff < length {
                    suppress(&logits, range: cutoff ..< length)
                }
            }
            return
        }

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
    /// on non-timestamp tokens. Returns the number of trailing text tokens to trim when triggered.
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

    /// Runaway token ceiling for a window of length `windowSeconds` (5 words/s * 2 tokens/word * 2x, floor 64).
    public static func runawayTokenBudget(windowSeconds: Double) -> Int {
        let raw = ceil(5.0 * max(0.0, windowSeconds) * 2.0 * 2.0)
        return max(64, Int(raw))
    }

    /// Detect repetitive phrase loops across timestamped segments within one window.
    public static func detectCrossSegmentRepetition(
        textTokens: [Int],
        minCycleRepeat: Int = 4,
        maxCycleLength: Int = 24,
        minTotalTokens: Int = 16
    ) -> Int? {
        let n = textTokens.count
        guard n >= minTotalTokens else { return nil }

        let singleRepeats = max(12, minTotalTokens)
        if n >= singleRepeats {
            let last = textTokens[n - 1]
            var run = 1
            while run < n && textTokens[n - 1 - run] == last {
                run += 1
            }
            if run >= singleRepeats {
                return run - 1
            }
        }

        guard maxCycleLength >= 2 else { return nil }
        for period in 2 ... maxCycleLength {
            let repeats = max(minCycleRepeat, (minTotalTokens + period - 1) / period)
            let needed = period * repeats
            guard n >= needed else { continue }
            var matched = true
            for offset in 0 ..< (needed - period) {
                if textTokens[n - 1 - offset] != textTokens[n - 1 - offset - period] {
                    matched = false
                    break
                }
            }
            if matched {
                return period * (repeats - 1)
            }
        }
        return nil
    }

    /// Trim `textTokenCount` trailing non-timestamp/non-special tokens from `generated` (and parallel `logprobs`).
    public static func trimTrailingTextTokens(
        generated: inout [Int],
        logprobs: inout [Float],
        textTokenCount: Int,
        timestampBegin: Int,
        specialTokenIds: Set<Int>
    ) {
        guard textTokenCount > 0, !generated.isEmpty else { return }
        let keepParallelLogprobs = logprobs.count == generated.count

        func popLast() {
            generated.removeLast()
            if keepParallelLogprobs, !logprobs.isEmpty {
                logprobs.removeLast()
            }
        }

        var remaining = textTokenCount
        while remaining > 0, let last = generated.last {
            popLast()
            if last < timestampBegin && !specialTokenIds.contains(last) {
                remaining -= 1
            }
        }

        while generated.count >= 2,
            generated[generated.count - 1] >= timestampBegin,
            generated[generated.count - 2] >= timestampBegin
        {
            popLast()
        }

        let hasText = generated.contains { $0 < timestampBegin && !specialTokenIds.contains($0) }
        if !hasText {
            generated.removeAll()
            if keepParallelLogprobs {
                logprobs.removeAll()
            }
        }
    }

    /// Compute zlib compression ratio (`utf8_bytes / compressed_bytes`) matching OpenAI Whisper.
    public static func compressionRatio(text: String) -> Float {
        let raw = Array(text.utf8)
        guard !raw.isEmpty else { return 1.0 }
        #if canImport(Compression)
        let dstCapacity = max(64, raw.count + 64)
        var dst = [UInt8](repeating: 0, count: dstCapacity)
        let encodedCount: Int = raw.withUnsafeBufferPointer { srcBuf in
            guard let srcBase = srcBuf.baseAddress else { return 0 }
            return dst.withUnsafeMutableBufferPointer { dstBuf in
                guard let dstBase = dstBuf.baseAddress else { return 0 }
                return compression_encode_buffer(
                    dstBase,
                    dstCapacity,
                    srcBase,
                    raw.count,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        guard encodedCount > 0 else { return 1.0 }
        // `COMPRESSION_ZLIB` emits raw deflate; add 6 bytes (RFC 1950 header + adler32) to match zlib.
        return Float(raw.count) / Float(encodedCount + 6)
        #else
        return 1.0
        #endif
    }

    /// Settled decode metrics of one window that produced text.
    public struct WindowMetrics: Sendable, Equatable {
        public let noSpeechProb: Float?
        public let avgLogprob: Float
        public let compressionRatio: Float
        public let tokenCount: Int

        public init(
            noSpeechProb: Float?,
            avgLogprob: Float,
            compressionRatio: Float,
            tokenCount: Int
        ) {
            self.noSpeechProb = noSpeechProb
            self.avgLogprob = avgLogprob
            self.compressionRatio = compressionRatio
            self.tokenCount = tokenCount
        }
    }

    /// Aggregated decode metrics of one transcription request.
    public struct DecodeMetrics: Sendable, Equatable {
        public let noSpeechProb: Float?
        public let avgLogprob: Float?
        public let compressionRatio: Float?

        public static let unmeasured = DecodeMetrics(
            noSpeechProb: nil, avgLogprob: nil, compressionRatio: nil)

        public init(noSpeechProb: Float?, avgLogprob: Float?, compressionRatio: Float?) {
            self.noSpeechProb = noSpeechProb.flatMap { $0.isFinite ? $0 : nil }
            self.avgLogprob = avgLogprob.flatMap { $0.isFinite ? $0 : nil }
            self.compressionRatio = compressionRatio.flatMap { $0.isFinite ? $0 : nil }
        }
    }

    /// Aggregate settled metrics across speech-producing windows.
    public static func aggregateDecodeMetrics(
        windows: [WindowMetrics],
        fullText: String
    ) -> DecodeMetrics {
        guard !windows.isEmpty, !fullText.isEmpty else { return .unmeasured }
        if windows.count == 1, let only = windows.first {
            return DecodeMetrics(
                noSpeechProb: only.noSpeechProb,
                avgLogprob: only.avgLogprob,
                compressionRatio: only.compressionRatio
            )
        }
        let noSpeechProb = windows.compactMap { window -> Float? in
            guard let value = window.noSpeechProb, value.isFinite else { return nil }
            return value
        }.min()
        var weightedSum = 0.0
        var weight = 0.0
        for window in windows where window.avgLogprob.isFinite && window.tokenCount > 0 {
            weightedSum += Double(window.avgLogprob) * Double(window.tokenCount)
            weight += Double(window.tokenCount)
        }
        let avgLogprob: Float? = weight > 0 ? Float(weightedSum / weight) : nil
        return DecodeMetrics(
            noSpeechProb: noSpeechProb,
            avgLogprob: avgLogprob,
            compressionRatio: compressionRatio(text: fullText)
        )
    }

    /// OpenAI Whisper joint silence gate: high `noSpeechProb` suppresses only when no text,
    /// low confidence (`avgLogprob < logprobThreshold`), or degraded across retries.
    /// Returns `false` unconditionally when `disableNoSpeechSuppression` is `true`.
    public static func shouldSuppressSilentWindow(
        noSpeechProb: Float?,
        noSpeechThreshold: Float?,
        avgLogprob: Float,
        logprobThreshold: Float?,
        hasTextTokens: Bool,
        degraded: Bool,
        disableNoSpeechSuppression: Bool = false
    ) -> Bool {
        guard !disableNoSpeechSuppression else { return false }
        guard let noSpeechProb, let noSpeechThreshold,
            noSpeechProb.isFinite, noSpeechThreshold.isFinite
        else {
            return false
        }
        guard noSpeechProb > noSpeechThreshold else { return false }
        if !hasTextTokens || degraded {
            return true
        }
        if let limit = logprobThreshold, limit.isFinite {
            return avgLogprob < limit
        }
        return false
    }

    /// `libraxis.stt-segment-seal.v1` §3.1 hard hallucination discard rule.
    /// When `disableNoSpeechSuppression` is `true`, skips the no-speech/logprob discard branch
    /// while still enforcing `compressionRatioThreshold`.
    public static func shouldDiscardSegment(
        noSpeechProb: Double?,
        avgLogprob: Double?,
        compressionRatio: Double?,
        noSpeechThreshold: Float?,
        logprobThreshold: Float?,
        compressionRatioThreshold: Float?,
        disableNoSpeechSuppression: Bool = false
    ) -> Bool {
        if let limit = compressionRatioThreshold,
            let compressionRatio,
            compressionRatio.isFinite,
            compressionRatio > Double(limit)
        {
            return true
        }
        if !disableNoSpeechSuppression,
            let noSpeechLimit = noSpeechThreshold,
            let logprobLimit = logprobThreshold,
            let noSpeechProb,
            let avgLogprob,
            noSpeechProb.isFinite,
            avgLogprob.isFinite,
            noSpeechProb > Double(noSpeechLimit),
            avgLogprob < Double(logprobLimit)
        {
            return true
        }
        return false
    }

    /// Compute additive `libraxis.stt-segment-seal.v1` §3.1 quality flags for a surviving segment.
    public static func qualityFlags(
        noSpeechProb: Double?,
        avgLogprob: Double?,
        compressionRatio: Double?,
        discardedInWindow: Bool,
        unalignedPhraseGrain: Bool
    ) -> [String] {
        var flags: [String] = []
        if let avgLogprob, avgLogprob.isFinite, avgLogprob < -0.7 {
            flags.append("low_logprob")
        }
        if let noSpeechProb, noSpeechProb.isFinite, noSpeechProb > 0.4 {
            flags.append("high_no_speech")
        }
        if let compressionRatio, compressionRatio.isFinite, compressionRatio > 2.0 {
            flags.append("high_compression_ratio")
        }
        if discardedInWindow {
            flags.append("discarded_hallucination_in_window")
        }
        if unalignedPhraseGrain {
            flags.append("unaligned_phrase_grain")
        }
        return flags
    }

    public struct WindowSegment: Sendable, Equatable {
        public let start: Double
        public let end: Double
        public let tokens: [Int]
        public let tokenRange: Range<Int>
    }

    /// Split a timestamped window after each paired timestamp boundary (`[start, text..., end]`).
    public static func splitWindow(
        tokens: [Int],
        timestampBegin: Int,
        segmentFrames: Int,
        includeUnfinishedTrailing: Bool = false
    ) -> (segments: [WindowSegment], seekFrames: Int) {
        guard !tokens.isEmpty else { return ([], segmentFrames) }

        let timePrecision = WhisperAudioConfig.timePrecision
        let inputStride = WhisperAudioConfig.inputStride
        let windowSeconds =
            Double(segmentFrames * WhisperAudioConfig.hopLength)
            / Double(WhisperAudioConfig.sampleRate)

        let isTimestamp = tokens.map { $0 >= timestampBegin }
        let singleTimestampEnding =
            tokens.count >= 2 && !isTimestamp[tokens.count - 2] && isTimestamp[tokens.count - 1]
        var cuts = (1 ..< max(tokens.count, 1)).filter { isTimestamp[$0 - 1] && isTimestamp[$0] }

        guard !cuts.isEmpty else {
            var start = 0.0
            if let firstTs = tokens.first(where: { $0 >= timestampBegin }) {
                start = min(
                    windowSeconds, max(0.0, Double(firstTs - timestampBegin) * timePrecision))
            }
            var end = windowSeconds
            if let lastTs = tokens.last(where: { $0 >= timestampBegin }),
                let firstTs = tokens.first(where: { $0 >= timestampBegin }),
                lastTs > firstTs
            {
                end = min(
                    windowSeconds, max(start, Double(lastTs - timestampBegin) * timePrecision))
            } else if let lastTs = tokens.last(where: { $0 >= timestampBegin }),
                tokens.first(where: { $0 >= timestampBegin }) == lastTs,
                tokens.last == lastTs,
                tokens.count > 1,
                lastTs > timestampBegin
            {
                start = 0.0
                end = min(windowSeconds, Double(lastTs - timestampBegin) * timePrecision)
            }
            return (
                [
                    WindowSegment(
                        start: start, end: end, tokens: tokens, tokenRange: 0 ..< tokens.count)
                ],
                segmentFrames
            )
        }

        if singleTimestampEnding {
            cuts.append(tokens.count)
        }

        var segments: [WindowSegment] = []
        var lastCut = 0
        for cut in cuts {
            let range = lastCut ..< cut
            let slice = Array(tokens[range])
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
            segments.append(
                WindowSegment(
                    start: clampedStart, end: clampedEnd, tokens: slice, tokenRange: range)
            )
            lastCut = cut
        }

        if singleTimestampEnding {
            return (segments, segmentFrames)
        }

        if includeUnfinishedTrailing {
            if lastCut < tokens.count {
                let trailingRange = lastCut ..< tokens.count
                let trailing = Array(tokens[trailingRange])
                if trailing.contains(where: { $0 < timestampBegin }) {
                    let rawStart =
                        trailing[0] >= timestampBegin
                        ? Double(trailing[0] - timestampBegin) * timePrecision
                        : 0.0
                    let rawEnd =
                        trailing[trailing.count - 1] >= timestampBegin
                        ? Double(trailing[trailing.count - 1] - timestampBegin) * timePrecision
                        : windowSeconds
                    let clampedStart = min(windowSeconds, max(0.0, rawStart))
                    let clampedEnd = min(windowSeconds, max(clampedStart, rawEnd))
                    segments.append(
                        WindowSegment(
                            start: clampedStart,
                            end: clampedEnd,
                            tokens: trailing,
                            tokenRange: trailingRange
                        )
                    )
                }
            }
            return (segments, segmentFrames)
        }

        let lastTsToken = tokens[lastCut - 1]
        let seekFrames = max(0, (lastTsToken - timestampBegin) * inputStride)
        return (segments, seekFrames > 0 ? seekFrames : segmentFrames)
    }

    /// Compute the incremental text suffix between two decoded strings (UTF-8 safe).
    public static func transcriptDelta(
        from previous: String,
        to current: String,
        complete: Bool = false
    ) -> String? {
        guard current.count > previous.count, current.hasPrefix(previous) else {
            return complete && current != previous ? current : nil
        }
        let delta = String(current.dropFirst(previous.count))
        return delta.isEmpty ? nil : delta
    }
}
