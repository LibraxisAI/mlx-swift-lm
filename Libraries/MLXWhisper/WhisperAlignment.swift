import Foundation

/// Pure-Swift OpenAI `whisper/timing.py` cross-attention DTW word aligner and
/// honest proportional-split fallback.
public enum WhisperAlignment {
    public static let encoderFrameSeconds: Double = 0.02
    private static let medianWidth: Int = 7
    private static let prependedPunctuation: Set<Character> = [
        "\"", "'", "“", "¿", "(", "[", "{", "-",
    ]
    private static let appendedPunctuation: Set<String> = [
        "\"", "'", ".", "。", ",", "，", "!", "！", "?", "？", ":", "：", "”", ")", "]", "}", "、",
    ]

    public struct AlignedWord: Sendable, Equatable {
        public let word: WhisperWord
        public let tokenRange: Range<Int>

        public init(word: WhisperWord, tokenRange: Range<Int>) {
            self.word = word
            self.tokenRange = tokenRange
        }
    }

    /// Align cross-attention QK matrices to word timings (`timingSource == "dtw"`).
    /// Returns `nil` when alignment heads, shapes, or DTW jumps cannot measure any lexical word.
    public static func alignWords(
        alignment: WhisperAlignmentData,
        tokenizer: WhisperTokenizer,
        windowOffsetSeconds: Double = 0.0,
        windowDurationSeconds: Double? = nil
    ) -> [WhisperWord]? {
        alignWordsWithTokenSpans(
            alignment: alignment,
            tokenizer: tokenizer,
            windowOffsetSeconds: windowOffsetSeconds,
            windowDurationSeconds: windowDurationSeconds
        )?.map(\.word)
    }

    /// Same as `alignWords`, returning each aligned word together with its text-token span
    /// inside `alignment.textTokens` so segments can claim their measured words cleanly.
    public static func alignWordsWithTokenSpans(
        alignment: WhisperAlignmentData,
        tokenizer: WhisperTokenizer,
        windowOffsetSeconds: Double = 0.0,
        windowDurationSeconds: Double? = nil
    ) -> [AlignedWord]? {
        let tokens = alignment.textTokens
        guard !tokens.isEmpty else { return nil }

        let pieces = tokens.map { tokenizer.inner.convertIdToToken($0) ?? "" }
        let rawSpans = wordTokenSpans(pieces: pieces)
        guard !rawSpans.isEmpty else { return nil }

        var groups: [(text: String, start: Int, count: Int)] = []
        var pendingStart: Int? = nil
        var pendingCount = 0

        for span in rawSpans {
            let start = pendingStart ?? span.lowerBound
            let count = pendingCount + span.count
            let slice = Array(tokens[start ..< (start + count)])
            let decoded = tokenizer.inner.decode(tokens: slice, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if decoded.isEmpty {
                pendingStart = start
                pendingCount = count
            } else {
                groups.append((decoded, start, count))
                pendingStart = nil
                pendingCount = 0
            }
        }
        if pendingCount > 0, !groups.isEmpty {
            let lastIndex = groups.count - 1
            let start = groups[lastIndex].start
            let count = groups[lastIndex].count + pendingCount
            let slice = Array(tokens[start ..< (start + count)])
            let decoded = tokenizer.inner.decode(tokens: slice, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !decoded.isEmpty {
                groups[lastIndex] = (decoded, start, count)
            }
        }
        guard !groups.isEmpty else { return nil }
        guard groups.reduce(0, { $0 + $1.count }) == tokens.count else { return nil }

        let counts = groups.map(\.count)
        let texts = groups.map(\.text)
        guard
            var measured = alignMeasuredWords(
                alignment: alignment,
                wordTokenCounts: counts,
                wordTexts: texts
            )
        else {
            return nil
        }

        mergeWordPunctuation(&measured)
        let durationLimit = windowDurationSeconds
        let logprobs =
            alignment.tokenLogprobs.count == tokens.count ? alignment.tokenLogprobs : nil

        var output: [AlignedWord] = []
        output.reserveCapacity(measured.count)
        var previousEnd = 0.0
        for item in measured {
            if item.startSeconds + 1.0e-3 < previousEnd {
                return nil
            }
            let clampedStart: Double
            let clampedEnd: Double
            if let durationLimit {
                guard durationLimit.isFinite, durationLimit > 0 else { return nil }
                clampedStart = min(durationLimit, max(0.0, item.startSeconds))
                clampedEnd = min(durationLimit, max(clampedStart, item.endSeconds))
            } else {
                clampedStart = max(0.0, item.startSeconds)
                clampedEnd = max(clampedStart, item.endSeconds)
            }
            if clampedEnd <= clampedStart {
                return nil
            }
            previousEnd = clampedEnd

            let absStart = max(0.0, windowOffsetSeconds + clampedStart)
            let absEnd = max(absStart, windowOffsetSeconds + clampedEnd)
            let wordRange = item.tokenStart ..< (item.tokenStart + item.tokenLen)
            let probability: Double? = logprobs.flatMap { lp in
                guard item.tokenStart >= 0,
                    item.tokenStart + item.tokenLen <= lp.count,
                    item.tokenLen > 0
                else { return nil }
                var sum = 0.0
                for idx in wordRange {
                    let v = lp[idx]
                    guard v.isFinite else { return nil }
                    sum += Double(v)
                }
                let mean = exp(sum / Double(item.tokenLen))
                guard mean.isFinite else { return nil }
                return min(1.0, max(0.0, mean))
            }
            output.append(
                AlignedWord(
                    word: WhisperWord(
                        word: item.text,
                        start: absStart,
                        end: absEnd,
                        probability: probability,
                        timingSource: "dtw"
                    ),
                    tokenRange: wordRange
                )
            )
        }
        return output.isEmpty ? nil : output
    }

    /// Interpolate word boundaries proportionally by character length when DTW is unavailable.
    /// Always stamps `timingSource == "proportional_split"`.
    public static func proportionalWords(
        text: String,
        start: Double,
        end: Double
    ) -> [WhisperWord] {
        let rawWords = text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        guard !rawWords.isEmpty else { return [] }
        let safeStart = start.isFinite ? max(0.0, start) : 0.0
        let safeEnd = end.isFinite ? max(safeStart, end) : safeStart
        let span = max(0.0, safeEnd - safeStart)
        let weights = rawWords.map { max(1, $0.count) }
        let totalWeight = Double(weights.reduce(0, +))

        var words: [WhisperWord] = []
        words.reserveCapacity(rawWords.count)
        var cursor = safeStart
        for (idx, wordText) in rawWords.enumerated() {
            let wordEnd: Double
            if idx == rawWords.count - 1 {
                wordEnd = safeEnd
            } else {
                let share = totalWeight > 0 ? span * (Double(weights[idx]) / totalWeight) : 0.0
                wordEnd = min(safeEnd, cursor + share)
            }
            words.append(
                WhisperWord(
                    word: wordText,
                    start: cursor,
                    end: wordEnd,
                    probability: nil,
                    timingSource: "proportional_split"
                )
            )
            cursor = wordEnd
        }
        return words
    }

    /// Direct DTW solver over aligned `[head][row][frame]` QK tensors (exposed for unit tests).
    static func alignMeasuredWords(
        headQK: [[[Float]]],
        sotPrefixLen: Int,
        wordTokenCounts: [Int],
        wordTexts: [String],
        contentFrames: Int
    ) -> [MeasuredWord]? {
        let headCount = headQK.count
        guard headCount > 0,
            !wordTokenCounts.isEmpty,
            wordTokenCounts.count == wordTexts.count,
            contentFrames > 0
        else { return nil }
        let tokenRows = headQK[0].count
        guard tokenRows > sotPrefixLen + 2,
            headQK.allSatisfy({ $0.count == tokenRows })
        else { return nil }
        let firstFrameCount = headQK[0].first?.count ?? 0
        let frameCount = min(firstFrameCount, contentFrames)
        guard frameCount > 0,
            headQK.allSatisfy({ head in head.allSatisfy { $0.count >= frameCount } })
        else { return nil }

        var flat: [Float] = []
        flat.reserveCapacity(headCount * tokenRows * frameCount)
        for head in headQK {
            for row in head {
                flat.append(contentsOf: row.prefix(frameCount))
            }
        }
        let alignment = WhisperAlignmentData(
            headCount: headCount,
            rowCount: tokenRows,
            frameCount: frameCount,
            sotPrefixLen: sotPrefixLen,
            contentFrames: contentFrames,
            textTokens: Array(0 ..< max(0, tokenRows - sotPrefixLen - 2)),
            tokenLogprobs: [],
            qkValues: flat
        )
        return alignMeasuredWords(
            alignment: alignment,
            wordTokenCounts: wordTokenCounts,
            wordTexts: wordTexts
        )
    }

    // MARK: - Internal DTW Pipeline

    struct MeasuredWord: Equatable {
        var text: String
        var startSeconds: Double
        var endSeconds: Double
        var tokenStart: Int
        var tokenLen: Int
    }

    private static func alignMeasuredWords(
        alignment: WhisperAlignmentData,
        wordTokenCounts: [Int],
        wordTexts: [String]
    ) -> [MeasuredWord]? {
        let headCount = alignment.headCount
        let tokenRows = alignment.rowCount
        let rawFrames = alignment.frameCount
        let sotPrefixLen = alignment.sotPrefixLen
        let frameCount = min(rawFrames, alignment.contentFrames)
        guard headCount > 0,
            tokenRows > sotPrefixLen + 2,
            frameCount > 0,
            !wordTokenCounts.isEmpty,
            wordTokenCounts.count == wordTexts.count,
            alignment.qkValues.count == headCount * tokenRows * rawFrames
        else { return nil }

        let rowStart = sotPrefixLen
        let rowEnd = tokenRows - 1
        guard rowEnd > rowStart else { return nil }
        let rows = rowEnd - rowStart
        let textTokens = wordTokenCounts.reduce(0, +)
        guard rows - 1 == textTokens else { return nil }

        var weights: [[[Float]]] = []
        weights.reserveCapacity(headCount)
        var onsetWeights = [Float](repeating: 0.0, count: frameCount)
        let headScale = Float(headCount)

        for headIndex in 0 ..< headCount {
            var matrix = [[Float]](
                repeating: [Float](repeating: 0.0, count: frameCount),
                count: tokenRows
            )
            let headBase = headIndex * tokenRows * rawFrames
            for rowIndex in 0 ..< tokenRows {
                let rowBase = headBase + rowIndex * rawFrames
                for f in 0 ..< frameCount {
                    matrix[rowIndex][f] = alignment.qkValues[rowBase + f]
                }
                softmaxInPlace(&matrix[rowIndex])
            }
            var first = [matrix[rowStart]]
            medianFilterRows(&first, width: medianWidth)
            for f in 0 ..< frameCount {
                onsetWeights[f] += first[0][f] / headScale
            }
            zscoreTokenAxis(&matrix, frameCount: frameCount)
            medianFilterRows(&matrix, width: medianWidth)
            weights.append(matrix)
        }

        var mean = [[Float]](repeating: [Float](repeating: 0.0, count: frameCount), count: rows)
        for matrix in weights {
            for r in 0 ..< rows {
                let src = matrix[rowStart + r]
                for f in 0 ..< frameCount {
                    mean[r][f] += src[f] / headScale
                }
            }
        }

        let cost = mean.map { row in row.map { Double(-$0) } }
        let (textIndices, timeIndices) = dtw(cost: cost)
        var jumpTimes = computeJumpTimes(textIndices: textIndices, timeIndices: timeIndices)
        guard jumpTimes.count >= rows,
            let onset = firstPredictiveOnset(onsetWeights)
        else { return nil }
        jumpTimes[0] = Double(onset) * encoderFrameSeconds

        var boundaries: [Int] = [0]
        boundaries.reserveCapacity(wordTokenCounts.count + 1)
        var cursor = 0
        for count in wordTokenCounts {
            guard count > 0 else { return nil }
            cursor += count
            boundaries.append(cursor)
        }
        guard boundaries.last == textTokens else { return nil }

        var words: [MeasuredWord] = []
        words.reserveCapacity(wordTexts.count)
        var unmeasured: [MeasuredWord] = []

        for (index, rawText) in wordTexts.enumerated() {
            let start = jumpTimes[boundaries[index]]
            let endIndex = boundaries[index + 1]
            let end = jumpTimes[endIndex]
            let text = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return nil }

            var word = MeasuredWord(
                text: text,
                startSeconds: start,
                endSeconds: end,
                tokenStart: boundaries[index],
                tokenLen: endIndex - boundaries[index]
            )
            if end <= start {
                let punctuationOnly = text.allSatisfy { ch in
                    prependedPunctuation.contains(ch)
                        || appendedPunctuation.contains { $0.first == ch }
                }
                if !punctuationOnly {
                    unmeasured.removeAll()
                    continue
                }
                if appendedPunctuation.contains(text),
                    unmeasured.isEmpty,
                    !words.isEmpty,
                    words[words.count - 1].tokenStart + words[words.count - 1].tokenLen
                        == word.tokenStart
                {
                    let lastIdx = words.count - 1
                    words[lastIdx].text = joinWordText(words[lastIdx].text, word.text)
                    words[lastIdx].tokenLen =
                        (word.tokenStart + word.tokenLen) - words[lastIdx].tokenStart
                } else {
                    unmeasured.append(word)
                }
                continue
            }

            if let carriedStart = unmeasured.first?.tokenStart {
                var lead = ""
                for carried in unmeasured {
                    lead = joinWordText(lead, carried.text)
                }
                unmeasured.removeAll()
                word.text = joinWordText(lead, word.text)
                word.tokenLen += word.tokenStart - carriedStart
                word.tokenStart = carriedStart
            }
            words.append(word)
        }

        if !unmeasured.isEmpty {
            guard !words.isEmpty else { return nil }
            let lastIdx = words.count - 1
            for carried in unmeasured {
                if words[lastIdx].tokenStart + words[lastIdx].tokenLen == carried.tokenStart {
                    words[lastIdx].text = joinWordText(words[lastIdx].text, carried.text)
                    words[lastIdx].tokenLen += carried.tokenLen
                }
            }
        }
        return words.isEmpty ? nil : words
    }

    private static func joinWordText(_ left: String, _ right: String) -> String {
        if left.isEmpty { return right }
        let glued =
            left.allSatisfy { prependedPunctuation.contains($0) }
            || appendedPunctuation.contains(right)
        return glued ? "\(left)\(right)" : "\(left) \(right)"
    }

    static func wordTokenSpans(pieces: [String]) -> [Range<Int>] {
        var spans: [Range<Int>] = []
        var start = 0
        var count = 0
        for (index, piece) in pieces.enumerated() {
            if count > 0, pieceOpensWord(piece) {
                spans.append(start ..< (start + count))
                start = index
                count = 0
            }
            if count == 0 {
                start = index
            }
            count += 1
        }
        if count > 0 {
            spans.append(start ..< (start + count))
        }
        return spans
    }

    private static func pieceOpensWord(_ piece: String) -> Bool {
        guard let first = piece.first else { return false }
        return first == "Ġ" || first == " " || first == "Ċ" || first == "\n" || first == "▁"
    }

    private static func mergeWordPunctuation(_ words: inout [MeasuredWord]) {
        guard !words.isEmpty else { return }
        var idx = words.count - 1
        while idx > 0 {
            let prev = idx - 1
            let lead = words[prev].text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !lead.isEmpty, lead.allSatisfy({ prependedPunctuation.contains($0) }) {
                let taken = words[prev]
                words[idx].text =
                    lead + words[idx].text.trimmingCharacters(in: .whitespacesAndNewlines)
                words[idx].startSeconds = taken.startSeconds
                let endToken = words[idx].tokenStart + words[idx].tokenLen
                words[idx].tokenStart = taken.tokenStart
                words[idx].tokenLen = endToken - taken.tokenStart
                words[prev].text = ""
            }
            idx -= 1
        }

        var forward = 0
        while forward + 1 < words.count {
            let following = words[forward + 1].text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !words[forward].text.hasSuffix(" ") && appendedPunctuation.contains(following) {
                words[forward].text =
                    words[forward].text.trimmingCharacters(in: .whitespacesAndNewlines) + following
                words[forward].endSeconds = words[forward + 1].endSeconds
                words[forward].tokenLen =
                    (words[forward + 1].tokenStart + words[forward + 1].tokenLen)
                    - words[forward].tokenStart
                words[forward + 1].text = ""
            }
            forward += 1
        }
        words.removeAll { $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    }

    private static func softmaxInPlace(_ row: inout [Float]) {
        let maxVal = row.reduce(-Float.infinity, max)
        guard maxVal.isFinite else { return }
        var sum: Float = 0
        for i in row.indices {
            let e = exp(row[i] - maxVal)
            row[i] = e
            sum += e
        }
        guard sum > 0, sum.isFinite else { return }
        let inv = 1.0 / sum
        for i in row.indices {
            row[i] *= inv
        }
    }

    private static func zscoreTokenAxis(_ matrix: inout [[Float]], frameCount: Int) {
        guard !matrix.isEmpty else { return }
        let rows = Float(matrix.count)
        for frame in 0 ..< frameCount {
            var mean: Float = 0
            for r in matrix.indices {
                mean += matrix[r][frame]
            }
            mean /= rows
            var variance: Float = 0
            for r in matrix.indices {
                let delta = matrix[r][frame] - mean
                variance += delta * delta
            }
            variance /= rows
            let std = max(sqrt(variance), 1.0e-6)
            for r in matrix.indices {
                matrix[r][frame] = (matrix[r][frame] - mean) / std
            }
        }
    }

    private static func medianFilterRows(_ matrix: inout [[Float]], width: Int) {
        guard width >= 3, width % 2 == 1 else { return }
        let pad = width / 2
        var window = [Float](repeating: 0, count: width)
        for rowIndex in matrix.indices {
            let row = matrix[rowIndex]
            guard row.count > pad else { continue }
            var padded: [Float] = []
            padded.reserveCapacity(row.count + width)
            for idx in stride(from: pad, through: 1, by: -1) {
                padded.append(row[idx])
            }
            padded.append(contentsOf: row)
            for idx in 1 ... pad {
                padded.append(row[row.count - 1 - idx])
            }
            var filtered = row
            for idx in 0 ..< row.count {
                for w in 0 ..< width {
                    window[w] = padded[idx + w]
                }
                window.sort()
                filtered[idx] = window[pad]
            }
            matrix[rowIndex] = filtered
        }
    }

    private static func firstPredictiveOnset(_ scores: [Float]) -> Int? {
        var peakIndex: Int? = nil
        var peak: Float = -.infinity
        var floorVal: Float = .infinity
        for (idx, value) in scores.enumerated() where value.isFinite {
            if value > peak {
                peak = value
                peakIndex = idx
            }
            if value < floorVal {
                floorVal = value
            }
        }
        guard let bestIdx = peakIndex, peak > 0, (peak - floorVal) > Float.ulpOfOne else {
            return nil
        }
        let threshold = peak * 0.5
        var onset = bestIdx
        while onset > 0, scores[onset - 1] >= threshold {
            onset -= 1
        }
        return onset
    }

    private static func dtw(cost: [[Double]]) -> ([Int], [Int]) {
        let rows = cost.count
        let cols = cost.first?.count ?? 0
        var accum = [[Double]](
            repeating: [Double](repeating: .infinity, count: cols + 1),
            count: rows + 1
        )
        var trace = [[UInt8]](
            repeating: [UInt8](repeating: 0, count: cols + 1),
            count: rows + 1
        )
        accum[0][0] = 0
        if cols > 0 && rows > 0 {
            for col in 1 ... cols {
                for row in 1 ... rows {
                    let diag = accum[row - 1][col - 1]
                    let up = accum[row - 1][col]
                    let left = accum[row][col - 1]
                    let stepCost: Double
                    let kind: UInt8
                    if diag < up && diag < left {
                        stepCost = diag
                        kind = 0
                    } else if up < diag && up < left {
                        stepCost = up
                        kind = 1
                    } else {
                        stepCost = left
                        kind = 2
                    }
                    accum[row][col] = cost[row - 1][col - 1] + stepCost
                    trace[row][col] = kind
                }
            }
        }
        if !trace.isEmpty {
            for c in trace[0].indices {
                trace[0][c] = 2
            }
            for r in trace.indices {
                trace[r][0] = 1
            }
        }

        var row = rows
        var col = cols
        var path: [(Int, Int)] = []
        while row > 0 || col > 0 {
            path.append((max(0, row - 1), max(0, col - 1)))
            switch trace[row][col] {
            case 0:
                row = max(0, row - 1)
                col = max(0, col - 1)
            case 1:
                row = max(0, row - 1)
            default:
                col = max(0, col - 1)
            }
        }
        path.reverse()
        return (path.map(\.0), path.map(\.1))
    }

    private static func computeJumpTimes(textIndices: [Int], timeIndices: [Int]) -> [Double] {
        var jumps: [Double] = []
        jumps.reserveCapacity(textIndices.count)
        for idx in timeIndices.indices {
            if idx == 0 || textIndices[idx] > textIndices[idx - 1] {
                jumps.append(Double(timeIndices[idx]) * encoderFrameSeconds)
            }
        }
        return jumps
    }
}
