// Copyright © 2026 Eigen Labs.
//
// Row-local host state and dense logit masking for CBv2 token constraints.
// Ordinary batches never enter this file's mask construction path.
//
// Device masks: each row keeps a small LRU of uploaded `[1, vocab]` bool
// masks keyed by the constraint's opt-in `maskCacheKey`. A hit performs no
// O(vocab) host work and no upload; the hard mask is one `which` over the
// batch. Masked values are bitwise those of the historical
// takeAlong/putAlong construction (allowed logits unchanged, every other
// entry -infinity).
//
// Chained decode (opt-in, `CBv2TokenConstraint.allowsChainedDecode`): a
// speculative mask is built for step N+1 while step N's token is still on
// the GPU, from the state confirmed through N-1 and the budget N+1 will
// have. It is a pure function of that pair and latches nothing. Confirming
// step N's token either validates it (the confirmed state and budget equal
// the ones it used, so the unchained path would have built the same mask)
// or reports the row through `takeInvalidated()` for an exact redraw.

import MLX

/// Opt-in read-only transition inspection for 1-launch batched constrained MTP
/// verification. Implementations MUST be pure and side-effect free: calling
/// `peekNextState` for a speculative draft token that is later rejected MUST
/// NOT intern states, mutate caches, or alter subsequent `nextState` or
/// `allowedTokenIDs` results.
public protocol CBv2SpeculativePeekableTokenConstraint: CBv2TokenConstraint {
    /// Pure, non-interning transition preview. Returns the next state ID if
    /// `tokenID` is a valid transition from `state` and can be simulated on
    /// CPU without mutating or interning state, or `nil` otherwise.
    func peekNextState(state: Int, tokenID: Int) -> Int?
}

final class CBv2TokenConstraintSampler {
    /// The mask an in-flight chained successor was sampled under.
    private struct Speculation {
        let state: Int
        /// Confirmed tokens when the mask was built; the successor's sample is
        /// output index `consumed + 1`.
        let consumed: Int
        /// The impossible-state failure that mask produced, if any.
        let failure: String?
    }

    /// Bounded per-row LRU of uploaded masks.
    private struct MaskCache {
        static let capacity = 8
        private(set) var entries: [(key: Int, mask: MLXArray, isFullOpen: Bool)] = []

        mutating func lookup(_ key: Int, vocab: Int) -> (mask: MLXArray, isFullOpen: Bool)? {
            guard let index = entries.firstIndex(where: { $0.key == key }) else { return nil }
            let entry = entries.remove(at: index)
            guard entry.mask.dim(-1) == vocab else { return nil }
            entries.append(entry)
            return (entry.mask, entry.isFullOpen)
        }

        mutating func insert(_ key: Int, _ mask: MLXArray, isFullOpen: Bool) {
            entries.removeAll { $0.key == key }
            if entries.count == Self.capacity { entries.removeFirst() }
            entries.append((key, mask, isFullOpen))
        }
    }

    private struct RowState {
        let constraint: any CBv2TokenConstraint
        var state: Int
        var consumed: Int
        var failure: String?
        var speculation: Speculation?
        /// A validated speculative mask failed. The failure belongs to the
        /// successor's sample, so it is latched when that sample is
        /// confirmed, exactly where the unchained path would observe it.
        var successorFailure: String?
        var masks = MaskCache()
    }

    private var rows: [CBv2RequestID: RowState] = [:]
    private var invalidated: [CBv2RequestID] = []
    private var openRow: MLXArray?
    private var bitShifts32: MLXArray?
    private var partialOpenRow: (validBits: Int, vocab: Int, mask: MLXArray)?

    /// Test hooks: mask builds that ran mask extraction + upload, and
    /// cached-mask reuses.
    private(set) var maskBuildCount = 0
    private(set) var maskCacheHitCount = 0

    var hasRows: Bool { !rows.isEmpty }

    func hasRows(in ids: [CBv2RequestID]) -> Bool {
        ids.contains { rows[$0] != nil }
    }

    func configure(_ descriptions: [CBv2SamplerRow]) {
        for row in descriptions {
            guard let constraint = row.tokenConstraint else {
                rows.removeValue(forKey: row.id)
                continue
            }
            let existing = rows[row.id]
            let sameConstraint =
                existing.map {
                    ObjectIdentifier($0.constraint) == ObjectIdentifier(constraint)
                } ?? false
            if let existing, sameConstraint, existing.consumed == row.outputTokens.count {
                continue
            }

            var rebuilt = RowState(
                constraint: constraint,
                state: constraint.initialState,
                consumed: 0,
                failure: nil)
            // Masks are a function of (constraint instance, key) only.
            if let existing, sameConstraint { rebuilt.masks = existing.masks }
            for token in row.outputTokens {
                guard
                    let next = constraint.nextState(
                        state: rebuilt.state, tokenID: token)
                else {
                    rebuilt.failure = CBv2TokenConstraintFailure.impossibleState
                    break
                }
                rebuilt.state = next
                rebuilt.consumed += 1
            }
            rows[row.id] = rebuilt
        }
    }

    /// A speculative sample starts a new chain epoch: invalidations reported
    /// for any earlier successor are stale.
    func beginSpeculation() {
        invalidated.removeAll(keepingCapacity: true)
    }

    /// Apply a per-row mask to `[B, vocab]` or `[B, width, vocab]` logits.
    /// The unconstrained path returns the original array without a mask.
    ///
    /// `speculative`: every row has exactly one launched-but-unconfirmed
    /// sample (chained decode). Masks use the confirmed state with the
    /// successor's budget and latch nothing; see the file header.
    func mask(
        _ logits: MLXArray, requestIDs: [CBv2RequestID], speculative: Bool = false
    ) -> MLXArray {
        guard hasRows(in: requestIDs) else { return logits }

        let vocab = logits.dim(-1)
        var rowMasks: [MLXArray] = []
        rowMasks.reserveCapacity(requestIDs.count)
        var allFullOpen = true
        for id in requestIDs {
            guard var row = rows[id] else {
                rowMasks.append(open(vocab: vocab))
                continue
            }
            let consumed = row.consumed + (speculative ? 1 : 0)
            let remaining = max(0, row.constraint.maxTokens - consumed)
            let key =
                row.failure == nil
                ? row.constraint.maskCacheKey(state: row.state, remainingTokens: remaining)
                : nil
            var failure: String?
            if let key, let cached = row.masks.lookup(key, vocab: vocab) {
                maskCacheHitCount += 1
                if !cached.isFullOpen { allFullOpen = false }
                rowMasks.append(cached.mask)
            } else {
                let built: (mask: MLXArray, failure: String?, isFullOpen: Bool)
                if row.failure == nil {
                    built = buildDeviceMask(
                        for: row.constraint, state: row.state, remaining: remaining, vocab: vocab)
                } else {
                    built = (
                        Self.deviceMask(allowed: [row.constraint.fallbackTokenID], vocab: vocab),
                        CBv2TokenConstraintFailure.impossibleState,
                        false
                    )
                }
                failure = built.failure
                if !built.isFullOpen { allFullOpen = false }
                maskBuildCount += 1
                if let key, failure == nil {
                    row.masks.insert(key, built.mask, isFullOpen: built.isFullOpen)
                }
                rowMasks.append(built.mask)
            }
            if speculative {
                row.speculation = Speculation(
                    state: row.state, consumed: row.consumed, failure: failure)
            } else {
                row.speculation = nil
                row.successorFailure = nil
                if let failure { row.failure = failure }
            }
            rows[id] = row
        }
        if allFullOpen { return logits }
        let mask = rowMasks.count == 1 ? rowMasks[0] : concatenated(rowMasks, axis: 0)
        let broadcastMask = logits.ndim == 3 ? mask.expandedDimensions(axis: 1) : mask
        return which(broadcastMask, logits, MLXArray(-Float.infinity).asType(logits.dtype))
    }

    /// Build a `[1, vocab]` bool mask for one constraint state. Uses packed
    /// GPU bit-unpacking and `.open` fast paths for `CBv2BitmaskTokenConstraint`
    /// while preserving exact legacy failure semantics.
    private func buildDeviceMask(
        for constraint: any CBv2TokenConstraint,
        state: Int,
        remaining: Int,
        vocab: Int
    ) -> (mask: MLXArray, failure: String?, isFullOpen: Bool) {
        guard vocab > 0 else {
            return (
                Self.deviceMask(allowed: [constraint.fallbackTokenID], vocab: max(0, vocab)),
                CBv2TokenConstraintFailure.impossibleState,
                false
            )
        }
        if let bitmask = constraint as? any CBv2BitmaskTokenConstraint {
            switch bitmask.tokenMask(state: state, remainingTokens: remaining) {
            case .impossible:
                let fallback = Self.deviceMask(allowed: [constraint.fallbackTokenID], vocab: vocab)
                return (fallback, CBv2TokenConstraintFailure.impossibleState, false)
            case .open(let validBits):
                guard validBits > 0, validBits <= vocab else {
                    let fallback = Self.deviceMask(
                        allowed: [constraint.fallbackTokenID], vocab: vocab)
                    return (fallback, CBv2TokenConstraintFailure.impossibleState, false)
                }
                if validBits == vocab {
                    return (open(vocab: vocab), nil, true)
                }
                return (partialOpen(validBits: validBits, vocab: vocab), nil, false)
            case .packedBitmask(let words, let validBits):
                guard validBits > 0 else {
                    let fallback = Self.deviceMask(
                        allowed: [constraint.fallbackTokenID], vocab: vocab)
                    return (fallback, CBv2TokenConstraintFailure.impossibleState, false)
                }
                if validBits > vocab,
                    Self.hasSetBit(in: words, startBitIndex: vocab, endBitExclusive: validBits)
                {
                    let fallback = Self.deviceMask(
                        allowed: [constraint.fallbackTokenID], vocab: vocab)
                    return (fallback, CBv2TokenConstraintFailure.impossibleState, false)
                }
                let effectiveBits = min(validBits, vocab)
                let vocabWordCount = (vocab - 1) / 32 + 1
                let effectiveWordCount = (effectiveBits - 1) / 32 + 1
                let copyWordCount = min(words.count, effectiveWordCount)
                var packedWords = [UInt32](repeating: 0, count: vocabWordCount)
                var hasAllowed = false
                let tailBits = effectiveBits % 32
                for wordIndex in 0 ..< copyWordCount {
                    var word = UInt32(bitPattern: words[wordIndex])
                    if tailBits != 0, wordIndex == effectiveWordCount - 1 {
                        word &= (UInt32(1) << UInt32(tailBits)) - 1
                    }
                    packedWords[wordIndex] = word
                    if word != 0 { hasAllowed = true }
                }
                guard hasAllowed else {
                    let fallback = Self.deviceMask(
                        allowed: [constraint.fallbackTokenID], vocab: vocab)
                    return (fallback, CBv2TokenConstraintFailure.impossibleState, false)
                }
                let packed = MLXArray(packedWords, [vocabWordCount, 1])
                let unpacked = (bitwiseAnd(packed, shifts32()) .!= MLXArray(UInt32(0)))
                    .reshaped([1, vocabWordCount * 32])
                let mask = vocabWordCount * 32 == vocab ? unpacked : unpacked[0..., 0 ..< vocab]
                return (mask, nil, false)
            }
        }

        var allowed = constraint.allowedTokenIDs(state: state, remainingTokens: remaining)
        var failure: String?
        if allowed.isEmpty || allowed.contains(where: { $0 < 0 || $0 >= vocab }) {
            failure = CBv2TokenConstraintFailure.impossibleState
            allowed = [constraint.fallbackTokenID]
        }
        return (Self.deviceMask(allowed: allowed, vocab: vocab), failure, false)
    }

    private static func hasSetBit(
        in words: [Int32], startBitIndex: Int, endBitExclusive: Int
    ) -> Bool {
        guard startBitIndex >= 0, startBitIndex < endBitExclusive, !words.isEmpty else {
            return false
        }
        let startWord = startBitIndex / 32
        guard startWord < words.count else { return false }
        let startBit = startBitIndex % 32
        let endWord = (endBitExclusive - 1) / 32
        let endBit = endBitExclusive % 32
        let lastWord = min(endWord, words.count - 1)
        for wordIndex in startWord ... lastWord {
            var word = UInt32(bitPattern: words[wordIndex])
            if wordIndex == startWord, startBit != 0 {
                word &= UInt32.max << UInt32(startBit)
            }
            if wordIndex == endWord, endBit != 0 {
                word &= (UInt32(1) << UInt32(endBit)) - 1
            }
            if word != 0 { return true }
        }
        return false
    }

    /// `[1, vocab]` bool, true exactly at `allowed`. An out-of-range id
    /// (only possible for a malformed fallback) yields an all-false row,
    /// i.e. every logit -infinity, as before.
    private static func deviceMask(allowed: [Int], vocab: Int) -> MLXArray {
        var flags = [Bool](repeating: false, count: vocab)
        if allowed.allSatisfy({ $0 >= 0 && $0 < vocab }) {
            for token in allowed { flags[token] = true }
        }
        return MLXArray(flags).reshaped([1, vocab])
    }

    private func shifts32() -> MLXArray {
        if let bitShifts32 { return bitShifts32 }
        let shifts = MLXArray((0 ..< 32).map { UInt32(1) << UInt32($0) }, [1, 32])
        bitShifts32 = shifts
        return shifts
    }

    private func partialOpen(validBits: Int, vocab: Int) -> MLXArray {
        if let partialOpenRow,
            partialOpenRow.validBits == validBits,
            partialOpenRow.vocab == vocab
        {
            return partialOpenRow.mask
        }
        var flags = [Bool](repeating: false, count: vocab)
        for index in 0 ..< validBits { flags[index] = true }
        let mask = MLXArray(flags).reshaped([1, vocab])
        partialOpenRow = (validBits: validBits, vocab: vocab, mask: mask)
        return mask
    }

    private func open(vocab: Int) -> MLXArray {
        if let openRow, openRow.dim(-1) == vocab { return openRow }
        let row = MLXArray.ones([1, vocab], type: Bool.self)
        openRow = row
        return row
    }

    func confirm(tokens: [Int], requestIDs: [CBv2RequestID]) {
        precondition(tokens.count == requestIDs.count)
        for (token, id) in zip(tokens, requestIDs) {
            guard var row = rows[id] else { continue }
            let speculation = row.speculation
            row.speculation = nil
            if let pending = row.successorFailure {
                row.failure = pending
                row.successorFailure = nil
            }
            if row.failure == nil {
                if let next = row.constraint.nextState(state: row.state, tokenID: token) {
                    row.state = next
                    row.consumed += 1
                } else {
                    row.failure = CBv2TokenConstraintFailure.impossibleState
                }
            }
            if let speculation {
                // The successor's mask is exact iff it was built from this
                // confirmed state and budget. A failed row finishes at this
                // boundary (its successor is discarded); report it anyway so
                // the engine, not this class, decides.
                if row.failure == nil, speculation.state == row.state,
                    speculation.consumed + 1 == row.consumed
                {
                    row.successorFailure = speculation.failure
                } else {
                    invalidated.append(id)
                }
            }
            rows[id] = row
        }
    }

    /// Rows whose chained successor was sampled under a mask the confirmed
    /// token invalidated (take semantics).
    func takeInvalidated() -> [CBv2RequestID] {
        defer { invalidated.removeAll(keepingCapacity: true) }
        return invalidated
    }

    func failure(for id: CBv2RequestID) -> String? {
        rows[id]?.failure
    }

    func latchFailure(_ failure: String, for id: CBv2RequestID) {
        guard var row = rows[id] else { return }
        if row.failure == nil {
            row.failure = failure
            rows[id] = row
        }
    }

    /// Build `[B, width, vocab]` bool masks for constrained MTP verification
    /// without advancing or interning committed FSM state.
    ///
    /// Column `0` uses each row's confirmed `(state, consumed)`. Columns
    /// `c > 0` simulate transitions over `drafts[row][0 ..< c]` purely via
    /// `CBv2SpeculativePeekableTokenConstraint` or `CBv2FreeSpanTokenConstraint`.
    /// Returns `nil` when any constrained row cannot be simulated purely on CPU
    /// (caller falls back to serial column-by-column verification).
    func speculativeVerifyMasks(
        rows descriptions: [CBv2SamplerRow],
        drafts: [[Int]],
        width: Int,
        vocab: Int
    ) -> (masks: MLXArray, failures: [[String?]], simulatedColumns: [Int])? {
        guard width > 0, descriptions.count == drafts.count else { return nil }
        configure(descriptions)

        var batchMasks: [MLXArray] = []
        batchMasks.reserveCapacity(descriptions.count)
        var allFailures: [[String?]] = []
        allFailures.reserveCapacity(descriptions.count)
        var simulatedColumns: [Int] = []
        simulatedColumns.reserveCapacity(descriptions.count)

        for (rowIndex, description) in descriptions.enumerated() {
            let id = description.id
            guard var row = rows[id] else {
                let openRowMask = broadcast(open(vocab: vocab), to: [width, vocab])
                    .reshaped([1, width, vocab])
                batchMasks.append(openRowMask)
                allFailures.append([String?](repeating: nil, count: width))
                simulatedColumns.append(width)
                continue
            }

            let peekable = row.constraint as? any CBv2SpeculativePeekableTokenConstraint
            let freeSpan = row.constraint as? any CBv2FreeSpanTokenConstraint
            if width > 1 && peekable == nil && freeSpan == nil {
                return nil
            }

            var simState = row.state
            var simConsumed = row.consumed
            var simFailure = row.failure
            var diverged = false
            var simulated = 0
            var columnMasks: [MLXArray] = []
            columnMasks.reserveCapacity(width)
            var columnFailures: [String?] = []
            columnFailures.reserveCapacity(width)

            for column in 0 ..< width {
                if column > 0 && !diverged {
                    guard column - 1 < drafts[rowIndex].count else { return nil }
                    let draftToken = drafts[rowIndex][column - 1]
                    if simFailure != nil {
                        diverged = true
                    } else if let peekable {
                        if let next = peekable.peekNextState(state: simState, tokenID: draftToken) {
                            simState = next
                            simConsumed += 1
                        } else {
                            // Draft is either invalid (masked out at `column - 1`) or
                            // unpeekable without interning. Keep column 0..<column
                            // valid; if the walk ever reaches `column`, caller falls back.
                            diverged = true
                        }
                    } else if let freeSpan,
                        freeSpan.isFreeSpan(state: simState),
                        freeSpan.isFreeSpanContinuation(state: simState, tokenID: draftToken)
                    {
                        simConsumed += 1
                    } else {
                        return nil
                    }
                }

                if diverged {
                    columnMasks.append(open(vocab: vocab))
                    columnFailures.append(nil)
                    continue
                }

                let remaining = max(0, row.constraint.maxTokens - simConsumed)
                let key =
                    simFailure == nil
                    ? row.constraint.maskCacheKey(state: simState, remainingTokens: remaining)
                    : nil
                var colFailure = simFailure
                if let key, let cached = row.masks.lookup(key, vocab: vocab) {
                    maskCacheHitCount += 1
                    columnMasks.append(cached.mask)
                } else {
                    let built: (mask: MLXArray, failure: String?, isFullOpen: Bool)
                    if simFailure == nil {
                        built = buildDeviceMask(
                            for: row.constraint, state: simState, remaining: remaining,
                            vocab: vocab)
                    } else {
                        built = (
                            Self.deviceMask(
                                allowed: [row.constraint.fallbackTokenID], vocab: vocab),
                            CBv2TokenConstraintFailure.impossibleState,
                            false
                        )
                    }
                    colFailure = built.failure
                    maskBuildCount += 1
                    if let key, colFailure == nil {
                        row.masks.insert(key, built.mask, isFullOpen: built.isFullOpen)
                    }
                    columnMasks.append(built.mask)
                }
                if let colFailure { simFailure = colFailure }
                columnFailures.append(colFailure)
                simulated = column + 1
            }

            // Persist only pure device-mask LRU updates; committed state is untouched.
            if var stored = rows[id] {
                stored.masks = row.masks
                rows[id] = stored
            }
            let stackedRow =
                columnMasks.count == 1
                ? columnMasks[0].reshaped([1, 1, vocab])
                : concatenated(columnMasks, axis: 0).reshaped([1, width, vocab])
            batchMasks.append(stackedRow)
            allFailures.append(columnFailures)
            simulatedColumns.append(simulated)
        }

        let masks = batchMasks.count == 1 ? batchMasks[0] : concatenated(batchMasks, axis: 0)
        return (masks, allFailures, simulatedColumns)
    }

    func confirmedState(for id: CBv2RequestID, outputTokenCount: Int) -> Int? {
        guard let row = rows[id], row.failure == nil, row.consumed == outputTokenCount else {
            return nil
        }
        return row.state
    }

    func requestDidFinish(_ id: CBv2RequestID) {
        rows.removeValue(forKey: id)
    }
}
