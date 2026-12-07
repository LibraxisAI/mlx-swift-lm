// Copyright © 2026 Eigen Labs.

import MLX

struct CBv2MTPGrammarRow {
    let batchIndex: Int
    var context: CBv2SamplerRow
    let stopTokens: Set<Int>
    let nonFinite: [Bool]
}

struct CBv2MTPGrammarPrefix {
    var tokens: [Int] = []
    var accepted = 0
    var failure: String?
    var nonFinite = false
    var finished = false
}

extension EngineLoopV2 {
    /// The same opt-in governs verification and ordinary seed/fallback state.
    /// A native-tracked engine joins only when its contract qualifies it.
    var grammarMTPEnabled: Bool {
        mtp?.config.constrainedSpeculation == true
            && (nativeShutdownState == nil || nativeConstrainedMTPVerification)
    }

    /// Mask each committed position with the ordinary sampler. `nextState`
    /// may intern states, so discarded drafts must never advance it. When the
    /// sampler and constraints support pure CPU prefix simulation, masks and
    /// samples all `1+k` columns in 1 GPU evaluation and confirms only the
    /// accepted prefix; otherwise falls back cleanly to serial column sampling.
    /// Returned tokens have already been confirmed and must commit even before
    /// an error. nil: a native engine faulted mid-walk, so nothing more may commit.
    func mtpSampleAndConfirmConstrainedPrefixes(
        logits: MLXArray, rows: [CBv2MTPGrammarRow], draftPacket: [Int32], depth: Int,
        commonLimit: Int, independentWidths: Bool, step: CBv2InFlightStep,
        nativeCommitHeld: inout Bool
    ) -> [CBv2RequestID: CBv2MTPGrammarPrefix]? {
        precondition(nativeShutdownState == nil || nativeConstrainedMTPVerification)
        var rows = rows
        var prefixes = rows.map { _ in CBv2MTPGrammarPrefix() }
        let limit = independentWidths ? depth + 1 : commonLimit
        var startColumn = 0

        if limit > 1, !rows.isEmpty, mtpGrammarColumnSubmittedForTesting == nil,
            let defaultSampler = sampler as? CBv2DefaultSampler
        {
            let rowLogits = concatenated(
                rows.map { row in
                    let batch = row.batchIndex
                    return logits[batch ..< batch + 1, 0 ..< limit, 0...]
                }, axis: 0)
            let draftsPerRow = rows.map { row in
                (0 ..< depth).map { Int(draftPacket[row.batchIndex * depth + $0]) }
            }
            if let batched = defaultSampler.mtpVerifyConstrainedWindow(
                logits: rowLogits, rows: rows.map(\.context),
                drafts: draftsPerRow, width: limit)
            {
                let flatTokens: [Int]
                if nativeShutdownState != nil {
                    guard
                        let values = mtpNativeGrammarColumn(
                            batched.tokens.reshaped([-1]), column: 0, step: step,
                            commitHeld: &nativeCommitHeld)
                    else { return nil }
                    flatTokens = values
                } else {
                    flatTokens = batched.tokens.reshaped([-1]).asArray(Int32.self).map(Int.init)
                }
                CBv2CoreInstrumentation.recordHostSync()

                var fallbackColumn: Int?
                for column in 0 ..< limit {
                    var active: [Int] = []
                    var failedAtColumn = false
                    var needsSerialFallback = false
                    for index in rows.indices where !prefixes[index].finished {
                        if rows[index].nonFinite[column] {
                            prefixes[index].nonFinite = true
                            prefixes[index].finished = true
                            failedAtColumn = true
                        } else if column >= batched.simulatedColumns[index] {
                            needsSerialFallback = true
                        } else {
                            active.append(index)
                        }
                    }
                    if failedAtColumn && column > 0 && !independentWidths { break }
                    if needsSerialFallback {
                        fallbackColumn = column
                        break
                    }
                    guard !active.isEmpty else { break }

                    var confirmedTokens: [Int] = []
                    var confirmedIDs: [CBv2RequestID] = []
                    confirmedTokens.reserveCapacity(active.count)
                    confirmedIDs.reserveCapacity(active.count)
                    for index in active {
                        let id = rows[index].context.id
                        if let colFailure = batched.failures[index][column] {
                            defaultSampler.latchTokenConstraintFailure(colFailure, for: id)
                        }
                        confirmedTokens.append(flatTokens[index * limit + column])
                        confirmedIDs.append(id)
                    }
                    sampler.confirmSampledTokens(confirmedTokens, requestIDs: confirmedIDs)

                    var commonFinished = false
                    for (index, token) in zip(active, confirmedTokens) {
                        let row = rows[index]
                        prefixes[index].tokens.append(token)
                        rows[index].context.outputTokens.append(token)
                        let failure = sampler.tokenConstraintFailure(for: row.context.id)
                        prefixes[index].failure = failure
                        let matches =
                            column < depth
                            && token == Int(draftPacket[row.batchIndex * depth + column])
                        if matches && failure == nil { prefixes[index].accepted += 1 }
                        let finished =
                            !matches || failure != nil || row.stopTokens.contains(token)
                            || rows[index].context.outputTokens.count >= row.context.maxTokens
                        prefixes[index].finished = finished
                        commonFinished = commonFinished || finished
                    }
                    if !independentWidths && commonFinished { break }
                }

                if let fallback = fallbackColumn {
                    startColumn = fallback
                } else {
                    return Dictionary(uniqueKeysWithValues: zip(rows.map(\.context.id), prefixes))
                }
            }
        }

        for column in startColumn ..< limit {
            var active: [Int] = []
            var failedAtColumn = false
            for index in rows.indices where !prefixes[index].finished {
                if rows[index].nonFinite[column] {
                    prefixes[index].nonFinite = true
                    prefixes[index].finished = true
                    failedAtColumn = true
                } else {
                    active.append(index)
                }
            }
            // Earlier columns have already advanced the grammar. Commit that
            // prefix even on failure, and stop common-width peers BEFORE they
            // confirm a token that reconciliation would later discard. At
            // column zero the failed row has no prefix and can simply retire.
            if failedAtColumn && column > 0 && !independentWidths { break }
            guard !active.isEmpty else { break }
            let contexts = active.map { rows[$0].context }
            let ids = contexts.map(\.id)
            let positionLogits = concatenated(
                active.map {
                    let batch = rows[$0].batchIndex
                    return logits[batch ..< batch + 1, column, 0...]
                }, axis: 0)
            let sampled = sampler.sample(
                logits: positionLogits, params: contexts.map(\.params), requestIDs: ids,
                stepIndex: stepCount, pendingSampledTokens: nil, rowContext: { contexts })
            let tokens: [Int]
            if nativeShutdownState != nil {
                guard
                    let values = mtpNativeGrammarColumn(
                        sampled, column: column, step: step, commitHeld: &nativeCommitHeld)
                else { return nil }
                tokens = values
            } else {
                tokens = sampled.asArray(Int32.self).map(Int.init)
            }
            CBv2CoreInstrumentation.recordHostSync()
            sampler.confirmSampledTokens(tokens, requestIDs: ids)

            var commonFinished = false
            for (index, token) in zip(active, tokens) {
                let row = rows[index]
                prefixes[index].tokens.append(token)
                rows[index].context.outputTokens.append(token)
                let failure = sampler.tokenConstraintFailure(for: row.context.id)
                prefixes[index].failure = failure
                let matches =
                    column < depth
                    && token == Int(draftPacket[row.batchIndex * depth + column])
                if matches && failure == nil { prefixes[index].accepted += 1 }
                let finished =
                    !matches || failure != nil || row.stopTokens.contains(token)
                    || rows[index].context.outputTokens.count >= row.context.maxTokens
                prefixes[index].finished = finished
                commonFinished = commonFinished || finished
            }
            if !independentWidths && commonFinished { break }
        }
        return Dictionary(uniqueKeysWithValues: zip(rows.map(\.context.id), prefixes))
    }

    /// Submit and read back one column under the native work protocol, never
    /// under finalize's commit lock, which is held again on a non-nil return.
    /// nil: native completion is sealed (any failure here seals it).
    func mtpNativeGrammarColumn(
        _ sampled: MLXArray, column: Int, step: CBv2InFlightStep, commitHeld: inout Bool
    ) -> [Int]? {
        guard let tracking = nativeShutdownState else {
            preconditionFailure("CBv2 MTP: native grammar column without native tracking")
        }
        if commitHeld {
            tracking.endCommit()
            commitHeld = false
        }
        do {
            if let handle = retainNativeWork([sampled]) { step.nativeRootIDs.append(handle) }
            try requireNativeWork()
            try withError { error in
                eval(sampled)
                try error.check()
            }
            try nativeWorkSubmitted()
            try mtpGrammarColumnSubmittedForTesting?(column)
        } catch {
            // First fault wins; an already sealed engine keeps its own reason.
            failNativeCompletion(.nativeWorkFailed)
            return nil
        }
        var tokens: [Int] = []
        guard completedNativeReadback({ tokens = sampled.asArray(Int32.self).map(Int.init) }),
            tracking.beginCommit()
        else { return nil }
        commitHeld = true
        return tokens
    }
}
