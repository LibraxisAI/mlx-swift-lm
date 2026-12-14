import Foundation
import MLX
import MLXRandom
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class CBv2RecurrentStateTests: XCTestCase {
    private final class RecurrentFixtureModel: CBv2RecurrentSteppableModel {
        let cbv2Capabilities: CBv2ModelCapabilities
        init(checkpoints: Bool = false) {
            var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
            capabilities.supportsRecurrentCheckpointReuse = checkpoints
            self.cbv2Capabilities = capabilities
        }
        let recurrentStateSpec: CBv2RecurrentStateSpec? = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0,
                convShape: [1, 1, 1], convDType: .float32,
                ssmShape: [1, 1, 1, 1], ssmDType: .float32)
        ])

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            preconditionFailure("fixture requires recurrent forward")
        }

        func forward(
            tokens: MLXArray, caches: [CBv2AttendingLayerCache],
            recurrentState: [CBv2RecurrentStateEvaluation]
        ) -> MLXArray {
            let B = tokens.dim(0)
            let L = tokens.dim(1)
            let qkv = MLXArray.zeros([B, 1, L, 1])
            for cache in caches {
                _ = cache.updateAndAttend(
                    queries: qkv, keys: qkv, values: qkv,
                    scale: 1, sinks: nil)
            }
            for evaluation in recurrentState {
                let previous = evaluation.inputState(modelLayerIndex: 0)
                let conv = (previous?.conv ?? MLXArray.zeros([1, 1, 1])) + 1
                let ssm = (previous?.ssm ?? MLXArray.zeros([1, 1, 1, 1])) + 1
                try! evaluation.stage(modelLayerIndex: 0, conv: conv, ssm: ssm)
            }
            // Greedy token 1 for every row/position.
            return broadcast(
                MLXArray([Float(0), Float(1)]).reshaped(1, 1, 2),
                to: [B, L, 2])
        }
    }

    private final class RecurrentMultimodalFixtureModel:
        CBv2PositionedMultimodalSteppableModel, CBv2PositionedRecurrentSteppableModel
    {
        let cbv2Capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        let recurrentStateSpec: CBv2RecurrentStateSpec? = CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0,
                convShape: [1, 1, 1], convDType: .float32,
                ssmShape: [1, 1, 1, 1], ssmDType: .float32)
        ])
        var supportsMultimodalPrefill: Bool { true }

        func embedPromptTokens(_ tokens: MLXArray) -> MLXArray {
            broadcast(tokens.asType(.float32)[0..., 0..., .newAxis], to: [1, tokens.dim(1), 1])
        }

        func forward(tokens: MLXArray, caches: [CBv2AttendingLayerCache]) -> MLXArray {
            preconditionFailure("fixture requires recurrent state")
        }

        func forward(
            tokens: MLXArray, inputEmbeddings: MLXArray,
            caches: [CBv2AttendingLayerCache]
        ) -> MLXArray {
            preconditionFailure("fixture requires recurrent state")
        }

        func forward(
            tokens: MLXArray, caches: [CBv2AttendingLayerCache],
            recurrentState: [CBv2RecurrentStateEvaluation]
        ) -> MLXArray {
            positionedForward(
                tokens: tokens, caches: caches, recurrentState: recurrentState,
                positionIds: nil)
        }

        func forward(
            tokens: MLXArray, caches: [CBv2AttendingLayerCache],
            recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
        ) -> MLXArray {
            positionedForward(
                tokens: tokens, caches: caches, recurrentState: recurrentState,
                positionIds: positionIds)
        }

        func forward(
            tokens: MLXArray, inputEmbeddings: MLXArray,
            caches: [CBv2AttendingLayerCache],
            recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
        ) -> MLXArray {
            positionedForward(
                tokens: tokens, caches: caches, recurrentState: recurrentState,
                positionIds: positionIds)
        }

        private func positionedForward(
            tokens: MLXArray, caches: [CBv2AttendingLayerCache],
            recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?
        ) -> MLXArray {
            precondition(positionIds?.shape == [3, 1, tokens.dim(1)])
            let qkv = MLXArray.zeros([1, 1, tokens.dim(1), 1])
            for cache in caches {
                _ = cache.updateAndAttend(
                    queries: qkv, keys: qkv, values: qkv, scale: 1, sinks: nil)
            }
            for evaluation in recurrentState {
                let previous = evaluation.inputState(modelLayerIndex: 0)
                try! evaluation.stage(
                    modelLayerIndex: 0,
                    conv: (previous?.conv ?? MLXArray.zeros([1, 1, 1])) + 1,
                    ssm: (previous?.ssm ?? MLXArray.zeros([1, 1, 1, 1])) + 1)
            }
            return broadcast(
                MLXArray([Float(0), Float(1)]).reshaped(1, 1, 2),
                to: [1, tokens.dim(1), 2])
        }
    }

    private var oneLayerSpec: CBv2RecurrentStateSpec {
        CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0,
                convShape: [1, 3, 8], convDType: .float16,
                ssmShape: [1, 2, 4, 4], ssmDType: .float32)
        ])
    }

    private func stage(
        _ value: Float, on state: CBv2RecurrentRequestState
    ) throws -> CBv2RecurrentStateEvaluation {
        let evaluation = try state.bind()
        try evaluation.stage(
            modelLayerIndex: 0,
            conv: MLXArray.full([1, 3, 8], values: MLXArray(value), dtype: .float16),
            ssm: MLXArray.full([1, 2, 4, 4], values: MLXArray(value), dtype: .float32))
        _ = try evaluation.evaluate()
        return evaluation
    }

    private func scalar(_ array: MLXArray?) -> Float {
        array![0, 0, 0].item(Float.self)
    }

    func testIndependentRowsAndJoinLeaveComposition() throws {
        let a = try CBv2RecurrentRequestState(spec: oneLayerSpec)
        let b = try CBv2RecurrentRequestState(spec: oneLayerSpec)
        try stage(11, on: a).commit()
        try stage(29, on: b).commit()

        XCTAssertEqual(scalar(a.state(modelLayerIndex: 0)?.conv), 11)
        XCTAssertEqual(scalar(b.state(modelLayerIndex: 0)?.conv), 29)

        // Join in reverse order, leave A, then rejoin. Object ownership, not
        // batch position, determines which recurrent history advances.
        let joined = [b, a]
        try stage(30, on: joined[0]).commit()
        XCTAssertEqual(scalar(a.state(modelLayerIndex: 0)?.conv), 11)
        XCTAssertEqual(scalar(b.state(modelLayerIndex: 0)?.conv), 30)
        try stage(12, on: a).commit()
        XCTAssertEqual(scalar(a.state(modelLayerIndex: 0)?.conv), 12)
        XCTAssertEqual(scalar(b.state(modelLayerIndex: 0)?.conv), 30)
    }

    func testChainedOneTokenRollbackRestoresExactPriorState() throws {
        let state = try CBv2RecurrentRequestState(spec: oneLayerSpec)
        XCTAssertEqual(state.materializedByteCount, 0)
        try stage(1, on: state).commit()
        XCTAssertEqual(state.materializedByteCount, state.byteCount)

        let accepted = try stage(2, on: state)
        let speculative = try stage(3, on: state)
        XCTAssertEqual(state.materializedByteCount, 3 * state.byteCount)
        try accepted.commit()
        try speculative.rollback()
        XCTAssertEqual(state.materializedByteCount, state.byteCount)

        let restored = state.state(modelLayerIndex: 0)!
        XCTAssertEqual(scalar(restored.conv), 2)
        XCTAssertEqual(restored.ssm![0, 0, 0, 0].item(Float.self), 2)
        try state.release()
        XCTAssertTrue(state.isReleased)
    }

    func testAdmissionChargesPeakRecurrentStateAndReleaseRestoresCapacity() throws {
        let kind = CBv2LayerKind(
            attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        let admission = AdmissionV2(
            layerKinds: [kind], bytesCapacity: 416,
            config: .init(
                watermarkFraction: 0, elementBytes: 2,
                fixedBytesPerRequest: 300))

        XCTAssertEqual(admission.estimatedBytes(forTokens: 4), 316)
        XCTAssertFalse(admission.canEverFit(promptTokens: 30, maxTokens: 0))
        try admission.reserve(id: CBv2RequestID(1), additionalTokens: 4)
        XCTAssertEqual(admission.bytesReserved, 316)
        XCTAssertThrowsError(
            try admission.reserve(id: CBv2RequestID(2), additionalTokens: 1))
        admission.releaseAll(id: CBv2RequestID(1))
        XCTAssertEqual(admission.bytesReserved, 0)
        try admission.reserve(id: CBv2RequestID(2), additionalTokens: 1)
        XCTAssertEqual(admission.bytesReserved, 304)
        admission.releaseAll(id: CBv2RequestID(2))
    }

    func testSchedulerPreemptionReleasesVictimFixedStateAccounting() throws {
        let kind = CBv2LayerKind(
            attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        let admission = AdmissionV2(
            layerKinds: [kind], bytesCapacity: 608,
            config: .init(
                watermarkFraction: 0, elementBytes: 2,
                fixedBytesPerRequest: 300))
        let scheduler = SchedulerV2(
            config: .init(
                maxConcurrentRequests: 2,
                maxBatchedTokensPerStep: 2,
                prefillChunkSize: 1,
                maxWaiting: 2),
            capacity: admission)
        try scheduler.enqueue(
            CBv2Request(
                id: CBv2RequestID(1), promptTokens: [1, 2], maxTokens: 1,
                priority: 10))
        try scheduler.enqueue(
            CBv2Request(
                id: CBv2RequestID(2), promptTokens: [3, 4], maxTokens: 1,
                priority: 0))

        let first = scheduler.plan()
        XCTAssertEqual(first.assignments.count, 2)
        XCTAssertEqual(admission.bytesReserved, 608)

        let second = scheduler.plan()
        XCTAssertEqual(second.preemptions, [CBv2RequestID(2)])
        XCTAssertEqual(second.assignments.map(\.id), [CBv2RequestID(1)])
        XCTAssertEqual(admission.bytesReserved, 308)
        admission.releaseAll(id: CBv2RequestID(1))
        XCTAssertEqual(admission.bytesReserved, 0)
    }

    func testEngineFinishRollsBackChainedGenerationAndReleasesState() async throws {
        let kinds = [
            CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(),
            layerKinds: kinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1,
                maxBatchedTokensPerStep: 8,
                prefillChunkSize: 8,
                maxWaiting: 2),
            admissionConfig: .init(watermarkFraction: 0))

        let stream = try engine.submit(
            CBv2Request(
                id: CBv2RequestID(99), promptTokens: [1], maxTokens: 1))
        var finished = false
        for await event in stream {
            if case .finished = event { finished = true }
        }
        XCTAssertTrue(finished)
        await engine.shutdown()

        XCTAssertTrue(engine.loopForTesting.recurrentStates.isEmpty)
        XCTAssertEqual(backend.bytesInUse, 0)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.capacity().kvBytesInUse, 0)
        XCTAssertEqual(engine.capacity().kvBytesReserved, 0)
    }

    func testCheckpointPublicationUsesUniqueReceiptAcrossImmediateSeededIDReuse() async throws {
        final class Publications: @unchecked Sendable {
            let lock = NSLock()
            private var values: [(CBv2RequestID, [Int])] = []
            func append(_ id: CBv2RequestID, _ positions: [Int]) {
                lock.lock(); values.append((id, positions)); lock.unlock()
            }
            var snapshot: [(CBv2RequestID, [Int])] {
                lock.lock(); defer { lock.unlock() }; return values
            }
        }
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "fixture-template", buildID: "fixture-build"))
        let publications = Publications()
        engine.setResidentPrefixPublicationHandler { publications.append($0, $1) }
        let donor = try engine.submit(.init(
            id: .init(77), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1001)))
        let cold = await cbv2SchedCollect(donor)
        XCTAssertEqual(cold.finishReason, .length)
        XCTAssertEqual(publications.snapshot.map(\.0), [.init(1001)])
        let next = try engine.submit(.init(
            id: .init(77), promptTokens: Array(repeating: 1, count: 3 * chunk + 1), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1002)))
        let warm = await cbv2SchedCollect(next)
        XCTAssertEqual(warm.finishReason, .length)
        XCTAssertEqual(warm.tokens, cold.tokens)
        XCTAssertEqual(warm.usage?.prefixCacheTier, .resident)
        XCTAssertEqual(warm.usage?.prefixCachePrefillTokensSaved, chunk)
        XCTAssertEqual(publications.snapshot.map(\.0), [.init(1001), .init(1002)])
        XCTAssertEqual(publications.snapshot.last?.1, [chunk, 3 * chunk])
        XCTAssertEqual(backend.bytesReserved, 0, "DONE follows donor backing release")
        await engine.shutdown()
        XCTAssertEqual(engine.hybridPrefixCache?.stats.retainedBytes, 0)
    }

    /// The resident bank keeps a checkpoint at the prompt end: its radix
    /// lookup reuses that endpoint when the next turn extends the prompt.
    /// Only the durable path skips the terminal boundary (export needs a
    /// token after it). A donor ending exactly on its second chunk end
    /// publishes both chunk ends, and a longer next turn restores the
    /// terminal one.
    func testResidentBankKeepsTheTerminalBoundaryForTheNextTurn() async throws {
        final class Publications: @unchecked Sendable {
            let lock = NSLock()
            private var values: [[Int]] = []
            func append(_ positions: [Int]) { lock.lock(); values.append(positions); lock.unlock() }
            var snapshot: [[Int]] { lock.lock(); defer { lock.unlock() }; return values }
        }
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "fixture-template", buildID: "fixture-build"))
        let publications = Publications()
        engine.setResidentPrefixPublicationHandler { publications.append($1) }
        let donor = await cbv2SchedCollect(try engine.submit(.init(
            id: .init(78), promptTokens: Array(repeating: 1, count: 2 * chunk), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1011))))
        XCTAssertEqual(donor.finishReason, .length)
        XCTAssertEqual(publications.snapshot.last, [chunk, 2 * chunk],
                       "the terminal boundary is published to the resident bank")
        let next = await cbv2SchedCollect(try engine.submit(.init(
            id: .init(79), promptTokens: Array(repeating: 1, count: 3 * chunk + 1), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(1012))))
        XCTAssertEqual(next.finishReason, .length)
        XCTAssertEqual(next.usage?.prefixCacheTier, .resident)
        XCTAssertEqual(next.usage?.prefixCachePrefillTokensSaved, 2 * chunk,
                       "the next turn restores the donor's terminal endpoint")
        XCTAssertEqual(backend.bytesReserved, 0)
        await engine.shutdown()
        XCTAssertEqual(engine.hybridPrefixCache?.stats.retainedBytes, 0)
    }

    func testMalformedCheckpointFallsBackAndReleasesAdoptionPinAndRequestState() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "fixture-template", buildID: "fixture-build"))
        let cache = try XCTUnwrap(engine.hybridPrefixCache)
        let badSpec = CBv2RecurrentStateSpec(layers: [.init(
            modelLayerIndex: 0, convShape: [1, 2, 1], convDType: .float32,
            ssmShape: [1, 1, 1, 1], ssmDType: .float32)])
        let roots = cache.capture(
            requestID: .init(900), position: chunk, chunkSize: chunk, spec: badSpec,
            layers: [0: .init(conv: MLXArray.zeros([1, 2, 1]), ssm: MLXArray.zeros([1, 1, 1, 1]))])
        asyncEval(roots)
        let prompt = Array(repeating: 1, count: chunk + 1)
        let kv = MLXArray.zeros([1, 1, chunk + 1, 1])
        asyncEval(kv)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(900), tokens: prompt, cacheSalt: nil,
                kv: [(keys: kv, values: kv, offset: chunk + 1)], backingBytes: kv.nbytes * 2
            ) { done.resume() }
        }
        let stream = try engine.submit(.init(id: .init(901), promptTokens: prompt, maxTokens: 1))
        let result = await cbv2SchedCollect(stream)
        XCTAssertEqual(result.finishReason, .length)
        XCTAssertEqual(result.tokens, [1])
        XCTAssertEqual(result.usage?.prefixCacheOutcome, .adoptionFailed)
        XCTAssertEqual(result.usage?.prefixCachePrefillTokensSaved, 0)
        XCTAssertEqual(cache.stats.lookupMatches, 1)
        XCTAssertEqual(cache.stats.adoptions, 0)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertTrue(engine.loopForTesting.recurrentStates.isEmpty)
        await engine.shutdown()
        XCTAssertEqual(cache.stats.retainedBytes, 0, "failed restoration must not strand the lookup pin")
    }

    func testHybridPlanSeparatesNonDivisibleBackingSlackFromExactPrefixDtype() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let model = RecurrentFixtureModel(checkpoints: true)
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "fixture-template", buildID: "fixture-build"))
        let cache = try XCTUnwrap(engine.hybridPrefixCache)
        let roots = cache.capture(
            requestID: .init(900), position: chunk, chunkSize: chunk,
            spec: try XCTUnwrap(model.recurrentStateSpec),
            layers: [0: .init(conv: MLXArray.zeros([1, 1, 1]), ssm: MLXArray.zeros([1, 1, 1, 1]))])
        asyncEval(roots)
        let prompt = Array(repeating: 1, count: chunk + 1)
        let backing = MLXArray.zeros([1, 1, 3 * chunk + 1, 1])
        asyncEval(backing)
        let bytes = backing.nbytes * 2
        XCTAssertNotEqual(bytes % chunk, 0)
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            cache.publish(
                requestID: .init(900), tokens: prompt, cacheSalt: nil,
                kv: [(keys: backing, values: backing, offset: 3 * chunk + 1)], backingBytes: bytes
            ) { done.resume() }
        }
        let overflowed = engine.hybridPrefixLookup(
            for: .init(id: .init(899), promptTokens: prompt, maxTokens: .max), cache: cache)
        XCTAssertNil(overflowed.adoption)
        XCTAssertEqual(cache.stats.lookupMatches, 0, "overflow refuses before pinning a donor")
        let lookup = engine.hybridPrefixLookup(
            for: .init(id: .init(901), promptTokens: prompt, maxTokens: 1), cache: cache)
        let adoption = try XCTUnwrap(lookup.adoption)
        XCTAssertEqual(adoption.plan.capacityReservationTokens, prompt.count + 1)
        XCTAssertEqual(adoption.plan.replayStart, chunk)
        XCTAssertEqual(adoption.plan.prefillTokensSaved, chunk)
        XCTAssertEqual(adoption.plan.fullKVBytesPerToken, 8)
        XCTAssertEqual(adoption.plan.stagedFullKVBytes, chunk * 8)
        XCTAssertGreaterThanOrEqual(adoption.plan.initialAdditionalCapacityBytes, bytes)
        // The independent request reservation survives loss of the bank's
        // reference before native adoption evaluates its source-copy graph.
        let admission = AdmissionV2(
            layerKinds: kinds, bytesCapacity: 1 << 20,
            config: .init(watermarkFraction: 0, elementBytes: 4))
        try admission.reserve(
            id: .init(901), additionalTokens: adoption.plan.capacityReservationTokens,
            additionalBytes: adoption.plan.initialAdditionalCapacityBytes)
        cache.endAdoption(pin: try XCTUnwrap(adoption.hybridPin))
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        let copied = try backend.makeSequenceState(
            adopting: adoption.prefix, plan: adoption.plan, layerKinds: kinds, maxLength: chunk + 2)
        XCTAssertGreaterThanOrEqual(admission.bytesReserved, bytes + (chunk + 2) * 8)
        eval(copied.compactMap { $0?.snapshot().keys })
        XCTAssertEqual(try XCTUnwrap(copied[0]).snapshot().offset, chunk)
        backend.release(copied)
        admission.releaseAll(id: .init(901))
        XCTAssertEqual(admission.bytesReserved, 0)
        await engine.shutdown()
    }

    func testTurn2HybridAdoptionSucceedsAtAdmissionCeilingAndReleasesPinAfterFirstStep() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let spec = try XCTUnwrap(RecurrentFixtureModel(checkpoints: true).recurrentStateSpec)
        let fixedBytes = try spec.fixedBytesPerRequest() * CBv2RecurrentStateSpec.maximumLiveGenerations
        let prompt = Array(repeating: 1, count: chunk + 2)
        // 8 bytes/token (float32, 1 kvHead, headDim 1). Size capacity so
        // Turn 2 with expanded maxTokens saturates admissibleBytesCapacity and
        // would fail with .skippedCapacity if donor kvBackingBytes were double-charged.
        let maxTokens = 40
        let exactTurn2Bytes = fixedBytes + (prompt.count + maxTokens) * 8
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: exactTurn2Bytes, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0, elementBytes: 4),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "fixture-template", buildID: "fixture-build"))
        let cache = try XCTUnwrap(engine.hybridPrefixCache)

        let turn1 = await cbv2SchedCollect(try engine.submit(.init(
            id: .init(1), promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(101))))
        XCTAssertEqual(turn1.finishReason, .length)
        let published = await cbv2SchedWait { cache.stats.entries == 1 }
        XCTAssertTrue(published)

        try engine.requireRequestCanEverFit(
            promptTokenCount: prompt.count, maxTokens: maxTokens)
        let turn2 = await cbv2SchedCollect(try engine.submit(.init(
            id: .init(2), promptTokens: prompt, maxTokens: maxTokens,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(102))))
        XCTAssertEqual(turn2.finishReason, .length)
        XCTAssertEqual(turn2.usage?.prefixCacheOutcome, .hit)
        XCTAssertEqual(turn2.usage?.prefixCachePrefillTokensSaved, chunk)
        let telemetry = engine.runtimeTelemetrySnapshot()
        XCTAssertEqual(telemetry.prefixCacheHits, 1)
        XCTAssertEqual(telemetry.prefixCacheSavedTokens, chunk)

        // Pin must be released after Step 1 so shrinking the bank drops all bytes.
        XCTAssertEqual(cache.resizeReservation(to: 0), 0)
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        await engine.shutdown()
        XCTAssertEqual(backend.bytesReserved, 0)
    }

    func testSkippedCapacityDoesNotInflateHybridPrefixCacheHitsTelemetry() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let spec = try XCTUnwrap(RecurrentFixtureModel(checkpoints: true).recurrentStateSpec)
        let fixedBytes = try spec.fixedBytesPerRequest() * CBv2RecurrentStateSpec.maximumLiveGenerations
        let prompt = Array(repeating: 1, count: chunk + 1)
        let oneRequestBytes = fixedBytes + (prompt.count + 1) * 8
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: oneRequestBytes + oneRequestBytes / 2, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 2, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 4, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0, elementBytes: 4),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "fixture-template", buildID: "fixture-build"))
        let cache = try XCTUnwrap(engine.hybridPrefixCache)

        _ = await cbv2SchedCollect(try engine.submit(.init(
            id: .init(1), promptTokens: prompt, maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(201))))
        let published = await cbv2SchedWait { cache.stats.entries == 1 }
        XCTAssertTrue(published)

        // Exhaust enough AdmissionV2 headroom that Turn 2 passes canEverFit
        // at submit, hits .skippedCapacity in applyAdoption, and cold-prefills
        // once the temporary blocker releases.
        let blocker = CBv2RequestID(999)
        try engine.admissionForTesting.reserve(
            id: blocker, additionalTokens: prompt.count + 1)
        let stream = try engine.submit(.init(
            id: .init(2), promptTokens: prompt, maxTokens: 1,
            cacheSalt: "tenant", prefixCacheReceiptID: .init(202)))
        // Wait for the engine queue to finish enqueue + applyAdoption before releasing blocker.
        engine.loopForTesting.onEngineQueueSync {}
        engine.admissionForTesting.releaseAll(id: blocker)

        let turn2 = await cbv2SchedCollect(stream)
        XCTAssertEqual(turn2.finishReason, .length)
        XCTAssertEqual(turn2.usage?.prefixCacheOutcome, .skippedCapacity)
        XCTAssertEqual(turn2.usage?.prefixCachePrefillTokensSaved, 0)
        let telemetry = engine.runtimeTelemetrySnapshot()
        XCTAssertEqual(
            telemetry.prefixCacheHits, 0,
            "skippedCapacity cold fallback must not increment prefixCacheHits with saved_tokens=0")
        XCTAssertEqual(telemetry.prefixCacheSavedTokens, 0)
        await engine.shutdown()
    }

    func testShutdownWaitsForCancelledCheckpointRetirement() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let model = RecurrentFixtureModel(checkpoints: true)
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: model, layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 128 << 10, modelID: "fixture",
                promptContractID: "template", buildID: "fixture"))
        let cache = try XCTUnwrap(engine.hybridPrefixCache)
        let spec = try XCTUnwrap(model.recurrentStateSpec)
        func stage(_ id: UInt64) {
            let roots = cache.capture(
                requestID: .init(id), position: chunk, chunkSize: chunk, spec: spec,
                layers: [0: .init(conv: MLXArray.zeros([1, 1, 1]), ssm: MLXArray.zeros([1, 1, 1, 1]))])
            asyncEval(roots)
        }
        stage(900)
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        XCTAssertTrue(cache.dropStaged(requestID: .init(900)) {
            entered.signal()
            _ = release.wait(timeout: .now() + 10)
        })
        let blocked = await cbv2SchedWait { entered.wait(timeout: .now()) == .success }
        XCTAssertTrue(blocked)
        // Retire an actual cancelled request behind the blocked earlier copy.
        // Pre-staging makes the queued ownership deterministic without timing
        // the fixture's tiny GPU prefill.
        stage(901)
        let requestID = CBv2RequestID(901)
        let stream = try engine.submit(.init(
            id: requestID, promptTokens: Array(repeating: 1, count: chunk + 1), maxTokens: 1_000))
        var reason: CBv2FinishReason?
        for await event in stream {
            switch event {
            case .delta(_, let tokens, _) where !tokens.isEmpty: engine.cancel(requestID)
            case .finished(let finish, _): reason = finish
            default: break
            }
        }
        XCTAssertEqual(reason, .cancelled)
        let stopped = DispatchSemaphore(value: 0)
        let shutdown = Task { await engine.shutdown(); stopped.signal() }
        XCTAssertEqual(stopped.wait(timeout: .now() + 0.05), .timedOut)
        XCTAssertGreaterThan(cache.stats.retainedBytes, 0)
        release.signal()
        await shutdown.value
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        XCTAssertEqual(backend.bytesReserved, 0)
    }

    func testCheckpointSnapshotReadsConfirmedGenerationBeforeChainedSuccessor() throws {
        let state = try CBv2RecurrentRequestState(spec: oneLayerSpec)
        try stage(1, on: state).commit()
        let accepted = try stage(2, on: state)
        let successor = try stage(3, on: state)
        try accepted.commit()
        XCTAssertEqual(scalar(state.state(modelLayerIndex: 0)?.conv), 3)
        XCTAssertEqual(scalar(state.confirmedStateSnapshot()?[0]?.conv), 2)
        try successor.rollback()
        try state.release()
        XCTAssertNil(state.confirmedStateSnapshot())
    }

    func testCompactPublicationKeepsSourceChargedUntilShutdownDrainCompletes() async throws {
        let chunk = max(32, CBv2AttentionV1.queryBlockSize)
        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let bankBytes = chunk * 8 + 8 // One KV prefix plus one recurrent checkpoint.
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true), layerKinds: kinds, backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds), sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: chunk,
                prefillChunkSize: chunk, maxWaiting: 2, enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: bankBytes, modelID: "fixture",
                promptContractID: "template", buildID: "fixture"))
        let cache = try XCTUnwrap(engine.hybridPrefixCache)
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        cache.setPublicationHandler { _, positions in
            XCTAssertEqual(positions, [chunk])
            entered.signal()
            _ = release.wait(timeout: .now() + 10)
        }
        var request = CBv2Request(
            id: .init(902), promptTokens: Array(repeating: 1, count: chunk * 2 + 1), maxTokens: 1)
        request.prefixCacheReceiptID = .init(1902)
        let stream = try engine.submit(request)
        let collected = Task { await cbv2SchedCollect(stream) }
        let blocked = await cbv2SchedWait { entered.wait(timeout: .now()) == .success }
        XCTAssertTrue(blocked)
        XCTAssertEqual(cache.stats.kvCompactions, 1)
        XCTAssertEqual(cache.stats.retainedBytes, bankBytes)
        XCTAssertGreaterThan(backend.bytesReserved, bankBytes, "retired full donor still has its original reservation")
        let stopped = DispatchSemaphore(value: 0)
        let shutdown = Task { await engine.shutdown(); stopped.signal() }
        XCTAssertEqual(stopped.wait(timeout: .now() + 0.05), .timedOut)
        // Reclaim the published copy while its donor completion is queued.
        // The destination has no hidden aliases in the callback; the original
        // full donor remains charged independently until that callback returns.
        XCTAssertEqual(cache.resizeReservation(to: 0), 0)
        cache.close()
        XCTAssertEqual(cache.stats.retainedBytes, 0)
        XCTAssertGreaterThan(backend.bytesReserved, bankBytes)
        release.signal()
        await shutdown.value
        let output = await collected.value
        XCTAssertEqual(output.finishReason, .length)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(cache.stats.retainedBytes, 0)
    }

    func testCausalVisionPrefillUsesAndCleansRequestOwnedRecurrentState() async throws {
        let kinds = [
            CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 1 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentMultimodalFixtureModel(),
            layerKinds: kinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 1,
                maxBatchedTokensPerStep: 2,
                prefillChunkSize: 2,
                maxWaiting: 2),
            admissionConfig: .init(watermarkFraction: 0))
        let prompt = [1, 7, 7, 7, 2]
        let positions = CBv2PositionState(
            promptPositionIds: MLXArray(Array(repeating: Int32(0), count: 15))
                .reshaped([3, 1, 5]),
            decodeDeltas: [-1])
        let media = CBv2MultimodalInput(
            spans: [CBv2ImageSpan(tokenOffset: 1, length: 3)],
            attention: .causal,
            positionState: positions
        ) { [MLXArray.ones([1, 3, 1])] }
        let stream = try engine.submit(
            CBv2Request(
                id: CBv2RequestID(199), promptTokens: prompt,
                maxTokens: 1, multimodal: media))
        for await _ in stream {}
        await engine.shutdown()

        XCTAssertTrue(engine.loopForTesting.recurrentStates.isEmpty)
        XCTAssertEqual(backend.bytesReserved, 0)
        XCTAssertEqual(engine.capacity().kvBytesInUse, 0)
    }

    func testCausalVisionWithoutPositionStateFailsAtSubmission() async throws {
        let kinds = [
            CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)
        ]
        let engine = EngineV2(
            model: RecurrentMultimodalFixtureModel(),
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: 1 << 20, kvDType: .float32)),
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            admissionConfig: .init(watermarkFraction: 0))
        let media = CBv2MultimodalInput(
            spans: [.init(tokenOffset: 1, length: 1)], attention: .causal
        ) { [MLXArray.ones([1, 1, 1])] }

        XCTAssertThrowsError(
            try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(200), promptTokens: [1, 7, 2],
                    maxTokens: 1, multimodal: media))
        ) { error in
            guard case CBv2MultimodalError.invalidSpans(let detail) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("position"))
        }
        await engine.shutdown()
    }

    private func deltaSpec() -> CBv2RecurrentStateSpec {
        CBv2RecurrentStateSpec(layers: [
            CBv2RecurrentLayerStateSpec(
                modelLayerIndex: 0,
                convShape: [1, 3, 64], convDType: .bfloat16,
                ssmShape: [1, 4, 16, 32], ssmDType: .float32)
        ])
    }

    private struct DeltaInputs {
        let q: MLXArray
        let k: MLXArray
        let v: MLXArray
        let a: MLXArray
        let b: MLXArray
        let aLog: MLXArray
        let dtBias: MLXArray
    }

    private func makeDeltaInputs(B: Int = 1, T: Int, seed: UInt64) -> DeltaInputs {
        MLXRandom.seed(seed)
        return DeltaInputs(
            q: MLXRandom.normal([B, T, 2, 32]).asType(.bfloat16),
            k: MLXRandom.normal([B, T, 2, 32]).asType(.bfloat16),
            v: MLXRandom.normal([B, T, 4, 16]).asType(.bfloat16),
            a: MLXRandom.normal([B, T, 4]).asType(.bfloat16),
            b: MLXRandom.normal([B, T, 4]).asType(.bfloat16),
            aLog: (MLXArray.ones([4]) * Float(0.1)).asType(.bfloat16),
            dtBias: MLXArray.zeros([4], dtype: .bfloat16))
    }

    private func runDelta(
        inputs: DeltaInputs, chunks: [Int], state: CBv2RecurrentRequestState
    ) throws -> MLXArray {
        var outputs: [MLXArray] = []
        var start = 0
        for count in chunks {
            let evaluation = try state.bind()
            let inputState = evaluation.inputState(modelLayerIndex: 0)
            let (output, newSSM) = gatedDeltaUpdate(
                q: inputs.q[0..., start ..< start + count],
                k: inputs.k[0..., start ..< start + count],
                v: inputs.v[0..., start ..< start + count],
                a: inputs.a[0..., start ..< start + count],
                b: inputs.b[0..., start ..< start + count],
                aLog: inputs.aLog,
                dtBias: inputs.dtBias,
                state: inputState?.ssm)
            // The transaction treats conv and SSM tensors uniformly. The
            // conv sentinel advances independently of the recurrence.
            let conv = (inputState?.conv ?? MLXArray.zeros([1, 3, 64], dtype: .bfloat16))
                + Float(count)
            try evaluation.stage(modelLayerIndex: 0, conv: conv, ssm: newSSM)
            _ = try evaluation.evaluate()
            eval(output)
            try evaluation.commit()
            outputs.append(output)
            start += count
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
    }

    func testGatedDeltaChunkPartitionEquivalenceThroughTransactions() throws {
        let inputs = makeDeltaInputs(T: 16, seed: 90210)
        let wholeState = try CBv2RecurrentRequestState(spec: deltaSpec())
        let chunkedState = try CBv2RecurrentRequestState(spec: deltaSpec())

        let whole = try runDelta(inputs: inputs, chunks: [16], state: wholeState)
        let chunked = try runDelta(inputs: inputs, chunks: [3, 5, 1, 7], state: chunkedState)
        XCTAssertTrue(allClose(whole, chunked, rtol: 1e-4, atol: 1e-4).item(Bool.self))

        let wholeFinal = wholeState.state(modelLayerIndex: 0)!
        let chunkedFinal = chunkedState.state(modelLayerIndex: 0)!
        XCTAssertEqual(wholeFinal.conv!.dtype, .bfloat16)
        XCTAssertEqual(wholeFinal.ssm!.dtype, .float32)
        XCTAssertTrue(
            allClose(wholeFinal.conv!, chunkedFinal.conv!, rtol: 0, atol: 0).item(Bool.self))
        XCTAssertTrue(
            allClose(wholeFinal.ssm!, chunkedFinal.ssm!, rtol: 1e-5, atol: 1e-6)
                .item(Bool.self))
    }

    func testRectangularDeltaDecodeWithUnequalHistoriesMatchesSoloRows() throws {
        let historyA = makeDeltaInputs(T: 4, seed: 100)
        let historyB = makeDeltaInputs(T: 9, seed: 200)
        let decodeA = makeDeltaInputs(T: 1, seed: 300)
        let decodeB = makeDeltaInputs(T: 1, seed: 400)
        let soloA = try CBv2RecurrentRequestState(spec: deltaSpec())
        let soloB = try CBv2RecurrentRequestState(spec: deltaSpec())
        _ = try runDelta(inputs: historyA, chunks: [4], state: soloA)
        _ = try runDelta(inputs: historyB, chunks: [3, 6], state: soloB)
        let expectedA = try runDelta(inputs: decodeA, chunks: [1], state: soloA)
        let expectedB = try runDelta(inputs: decodeB, chunks: [1], state: soloB)

        let batchedA = try CBv2RecurrentRequestState(spec: deltaSpec())
        let batchedB = try CBv2RecurrentRequestState(spec: deltaSpec())
        _ = try runDelta(inputs: historyA, chunks: [2, 2], state: batchedA)
        _ = try runDelta(inputs: historyB, chunks: [9], state: batchedB)
        let evalA = try batchedA.bind()
        let evalB = try batchedB.bind()
        let states = [evalA, evalB].map { $0.inputState(modelLayerIndex: 0)! }
        let batchedInputs = DeltaInputs(
            q: concatenated([decodeA.q, decodeB.q], axis: 0),
            k: concatenated([decodeA.k, decodeB.k], axis: 0),
            v: concatenated([decodeA.v, decodeB.v], axis: 0),
            a: concatenated([decodeA.a, decodeB.a], axis: 0),
            b: concatenated([decodeA.b, decodeB.b], axis: 0),
            aLog: decodeA.aLog,
            dtBias: decodeA.dtBias)
        let (batched, newSSM) = gatedDeltaUpdate(
            q: batchedInputs.q, k: batchedInputs.k, v: batchedInputs.v,
            a: batchedInputs.a, b: batchedInputs.b,
            aLog: batchedInputs.aLog, dtBias: batchedInputs.dtBias,
            state: concatenated(states.map { $0.ssm! }, axis: 0))
        try evalA.stage(modelLayerIndex: 0, conv: states[0].conv!, ssm: newSSM[0 ..< 1])
        try evalB.stage(modelLayerIndex: 0, conv: states[1].conv!, ssm: newSSM[1 ..< 2])
        _ = try evalA.evaluate()
        _ = try evalB.evaluate()
        eval(batched)
        try evalA.commit()
        try evalB.commit()

        XCTAssertTrue(
            allClose(batched[0 ..< 1], expectedA, rtol: 1e-4, atol: 1e-4).item(Bool.self))
        XCTAssertTrue(
            allClose(batched[1 ..< 2], expectedB, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    func testMixedPrefillOffGridRealignsBackOnto256BoundaryAndRecoversHighCheckpoint() throws {
        // Reproduce rel16: long solo 512-token prefill -> mixed cap=16 ending
        // off the 256-token grid (17_152 + 160 = 17_312) -> return to solo 512
        // up to 67_045 tokens.
        let promptLength = 67_045
        let longID = CBv2RequestID(4_001)
        let shortID = CBv2RequestID(4_002)

        // Baseline proof: without a bridge chunk, 512-token chunks starting at
        // 17_312 stay off the 256-token grid all the way to prompt end.
        var unbridged = CBv2RecurrentCheckpointGeometry(position: 17_152, chunkSize: 512)
        var unbridgedPos = 17_152
        for _ in 0 ..< 10 {
            let next = unbridgedPos + 16
            XCTAssertFalse(
                unbridged.record(
                    range: unbridgedPos ..< next, cap: 512, promptLength: promptLength,
                    packed: false))
            unbridgedPos = next
        }
        XCTAssertEqual(unbridgedPos, 17_312)
        var unbridgedCaptures: [Int] = []
        while unbridgedPos < promptLength {
            let next = min(promptLength, unbridgedPos + 512)
            if unbridged.record(
                range: unbridgedPos ..< next, cap: 512, promptLength: promptLength, packed: false)
            {
                unbridgedCaptures.append(next)
            }
            unbridgedPos = next
        }
        XCTAssertTrue(
            unbridgedCaptures.isEmpty,
            "without bridge realignment, zero checkpoints land above 17_152")

        // With fix: SchedulerV2 + geometry (exact rel16 mid-prefill arrival).
        let scheduler = SchedulerV2(
            config: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2_048,
                prefillChunkSize: 512, mixedStepPrefillTokenCap: 16,
                maxWaiting: 8, enablePrefixCache: true))
        try scheduler.enqueue(
            CBv2Request(
                id: longID, promptTokens: Array(repeating: 1, count: promptLength), maxTokens: 1,
                cacheSalt: "rel16"))

        var geometry = CBv2RecurrentCheckpointGeometry()
        var captured: [Int] = []
        func stepAndRecord() -> CBv2StepPlan {
            let start = scheduler.record(for: longID)?.numComputedTokens ?? 0
            let plan = scheduler.plan()
            if let assigned = plan.assignments.first(where: { $0.id == longID }) {
                let end = start + assigned.numTokens
                let cap = scheduler.record(for: longID)?.plannedPrefillChunkSize ?? 0
                if end <= promptLength,
                    geometry.record(
                        range: start ..< end, cap: cap, promptLength: promptLength, packed: false)
                {
                    captured.append(end)
                }
            }
            CBv2SchedSim.confirm(scheduler, plan: plan)
            return plan
        }

        // Phase 1: solo 512-token chunks up to 16_896 (33 * 512).
        for _ in 0 ..< 33 {
            let plan = stepAndRecord()
            XCTAssertEqual(plan.assignments.map(\.numTokens), [512])
        }
        XCTAssertEqual(scheduler.record(for: longID)?.numComputedTokens, 16_896)

        // Phase 2: short request arrives and enters decode; mixed cap=16 holds.
        try scheduler.enqueue(
            CBv2Request(
                id: shortID, promptTokens: [1, 2, 3, 4], maxTokens: 64, cacheSalt: "rel16"))
        let admitShort = stepAndRecord()
        // Mixed cap is not armed yet until short is decode-ready (long=512, short=4? Wait:
        // long is first in running, short admits with 4 -> next step short is decode-ready).
        _ = admitShort
        let beforeMixed = scheduler.record(for: longID)!.numComputedTokens
        XCTAssertEqual(beforeMixed, 16_896 + 512)  // 17_408

        // Run 10 mixed steps (10 * 16 = 160 tokens -> 17_568, off the 256-grid).
        for _ in 0 ..< 10 {
            let plan = stepAndRecord()
            XCTAssertEqual(
                plan.assignments.first(where: { $0.id == shortID })?.numTokens, 1,
                "decoder keeps 1 token")
            XCTAssertEqual(
                plan.assignments.first(where: { $0.id == longID })?.numTokens, 16,
                "mixed prefill never exceeds mixedStepPrefillTokenCap=16")
        }
        let offGridPos = scheduler.record(for: longID)!.numComputedTokens
        XCTAssertEqual(offGridPos, 17_568)
        XCTAssertEqual(offGridPos % 256, 160)

        // Phase 3: short finishes -> long returns to solo 512-token chunks.
        scheduler.finish(id: shortID, reason: .length)

        // First solo step must emit the 96-token bridge chunk to snap to 17_664 (69 * 256).
        let bridgePlan = stepAndRecord()
        XCTAssertEqual(bridgePlan.assignments.map(\.numTokens), [96])
        XCTAssertEqual(scheduler.record(for: longID)?.numComputedTokens, 17_664)
        XCTAssertEqual(captured.last, 17_664, "snapped bridge boundary must capture cleanly")
        XCTAssertTrue(geometry.isArmed)

        // Subsequent solo steps resume full 512-token chunks on the 256-grid up to prompt end.
        while (scheduler.record(for: longID)?.numComputedTokens ?? 0) < promptLength {
            let plan = stepAndRecord()
            let assigned = try XCTUnwrap(plan.assignments.first(where: { $0.id == longID }))
            XCTAssertLessThanOrEqual(assigned.numTokens, 512)
        }
        XCTAssertEqual(captured.last, 66_816)
        XCTAssertTrue(captured.allSatisfy { $0.isMultiple(of: 256) })

        // Deadline projection parity under maxConcurrentPartialPrefills=1:
        // decoder pushes long off-grid (160), finishes, and projection counts
        // the exact 96-token bridge step + solo steps.
        let projScheduler = SchedulerV2(
            config: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2_048,
                prefillChunkSize: 512, maxConcurrentPartialPrefills: 1,
                mixedStepPrefillTokenCap: 16, maxWaiting: 8, enablePrefixCache: true))
        let projDecodeID = CBv2RequestID(4_011)
        let projLongID = CBv2RequestID(4_012)
        try projScheduler.enqueue(
            CBv2Request(id: projDecodeID, promptTokens: [1], maxTokens: 64))
        CBv2SchedSim.confirm(projScheduler, plan: projScheduler.plan())
        try projScheduler.enqueue(
            CBv2Request(
                id: projLongID, promptTokens: Array(repeating: 1, count: 1_200),
                maxTokens: 1, cacheSalt: "proj"))
        for _ in 0 ..< 10 {
            CBv2SchedSim.confirm(projScheduler, plan: projScheduler.plan())
        }
        XCTAssertEqual(projScheduler.record(for: projLongID)?.numComputedTokens, 160)
        projScheduler.finish(id: projDecodeID, reason: .length)
        guard case .bounded(let projected, _) = projScheduler.firstTokenWorkProjection(for: projLongID)
        else {
            return XCTFail("solo recovery projection must be bounded")
        }
        var recoveryChunks: [Int] = []
        while (projScheduler.record(for: projLongID)?.numComputedTokens ?? 0) < 1_200 {
            let plan = projScheduler.plan()
            recoveryChunks.append(
                try XCTUnwrap(plan.assignments.first(where: { $0.id == projLongID })?.numTokens))
            CBv2SchedSim.confirm(projScheduler, plan: plan)
        }
        XCTAssertEqual(recoveryChunks, [96, 512, 432])
        XCTAssertEqual(projected.scheduledSteps, recoveryChunks.count)
    }

    func testNonDivisorMixedPrefillCapSnapsOnto256BoundariesWithoutExceedingCap() throws {
        for mixedCap in [24, 48, 100] {
            let promptLength = 1_100
            let decodeID = CBv2RequestID(4_100 + UInt64(mixedCap))
            let longID = CBv2RequestID(4_200 + UInt64(mixedCap))
            let scheduler = SchedulerV2(
                config: CBv2SchedulerConfig(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2_048,
                    prefillChunkSize: 512, mixedStepPrefillTokenCap: mixedCap,
                    maxWaiting: 8, enablePrefixCache: true))

            try scheduler.enqueue(
                CBv2Request(id: decodeID, promptTokens: [1], maxTokens: 256))
            CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())

            let record = try scheduler.enqueue(
                CBv2Request(
                    id: longID, promptTokens: Array(repeating: 1, count: promptLength),
                    maxTokens: 1, cacheSalt: "non-divisor"))

            var geometry = CBv2RecurrentCheckpointGeometry()
            var captured: [Int] = []
            while record.numComputedTokens < promptLength {
                let start = record.numComputedTokens
                let plan = scheduler.plan()
                XCTAssertEqual(plan.assignments.first(where: { $0.id == decodeID })?.numTokens, 1)
                let count = try XCTUnwrap(
                    plan.assignments.first(where: { $0.id == longID })?.numTokens)
                XCTAssertLessThanOrEqual(
                    count, mixedCap,
                    "cap=\(mixedCap) must never exceed mixedStepPrefillTokenCap")
                let end = start + count
                if geometry.record(
                    range: start ..< end, cap: record.plannedPrefillChunkSize,
                    promptLength: promptLength, packed: false)
                {
                    captured.append(end)
                }
                CBv2SchedSim.confirm(scheduler, plan: plan)
            }
            XCTAssertEqual(
                captured, [256, 512, 768, 1_024],
                "non-divisor mixed cap \(mixedCap) must snap cleanly onto every 256 boundary")
            XCTAssertTrue(geometry.isArmed)
        }
    }

    func testFixedPrefillChunkGridIsUntouchedByOffGridRealignment() throws {
        let scheduler = SchedulerV2(
            config: CBv2SchedulerConfig(
                maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2_048,
                prefillChunkSize: 512, maxConcurrentPartialPrefills: 1,
                mixedStepPrefillTokenCap: 16,
                maxWaiting: 8, enablePrefixCache: true))
        scheduler.fixedPrefillChunkGrid = 512
        let decode = CBv2Request(id: CBv2RequestID(4_301), promptTokens: [1], maxTokens: 64)
        try scheduler.enqueue(decode)
        CBv2SchedSim.confirm(scheduler, plan: scheduler.plan())

        let gridded = CBv2Request(
            id: CBv2RequestID(4_302), promptTokens: Array(repeating: 1, count: 1_100),
            maxTokens: 1, cacheSalt: "grid")
        let rec = try scheduler.enqueue(gridded)
        // Mixed cap=16 leaves < 512 headroom, so fixedPrefillChunkGrid progress
        // guarantee either waits or takes full 512 grid chunk (never 256-realigned).
        let plan = scheduler.plan()
        let assigned = plan.assignments.first(where: { $0.id == gridded.id })?.numTokens
        XCTAssertTrue(assigned == nil || assigned == 512)
        XCTAssertEqual(
            scheduler.config.realignedOffGridPrefillChunk(
                computedTokens: 300, promptTokens: 1_100, proposed: 512,
                fixedPrefillChunkGrid: 512, mixedStepPrefillTokenCap: 16,
                allowsCheckpointGridRealign: rec.allowsCheckpointGridRealign),
            512)
    }

    func testEngineHybridCacheRecoversHighCheckpointAfterMixedPrefillOffGrid() async throws {
        final class Flag: @unchecked Sendable {
            private let lock = NSLock()
            private var value = false
            var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
            func setIfUnset() -> Bool {
                lock.lock()
                defer { lock.unlock() }
                if value { return false }
                value = true
                return true
            }
        }
        final class Publications: @unchecked Sendable {
            private let lock = NSLock()
            private var values: [(CBv2RequestID, [Int])] = []
            func append(_ id: CBv2RequestID, _ positions: [Int]) {
                lock.lock(); values.append((id, positions)); lock.unlock()
            }
            var snapshot: [(CBv2RequestID, [Int])] {
                lock.lock(); defer { lock.unlock() }; return values
            }
        }

        let kinds = [CBv2LayerKind(attention: .full, headDim: 1, kvHeads: 1, queryHeads: 1)]
        let backend = CBv2ContiguousKVBackend(
            config: .init(bytesCapacity: 8 << 20, kvDType: .float32))
        let engine = EngineV2(
            model: RecurrentFixtureModel(checkpoints: true),
            layerKinds: kinds,
            backend: backend,
            cacheProvider: CBv2LayerCacheBank(layerKinds: kinds),
            sampler: CBv2GreedySampler(),
            schedulerConfig: .init(
                maxConcurrentRequests: 4,
                maxBatchedTokensPerStep: 2_048,
                prefillChunkSize: 512,
                mixedStepPrefillTokenCap: 16,
                maxWaiting: 8,
                enablePrefixCache: true),
            admissionConfig: .init(watermarkFraction: 0),
            hybridPrefixCache: .init(
                maximumBytes: 2 << 20,
                modelID: "fixture",
                promptContractID: "fixture-template",
                buildID: "fixture-build"))
        let publications = Publications()
        engine.setResidentPrefixPublicationHandler { publications.append($0, $1) }

        let shortID = CBv2RequestID(4_401)
        let longID = CBv2RequestID(4_402)
        let repeatID = CBv2RequestID(4_403)

        let shortDecoding = Flag()
        let cancelledShort = Flag()
        let sawOffGridMixed = Flag()
        let sawBridgeBack = Flag()

        engine.loopForTesting.onEngineQueueSync {
            engine.loopForTesting.recurrentGeometryObserverForTesting = {
                id, range, _, _, phase, outcome in
                guard id == longID else { return }
                if phase == "range", range.upperBound >= 304, range.upperBound % 256 != 0 {
                    _ = sawOffGridMixed.setIfUnset()
                    if cancelledShort.setIfUnset() {
                        engine.cancel(shortID)
                    }
                }
                if phase == "record", range.lowerBound % 256 != 0,
                    range.upperBound % 256 == 0, outcome == "capture"
                {
                    _ = sawBridgeBack.setIfUnset()
                }
            }
        }

        let shortStream = try engine.submit(
            CBv2Request(
                id: shortID, promptTokens: [1, 2, 3, 4], maxTokens: 500, cacheSalt: "short"))
        let shortTask = Task {
            for await event in shortStream {
                if case .delta(_, let tokens, _) = event, !tokens.isEmpty {
                    _ = shortDecoding.setIfUnset()
                }
            }
        }
        let shortReady = await cbv2SchedWait { shortDecoding.isSet }
        XCTAssertTrue(shortReady)

        let longPrompt = Array(repeating: 1, count: 4_096 + 123)
        let longResult = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: longID, promptTokens: longPrompt, maxTokens: 1,
                    cacheSalt: "long", prefixCacheReceiptID: .init(4_412))))
        _ = await shortTask.value
        XCTAssertEqual(longResult.finishReason, .length)
        XCTAssertTrue(sawOffGridMixed.isSet)
        XCTAssertTrue(sawBridgeBack.isSet)
        let published = await cbv2SchedWait {
            publications.snapshot.contains { $0.0 == .init(4_412) }
        }
        XCTAssertTrue(published)
        let longPositions = publications.snapshot.first { $0.0 == .init(4_412) }?.1 ?? []
        XCTAssertEqual(longPositions, [256, 4_096])

        let repeatResult = await cbv2SchedCollect(
            try engine.submit(
                CBv2Request(
                    id: repeatID, promptTokens: longPrompt, maxTokens: 1,
                    cacheSalt: "long", prefixCacheReceiptID: .init(4_413))))
        XCTAssertEqual(repeatResult.finishReason, .length)
        XCTAssertEqual(repeatResult.usage?.prefixCacheTier, .resident)
        XCTAssertEqual(repeatResult.usage?.prefixCachePrefillTokensSaved, 4_096)

        await engine.shutdown()
    }
}
