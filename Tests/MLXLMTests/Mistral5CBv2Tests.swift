// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

// MARK: - Fixtures

private func tinyCBv2ConfigJSON(
    topk: Int = 8,
    dim: Int = 128,
    hiddenDim: Int = 256,
    vocabSize: Int = 128,
    pattern: String = "M*EM*E"
) -> Data {
    let json = """
        {
          "dim": \(dim),
          "hidden_dim": \(hiddenDim),
          "vocab_size": \(vocabSize),
          "n_heads": 2,
          "n_kv_heads": 1,
          "head_dim": 32,
          "n_layers": \(pattern.count),
          "hybrid_layer_pattern": "\(pattern)",
          "norm_eps": 1e-5,
          "squared_relu_tanh_clamp_scale": 16.0,
          "max_position_embeddings": 4096,
          "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"lower_bound": -20.0}
          },
          "dsa": {
            "topk": \(topk),
            "n_heads": 2,
            "head_dim": 32,
            "norm_eps": 1e-6
          },
          "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_latent_dim": 64,
            "expert_hidden_dim": 128,
            "routed_scale": 3.16,
            "router_bias_space": "score"
          },
          "residual": {
            "wide_residual": {
              "num_residuals": 3,
              "retention": {"max_forget": 0.1}
            }
          }
        }
        """
    return Data(json.utf8)
}

private func makeTinyCBv2Model(topk: Int = 8, seed: UInt64 = 2026) throws -> Mistral5TextModel {
    let config = try Mistral5TextConfiguration.fromConsolidated(
        paramsData: tinyCBv2ConfigJSON(topk: topk))
    MLXRandom.seed(seed)
    let model = Mistral5TextModel(config)
    eval(model.parameters())
    return model
}

private func makeMistral5Engine(
    model: Mistral5TextModel,
    maxConcurrentRequests: Int = 8,
    prefillChunkSize: Int = 64,
    maxBatchedTokensPerStep: Int = 256
) -> (EngineV2, CBv2ContiguousKVBackend) {
    let adapter = CBv2SteppableLanguageModelAdapter(model)
    let kinds = model.cbv2LayerKinds
    let backend = CBv2ContiguousKVBackend(
        config: .init(bytesCapacity: 32 << 20, kvDType: .float32))
    let caches = model.newCacheV2 { layerIndex, kind in
        CBv2LayerCache(layerIndex: layerIndex, kind: kind)
    }
    let engine = EngineV2(
        model: adapter,
        layerKinds: kinds,
        backend: backend,
        cacheProvider: CBv2LayerCacheBank(caches: caches),
        sampler: CBv2GreedySampler(),
        schedulerConfig: .init(
            maxConcurrentRequests: maxConcurrentRequests,
            maxBatchedTokensPerStep: maxBatchedTokensPerStep,
            prefillChunkSize: prefillChunkSize,
            maxWaiting: 16))
    return (engine, backend)
}

private func runSoloGreedy(
    model: Mistral5TextModel,
    prompt: [Int],
    maxTokens: Int,
    prefillChunkSize: Int = 128
) async throws -> [Int] {
    let (engine, _) = makeMistral5Engine(
        model: model,
        maxConcurrentRequests: 1,
        prefillChunkSize: prefillChunkSize,
        maxBatchedTokensPerStep: max(prefillChunkSize, 64))
    let stream = try engine.submit(
        CBv2Request(
            id: CBv2RequestID(1),
            promptTokens: prompt,
            sampling: CBv2SamplingParams(temperature: 0),
            maxTokens: maxTokens))
    let result = try await cbv2CollectFinished(
        stream, label: "solo(len=\(prompt.count))", expectedTokens: maxTokens)
    await engine.shutdown()
    return result.tokens
}

private func makePrompt(length: Int, seed: Int, vocabSize: Int = 128) -> [Int] {
    (0 ..< length).map { i in ((seed * 31) + (i * 17) + 3) % vocabSize }
}

private func assertClose(
    _ a: MLXArray, _ b: MLXArray, rtol: Float, atol: Float,
    sourceLocation: SourceLocation = #_sourceLocation
) {
    let diff = max(abs(a.asType(.float32) - b.asType(.float32))).item(Float.self)
    let ok = MLX.allClose(
        a.asType(.float32), b.asType(.float32), rtol: Double(rtol), atol: Double(atol)
    )
    .item(Bool.self)
    #expect(
        ok,
        "Arrays not close (maxAbsDiff=\(diff), rtol=\(rtol), atol=\(atol))",
        sourceLocation: sourceLocation)
}

// MARK: - §1.1 Fused mistral5_gdp_step Kernel Parity

@Suite("Mistral 5 CBv2 & Fused Kernel Parity")
struct Mistral5CBv2Tests {

    @Test(
        "§1.1 mistral5_gdp_step matches mistral5GatedDeltaOps across B, geometry, and dtype",
        arguments: [1, 2, 5, 8]
    )
    func gdpStepKernelParity(batch: Int) throws {
        try #require(Device.defaultDevice() == .gpu)
        #expect(isMistral5GDPStepKernelAvailable)

        let geometries: [(h: Int, dk: Int, dv: Int, r: Int)] = [
            (4, 32, 8, 3),
            (24, 128, 64, 3),
            (32, 128, 128, 3),
        ]
        for (h, dk, dv, r) in geometries {
            for dtype in [DType.float32, DType.bfloat16] {
                MLXRandom.seed(UInt64(batch * 10_000 + h * 100 + dv + (dtype == .bfloat16 ? 1 : 0)))
                let invSqrtDk = pow(Float(dk), -0.5)

                let q = (unitNorm(MLXRandom.normal([batch, h, dk])) * invSqrtDk).asType(dtype)
                let k = unitNorm(MLXRandom.normal([batch, r, h, dk])).asType(dtype)
                let v = MLXRandom.normal([batch, r, h, dv]).asType(dtype)
                let g = exp(-MLXRandom.uniform(low: 0, high: 1, [batch, h])).asType(.float32)
                let beta = MLXRandom.uniform(low: 0, high: 1, [batch, r, h]).asType(.float32)
                let state = (MLXRandom.normal([batch, h, dv, dk]) * 0.25).asType(.float32)

                let fused = try #require(
                    mistral5GDPStep(q: q, k: k, v: v, g: g, beta: beta, state: state))
                let (actualY, actualState) = fused

                let qRef = repeated(q[0..., .newAxis, 0..., 0...], count: r, axis: 1)
                let gRef = padded(
                    g[0..., .newAxis, 0...],
                    widths: [0, [0, r - 1], 0],
                    value: MLXArray(Float(1)))
                let (refYAll, refState) = mistral5GatedDeltaOps(
                    q: qRef, k: k, v: v, g: gRef, beta: beta, state: state, mask: nil)
                let refY = refYAll[0..., (r - 1) ..< r, 0..., 0...]

                #expect(actualY.shape == [batch, 1, h, dv])
                #expect(actualY.dtype == dtype)
                #expect(actualState.shape == [batch, h, dv, dk])
                #expect(actualState.dtype == .float32)

                if dtype == .float32 {
                    assertClose(actualY, refY, rtol: 1e-4, atol: 1e-4)
                    assertClose(actualState, refState, rtol: 1e-4, atol: 1e-4)
                } else {
                    assertClose(actualY, refY, rtol: 2e-2, atol: 2e-2)
                    assertClose(actualState, refState, rtol: 2e-2, atol: 2e-2)
                }
            }
        }
    }

    @Test("§1.1 mistral5_gdp_step handles non-contiguous transposed and sliced k/v inputs")
    func gdpStepNonContiguousKV() throws {
        try #require(Device.defaultDevice() == .gpu)
        #expect(isMistral5GDPStepKernelAvailable)

        let b = 5
        let h = 4
        let dk = 32
        let dv = 8
        let r = 3
        MLXRandom.seed(909)
        let invSqrtDk = pow(Float(dk), -0.5)

        let q = (unitNorm(MLXRandom.normal([b, h, dk])) * invSqrtDk).asType(.float32)
        let kTransposed = unitNorm(MLXRandom.normal([b, h, r, dk])).swappedAxes(1, 2)
        let vTransposed = MLXRandom.normal([b, h, r, dv]).swappedAxes(1, 2)
        let kSliced = MLXRandom.normal([b, r, h, dk + 5])[0..., 0..., 0..., 0 ..< dk]
        let vSliced = MLXRandom.normal([b, r, h, dv + 3])[0..., 0..., 0..., 0 ..< dv]
        let g = exp(-MLXRandom.uniform(low: 0, high: 1, [b, h])).asType(.float32)
        let beta = MLXRandom.uniform(low: 0, high: 1, [b, r, h]).asType(.float32)
        let state = (MLXRandom.normal([b, h, dv, dk]) * 0.25).asType(.float32)

        for (k, v) in [(kTransposed, vTransposed), (kSliced, vSliced)] {
            let fused = try #require(
                mistral5GDPStep(q: q, k: k, v: v, g: g, beta: beta, state: state))
            let qRef = repeated(q[0..., .newAxis, 0..., 0...], count: r, axis: 1)
            let gRef = padded(
                g[0..., .newAxis, 0...],
                widths: [0, [0, r - 1], 0],
                value: MLXArray(Float(1)))
            let (refYAll, refState) = mistral5GatedDeltaOps(
                q: qRef, k: contiguous(k), v: contiguous(v),
                g: gRef, beta: beta, state: state, mask: nil)
            assertClose(fused.0, refYAll[0..., (r - 1) ..< r, 0..., 0...], rtol: 1e-4, atol: 1e-4)
            assertClose(fused.1, refState, rtol: 1e-4, atol: 1e-4)
        }
    }

    // MARK: - §1.2 Batched Single-Read Mistral5OutputProjection

    @Test(
        "§1.2 Mistral5OutputProjection matches FP32 matmul for [B,1,D], [B,D], and strided slices")
    func outputProjectionBatchedParity() throws {
        let d = 128
        let v = 128
        MLXRandom.seed(1202)
        let weight = MLXRandom.normal([v, d]).asType(.bfloat16)
        let proj = Mistral5OutputProjection(d, v, bias: false)
        try proj.update(parameters: ModuleParameters.unflattened(["weight": weight]), verify: .all)

        for b in [1, 2, 5, 8, 9] {
            let x3d = MLXRandom.normal([b, 1, d]).asType(.bfloat16)
            let actual3d = proj(x3d)
            let expected3d = matmul(x3d.asType(.float32), weight.transposed())
            #expect(actual3d.shape == [b, 1, v])
            #expect(actual3d.dtype == .float32)
            assertClose(actual3d, expected3d, rtol: 1e-3, atol: 5e-3)
        }

        for b in [1, 5, 9] {
            let x2d = MLXRandom.normal([b, d]).asType(.bfloat16)
            let actual2d = proj(x2d)
            let expected2d = matmul(x2d.asType(.float32), weight.transposed())
            #expect(actual2d.shape == [b, v])
            #expect(actual2d.dtype == .float32)
            assertClose(actual2d, expected2d, rtol: 1e-3, atol: 5e-3)
        }

        let hidden = MLXRandom.normal([5, 4, d]).asType(.bfloat16)
        let sliced = hidden[0..., (-1)..., 0...]
        let actualSlice = proj(sliced)
        let expectedSlice = matmul(sliced.asType(.float32), weight.transposed())
        #expect(actualSlice.shape == [5, 1, v])
        #expect(actualSlice.dtype == .float32)
        assertClose(actualSlice, expectedSlice, rtol: 1e-3, atol: 5e-3)
    }

    // MARK: - §1.3 Mistral5Linear Single-Token Batch Fast-Path

    @Test("§1.3 Mistral5Linear batched [5,1,D] and short-block [1,7,D] match solo [1,1,D]")
    func linearSingleTokenBatchAndShortBlockParity() throws {
        let dIn = 128
        let dOut = 64
        MLXRandom.seed(1303)
        let weight = MLXRandom.normal([dOut, dIn]).asType(.bfloat16)
        let linear = Mistral5Linear(dIn, dOut, bias: false)
        try linear.update(
            parameters: ModuleParameters.unflattened(["weight": weight]), verify: .all)

        let batched = MLXRandom.normal([5, 1, dIn]).asType(.bfloat16)
        let actualBatched = linear(batched)
        let soloBatched = concatenated(
            (0 ..< 5).map { i in linear(batched[i ..< (i + 1)]) }, axis: 0)
        #expect(actualBatched.shape == [5, 1, dOut])
        #expect(actualBatched.dtype == .bfloat16)
        assertClose(actualBatched, soloBatched, rtol: 2e-2, atol: 2e-2)

        let shortBlock = MLXRandom.normal([1, 7, dIn]).asType(.bfloat16)
        let actualShort = linear(shortBlock)
        let soloShort = concatenated(
            (0 ..< 7).map { t in linear(shortBlock[0..., t ..< (t + 1)]) }, axis: 1)
        #expect(actualShort.shape == [1, 7, dOut])
        #expect(actualShort.dtype == .bfloat16)
        let shortDiff = max(abs(actualShort.asType(.float32) - soloShort.asType(.float32)))
            .item(Float.self)
        #expect(shortDiff == 0.0, "Expected 0.0 diff on bf16_dense short block, got \(shortDiff)")
    }

    // MARK: - §1.4 ContinuousBatchingV2 Engine Equivalence

    @Test("§1.4.1 Five heterogeneous prompts crossing topk=8 mid-decode match solo greedy")
    func heterogeneousPromptsCrossingTopKMatchSolo() async throws {
        let model = try makeTinyCBv2Model(topk: 8, seed: 4101)
        let lengths = [3, 6, 10, 14, 18]
        let maxTokens = 16
        let prompts = lengths.enumerated().map { idx, len in
            makePrompt(length: len, seed: idx + 1)
        }

        var expected: [[Int]] = []
        for prompt in prompts {
            expected.append(
                try await runSoloGreedy(model: model, prompt: prompt, maxTokens: maxTokens))
        }

        let (engine, backend) = makeMistral5Engine(model: model, maxConcurrentRequests: 5)
        var streams: [AsyncStream<CBv2Event>] = []
        for (idx, prompt) in prompts.enumerated() {
            streams.append(
                try engine.submit(
                    CBv2Request(
                        id: CBv2RequestID(UInt64(idx + 1)),
                        promptTokens: prompt,
                        sampling: CBv2SamplingParams(temperature: 0),
                        maxTokens: maxTokens)))
        }

        var results: [CBv2SchedCollected] = []
        for (idx, stream) in streams.enumerated() {
            results.append(
                try await cbv2CollectFinished(
                    stream, label: "§1.4.1[\(idx)]", expectedTokens: maxTokens))
        }
        await engine.shutdown()

        for (idx, result) in results.enumerated() {
            #expect(result.finishReason == .length)
            #expect(
                result.tokens == expected[idx],
                "Stream \(idx) (len=\(lengths[idx])) diverged from solo greedy")
        }
        #expect(backend.bytesInUse == 0)
        #expect(backend.bytesReserved == 0)
    }

    @Test("§1.4.2 Dynamic mid-flight join and finish match solo greedy")
    func dynamicMidFlightJoinAndFinishMatchSolo() async throws {
        let model = try makeTinyCBv2Model(topk: 8, seed: 4102)
        let promptA = makePrompt(length: 10, seed: 10)
        let promptB = makePrompt(length: 5, seed: 20)
        let promptC = makePrompt(length: 14, seed: 30)
        let promptD = makePrompt(length: 9, seed: 40)

        let expectedA = try await runSoloGreedy(model: model, prompt: promptA, maxTokens: 20)
        let expectedB = try await runSoloGreedy(model: model, prompt: promptB, maxTokens: 6)
        let expectedC = try await runSoloGreedy(model: model, prompt: promptC, maxTokens: 18)
        let expectedD = try await runSoloGreedy(model: model, prompt: promptD, maxTokens: 12)

        let (engine, backend) = makeMistral5Engine(model: model, maxConcurrentRequests: 4)
        let streamA = try engine.submit(
            CBv2Request(
                id: CBv2RequestID(1), promptTokens: promptA,
                sampling: CBv2SamplingParams(temperature: 0), maxTokens: 20))

        // Start B and C after A emits 4 tokens; start D after B finishes.
        var tokensA: [Int] = []
        var reasonA: CBv2FinishReason?
        var taskB: Task<CBv2SchedCollected, Error>?
        var taskC: Task<CBv2SchedCollected, Error>?
        var taskD: Task<CBv2SchedCollected, Error>?

        for await event in streamA {
            switch event {
            case .delta(_, let tokens, _):
                tokensA.append(contentsOf: tokens)
                if tokensA.count >= 4, taskB == nil {
                    let streamB = try engine.submit(
                        CBv2Request(
                            id: CBv2RequestID(2), promptTokens: promptB,
                            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 6))
                    let streamC = try engine.submit(
                        CBv2Request(
                            id: CBv2RequestID(3), promptTokens: promptC,
                            sampling: CBv2SamplingParams(temperature: 0), maxTokens: 18))
                    let collectorB = Task<CBv2SchedCollected, Error> {
                        try await cbv2CollectFinished(
                            streamB, label: "§1.4.2[B]", expectedTokens: 6)
                    }
                    taskB = collectorB
                    taskC = Task<CBv2SchedCollected, Error> {
                        try await cbv2CollectFinished(
                            streamC, label: "§1.4.2[C]", expectedTokens: 18)
                    }
                    taskD = Task<CBv2SchedCollected, Error> {
                        _ = try await collectorB.value
                        let streamD = try engine.submit(
                            CBv2Request(
                                id: CBv2RequestID(4), promptTokens: promptD,
                                sampling: CBv2SamplingParams(temperature: 0), maxTokens: 12))
                        return try await cbv2CollectFinished(
                            streamD, label: "§1.4.2[D]", expectedTokens: 12)
                    }
                }
            case .finished(let reason, _):
                reasonA = reason
            }
        }

        let resB = try await #require(taskB).value
        let resC = try await #require(taskC).value
        let resD = try await #require(taskD).value
        await engine.shutdown()

        #expect(reasonA == .length)
        #expect(tokensA == expectedA)
        #expect(resB.tokens == expectedB)
        #expect(resC.tokens == expectedC)
        #expect(resD.tokens == expectedD)
        #expect(backend.bytesInUse == 0)
        #expect(backend.bytesReserved == 0)
    }

    @Test("§1.4.3 Mid-flight cancellation preserves survivors and releases cancelled rows")
    func midFlightCancellationPreservesSurvivors() async throws {
        let model = try makeTinyCBv2Model(topk: 8, seed: 4103)
        let prompts = (0 ..< 5).map { idx in makePrompt(length: 6 + idx * 3, seed: 50 + idx) }
        let maxTokens = 20

        let expected1 = try await runSoloGreedy(
            model: model, prompt: prompts[0], maxTokens: maxTokens)
        let expected3 = try await runSoloGreedy(
            model: model, prompt: prompts[2], maxTokens: maxTokens)
        let expected5 = try await runSoloGreedy(
            model: model, prompt: prompts[4], maxTokens: maxTokens)

        let (engine, backend) = makeMistral5Engine(model: model, maxConcurrentRequests: 5)
        var submissions: [(events: AsyncStream<CBv2Event>, retirement: CBv2RequestRetirement)] = []
        for (idx, prompt) in prompts.enumerated() {
            submissions.append(
                try engine.submitWithRetirement(
                    CBv2Request(
                        id: CBv2RequestID(UInt64(idx + 1)),
                        promptTokens: prompt,
                        sampling: CBv2SamplingParams(temperature: 0),
                        maxTokens: maxTokens)))
        }

        let stream2 = submissions[1].events
        let stream4 = submissions[3].events
        let watchTask = Task {
            var seen2 = 0
            var cancelled2 = false
            for await event in stream2 {
                if case .delta(_, let tokens, _) = event {
                    seen2 += tokens.count
                    if seen2 >= 3, !cancelled2 {
                        engine.cancel(CBv2RequestID(2))
                        cancelled2 = true
                    }
                }
            }
        }
        let watchTask4 = Task {
            var seen4 = 0
            var cancelled4 = false
            for await event in stream4 {
                if case .delta(_, let tokens, _) = event {
                    seen4 += tokens.count
                    if seen4 >= 3, !cancelled4 {
                        engine.cancel(CBv2RequestID(4))
                        cancelled4 = true
                    }
                }
            }
        }

        let res1 = try await cbv2CollectFinished(
            submissions[0].events, label: "§1.4.3[1]", expectedTokens: maxTokens)
        let res3 = try await cbv2CollectFinished(
            submissions[2].events, label: "§1.4.3[3]", expectedTokens: maxTokens)
        let res5 = try await cbv2CollectFinished(
            submissions[4].events, label: "§1.4.3[5]", expectedTokens: maxTokens)
        await watchTask.value
        await watchTask4.value
        for sub in submissions {
            await sub.retirement.wait()
        }
        await engine.shutdown()

        #expect(res1.finishReason == .length)
        #expect(res3.finishReason == .length)
        #expect(res5.finishReason == .length)
        #expect(res1.tokens == expected1)
        #expect(res3.tokens == expected3)
        #expect(res5.tokens == expected5)
        #expect(engine.loopForTesting.recurrentStates.isEmpty)
        #expect(backend.bytesInUse == 0)
        #expect(backend.bytesReserved == 0)
    }

    @Test("§1.4.4 Prompt tail chunk boundaries match unchunked solo execution")
    func promptTailChunkBoundariesMatchSolo() async throws {
        let model = try makeTinyCBv2Model(topk: 8, seed: 4104)
        let lengths = [1, 2, 8, 9, 17, 18, 24, 25]
        let maxTokens = 9  // First sampled token + 8 decode tokens

        for (idx, len) in lengths.enumerated() {
            let prompt = makePrompt(length: len, seed: 100 + idx)
            let expected = try await runSoloGreedy(
                model: model, prompt: prompt, maxTokens: maxTokens, prefillChunkSize: 128)

            let (engine, backend) = makeMistral5Engine(
                model: model,
                maxConcurrentRequests: 1,
                prefillChunkSize: 16,
                maxBatchedTokensPerStep: 16)
            let stream = try engine.submit(
                CBv2Request(
                    id: CBv2RequestID(UInt64(idx + 1)),
                    promptTokens: prompt,
                    sampling: CBv2SamplingParams(temperature: 0),
                    maxTokens: maxTokens))
            let actual = try await cbv2CollectFinished(
                stream, label: "§1.4.4(len=\(len))", expectedTokens: maxTokens)
            await engine.shutdown()

            #expect(actual.finishReason == .length)
            #expect(
                actual.tokens == expected,
                "Chunked prompt len=\(len) diverged from unchunked solo")
            #expect(backend.bytesInUse == 0)
            #expect(backend.bytesReserved == 0)
        }
    }

    @Test("§1.4.5 Packed prefill for four equal-length prompts matches solo execution")
    func packedPrefillMatchesSolo() async throws {
        let model = try makeTinyCBv2Model(topk: 8, seed: 4105)
        #expect(model.cbv2SupportsPackedPrefill == true)
        #expect(model.cbv2Capabilities.supportsPackedPrefill == true)

        let prompts = (0 ..< 4).map { idx in makePrompt(length: 12, seed: 200 + idx) }
        let maxTokens = 12
        var expected: [[Int]] = []
        for prompt in prompts {
            expected.append(
                try await runSoloGreedy(model: model, prompt: prompt, maxTokens: maxTokens))
        }

        let (engine, backend) = makeMistral5Engine(
            model: model, maxConcurrentRequests: 4, prefillChunkSize: 32)
        var streams: [AsyncStream<CBv2Event>] = []
        for (idx, prompt) in prompts.enumerated() {
            streams.append(
                try engine.submit(
                    CBv2Request(
                        id: CBv2RequestID(UInt64(idx + 1)),
                        promptTokens: prompt,
                        sampling: CBv2SamplingParams(temperature: 0),
                        maxTokens: maxTokens)))
        }
        var results: [CBv2SchedCollected] = []
        for (idx, stream) in streams.enumerated() {
            results.append(
                try await cbv2CollectFinished(
                    stream, label: "§1.4.5[\(idx)]", expectedTokens: maxTokens))
        }
        await engine.shutdown()

        for (idx, result) in results.enumerated() {
            #expect(result.finishReason == .length)
            #expect(result.tokens == expected[idx], "Packed stream \(idx) diverged from solo")
        }
        #expect(backend.bytesInUse == 0)
        #expect(backend.bytesReserved == 0)
    }
}
