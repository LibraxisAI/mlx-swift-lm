import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

private func tinyConsolidatedParamsJSON(topk: Int = 3, routerBiasSpace: String = "score") -> Data {
    let json = """
        {
          "dim": 64,
          "hidden_dim": 128,
          "vocab_size": 96,
          "n_heads": 2,
          "n_kv_heads": 1,
          "head_dim": 32,
          "n_layers": 7,
          "hybrid_layer_pattern": "M-M*EME",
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
            "router_bias_space": "\(routerBiasSpace)"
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

private func makeTinyConfig(topk: Int = 3, routerBiasSpace: String = "score") throws
    -> Mistral5TextConfiguration
{
    try Mistral5TextConfiguration.fromConsolidated(
        paramsData: tinyConsolidatedParamsJSON(topk: topk, routerBiasSpace: routerBiasSpace))
}

private func allClose(_ a: MLXArray, _ b: MLXArray, rtol: Float = 1e-5, atol: Float = 1e-5) -> Bool
{
    MLX.allClose(a, b, rtol: Double(rtol), atol: Double(atol)).item(Bool.self)
}

private func assertClose(
    _ a: MLXArray, _ b: MLXArray, rtol: Float = 1e-5, atol: Float = 1e-5,
    sourceLocation: SourceLocation = #_sourceLocation
) {
    let diff = max(abs(a.asType(.float32) - b.asType(.float32))).item(Float.self)
    #expect(
        allClose(a, b, rtol: rtol, atol: atol),
        "Arrays not close (maxAbsDiff=\(diff), rtol=\(rtol), atol=\(atol))",
        sourceLocation: sourceLocation)
}

@Suite("Mistral 5 Nano Core Architecture")
struct Mistral5Tests {

    @Test("fromConsolidated parses tiny config and full 40-block / 72-slot Nano pattern")
    func configurationParsing() throws {
        let tiny = try makeTinyConfig()
        #expect(tiny.hiddenSize == 64)
        #expect(tiny.intermediateSize == 128)
        #expect(tiny.vocabSize == 96)
        #expect(tiny.numAttentionHeads == 2)
        #expect(tiny.numKeyValueHeads == 1)
        #expect(tiny.headDim == 32)
        #expect(tiny.numResiduals == 3)
        #expect(abs(tiny.maxForget - 0.1) < 1e-6)
        #expect(tiny.moe.expertPartitions == 1)
        #expect(tiny.blocks.count == 4)
        #expect(tiny.blocks.map(\.slotIndex) == [0, 2, 3, 5])
        #expect(tiny.blocks.map(\.mixer) == ["M", "M", "*", "M"])
        #expect(tiny.blocks.map(\.ffn) == ["-", nil, "E", "E"])

        // Verify Nano-shaped 40-block / 72-slot pattern (40 mixers + 32 FFNs).
        let nanoPattern = String(repeating: "M", count: 8) + String(repeating: "ME*E", count: 16)
        #expect(nanoPattern.count == 72)
        let nanoBlocks = try Mistral5TextConfiguration.parseBlocks(pattern: nanoPattern)
        #expect(nanoBlocks.count == 40)
        #expect(nanoBlocks.filter(\.isLinear).count == 24)
        #expect(nanoBlocks.filter { !$0.isLinear }.count == 16)
        #expect(nanoBlocks.filter { $0.ffn != nil }.count == 32)

        // Verify Flash expert_partitions rule (7168 -> 4, else 1).
        var flashMoe = tiny.moe
        flashMoe.expertHiddenDim = 7168
        #expect(flashMoe.expertPartitions == 4)

        // Verify Codable round-trip matches HuggingFace/MLX TextConfig JSON format.
        let encoded = try JSONEncoder().encode(tiny)
        let decoded = try JSONDecoder().decode(Mistral5TextConfiguration.self, from: encoded)
        #expect(decoded == tiny)
    }

    @Test("fromConsolidated rejects invalid head counts, router bias space, and pattern")
    func configurationValidation() {
        let badPattern = String(data: tinyConsolidatedParamsJSON(), encoding: .utf8)!
            .replacingOccurrences(of: "\"n_layers\": 7", with: "\"n_layers\": 6")
        #expect(throws: Mistral5ConfigurationError.self) {
            _ = try Mistral5TextConfiguration.fromConsolidated(paramsData: Data(badPattern.utf8))
        }

        let badKV = String(data: tinyConsolidatedParamsJSON(), encoding: .utf8)!
            .replacingOccurrences(of: "\"n_kv_heads\": 1", with: "\"n_kv_heads\": 2")
        #expect(throws: Mistral5ConfigurationError.invalidKeyValueHeadCount(2)) {
            _ = try Mistral5TextConfiguration.fromConsolidated(paramsData: Data(badKV.utf8))
        }

        #expect(throws: Mistral5ConfigurationError.unsupportedRouterBiasSpace("invalid")) {
            _ = try makeTinyConfig(routerBiasSpace: "invalid")
        }

        #expect(throws: Mistral5ConfigurationError.self) {
            _ = try Mistral5TextConfiguration.parseBlocks(pattern: "-M")
        }
    }

    @Test("causalSiLU and Mistral5RMSNorm match exact FP32->BF16 rounding")
    func causalSiLUAndRMSNorm() {
        MLXRandom.seed(310)
        let x = MLXRandom.normal([2, 11, 64]).asType(.bfloat16)
        let w = MLXRandom.normal([64, 4, 1]).asType(.bfloat16)

        var raw = MLXArray.zeros([2, 8, 64], dtype: .float32)
        for i in 0 ..< 4 {
            raw = raw + x[0..., i ..< (i + 8), 0...].asType(.float32) * w[0..., i, 0]
        }
        let expectedConv = (raw / (1 + exp(-raw))).asType(.bfloat16)
        let actualConv = causalSiLU(x, weight: w)
        #expect(actualConv.dtype == .bfloat16)
        #expect(arrayEqual(actualConv, expectedConv).item(Bool.self))

        let norm = Mistral5RMSNorm(dimensions: 64, eps: 1e-5)
        try? norm.update(
            parameters: ModuleParameters.unflattened(["weight": w[0..., 0, 0]]), verify: .all)
        let v = x.asType(.float32)
        let scaled = v * rsqrt((v * v).mean(axis: -1, keepDims: true) + norm.eps)
        let expectedNorm = (scaled * norm.weight.asType(.float32)).asType(.bfloat16)
        let actualNorm = norm(x)
        #expect(actualNorm.dtype == .bfloat16)
        #expect(arrayEqual(actualNorm, expectedNorm).item(Bool.self))
    }

    @Test("WideRead and WideConnection preserve stream dtypes and gating math")
    func wideResiduals() {
        MLXRandom.seed(42)
        let streams = MLXRandom.normal([2, 5, 3, 16]).asType(.bfloat16)
        let update = MLXRandom.normal([2, 5, 16]).asType(.bfloat16)
        let conn = Mistral5WideConnection(numResiduals: 3, maxForget: 0.1)
        try? conn.update(
            parameters: ModuleParameters.unflattened([
                "read_logit": MLXArray([Float(0.2), -0.5, 1.0]),
                "write_logit": MLXArray([Float(-0.3), 0.7, 0.0]),
                "retention_logit": MLXArray([Float(0.5), -1.2, 2.0]),
            ]),
            verify: .all)

        let read = conn.read(streams)
        let written = conn.write(streams, update: update)
        #expect(read.dtype == .bfloat16)
        #expect(written.dtype == .bfloat16)
        #expect(read.shape == [2, 5, 16])
        #expect(written.shape == [2, 5, 3, 16])

        let w = sigmoid(conn.readLogit.asType(.float32)).asType(.bfloat16).asType(.float32)
        let refRead =
            (streams[0..., 0..., 0, 0...].asType(.float32) * w[0]
            + streams[0..., 0..., 1, 0...].asType(.float32) * w[1]
            + streams[0..., 0..., 2, 0...].asType(.float32) * w[2]).asType(.bfloat16)
        #expect(arrayEqual(read, refRead).item(Bool.self))
    }

    @Test(
        "GDP groupedUpdate + portableUnitLowerInverse matches sequential recurrence",
        arguments: [(63, 2), (64, 24), (129, 2)]
    )
    func gdpGroupedPrefillParity(steps: Int, heads: Int) {
        MLXRandom.seed(UInt64(steps))
        let shape = [2, steps, heads]
        let q = unitNorm(MLXRandom.normal(shape + [32]))
        let k = unitNorm(MLXRandom.normal(shape + [32]))
        let v = MLXRandom.normal(shape + [16])
        let decayMask = (MLXArray(Int32(0) ..< Int32(steps)) % 3 .== 0)[.newAxis, 0..., .newAxis]
        let g = -MLXRandom.uniform(low: 0, high: 1, shape) * decayMask.asType(.float32)
        let beta = MLXRandom.uniform(low: 0, high: 1, shape)
        let state = MLXRandom.normal([2, heads, 16, 32])
        let pos = MLXArray(Int32(0) ..< Int32(steps))
        let mask = stacked([pos .>= 5, pos .< Int32(steps - 7)], axis: 0)

        let (actual, finalState) = mistral5GroupedUpdate(
            q: q, k: k, v: v, logDecay: g, beta: beta, state: state, mask: mask)

        let invSqrtDk = pow(Float(32), -0.5)
        let (expectedRaw, refState) = mistral5GatedDeltaOps(
            q: q * invSqrtDk, k: k, v: v, g: exp(g), beta: beta, state: state, mask: mask)
        let expected = which(
            mask[.ellipsis, .newAxis, .newAxis], expectedRaw, MLXArray(Float(0)))

        #expect(finalState.dtype == DType.float32)
        assertClose(actual, expected, atol: 2e-5)
        assertClose(finalState, refState, atol: 2e-5)
    }

    @Test(
        "GDP prefill cache matches step-by-step decode with left and right padding",
        arguments: [false, true])
    func gdpPrefillCachePadding(left: Bool) throws {
        MLXRandom.seed(123)
        let config = try makeTinyConfig()
        let layer = Mistral5GatedDeltaProduct(config)
        let x = MLXRandom.normal([2, 45, config.hiddenSize])
        let cache = ArraysCache(size: 2, leftPadding: left ? [0, 7] : nil)
        if !left {
            cache.prepare(lengths: [45, 38])
        }
        _ = layer(x, cache: cache)
        cache.finalize()
        let nextX = MLXRandom.normal([2, 1, config.hiddenSize])
        let actual = layer(nextX, cache: cache)

        let seq1 = left ? x[1 ..< 2, 7..., 0...] : x[1 ..< 2, ..<38, 0...]
        for (i, sequence) in [x[0 ..< 1], seq1].enumerated() {
            let single = ArraysCache(size: 2)
            for t in 0 ..< sequence.dim(1) {
                _ = layer(sequence[0..., t ..< (t + 1)], cache: single)
            }
            let expected = layer(nextX[i ..< (i + 1)], cache: single)
            assertClose(actual[i], expected[0], atol: 2e-5)
            #expect(cache[1]?.dtype == .float32)
            for (s, ref) in zip(cache.state, single.state) {
                assertClose(s[i], ref[0], atol: 2e-5)
            }
        }
    }

    @Test("SparseAttention singleTileAttention, top-k gather, packed cache, and roundFP8")
    func sparseAttentionAndFP8() throws {
        MLXRandom.seed(66)
        // roundFP8 sanity & power-of-two scaling
        let fp8In = MLXRandom.normal([2, 64]).asType(.bfloat16)
        let fp8Out = roundFP8(fp8In, groupSize: 32)
        #expect(fp8Out.dtype == .bfloat16)
        #expect(fp8Out.shape == fp8In.shape)
        assertClose(fp8Out, fp8In, rtol: 0.25, atol: 0.15)

        // singleTileAttention parity + fully padded row zeros out cleanly
        let q = MLXRandom.normal([2, 9, 4, 256]).asType(.bfloat16)
        let k = MLXRandom.normal([2, 1, 64, 256]).asType(.bfloat16)
        let v = MLXRandom.normal(k.shape).asType(.bfloat16)
        let causal =
            MLXArray(Int32(0) ..< Int32(64))[.newAxis, 0...]
            .<= MLXArray(Int32(55) ..< Int32(64))[0..., .newAxis]
        let actual = singleTileAttention(q: q, k: k, v: v, mask: .causal)
        let logits =
            matmul(
                q.asType(.float32).swappedAxes(1, 2),
                k.asType(.float32).swappedAxes(2, 3)
            ) / Float(16)
        let maskedLogits = which(causal, logits, MLXArray(-Float.infinity))
        let weights = exp(maskedLogits - max(maskedLogits, axis: -1, keepDims: true))
        let result = matmul(weights.asType(.bfloat16).asType(.float32), v.asType(.float32))
        let expected = (result / weights.sum(axis: -1, keepDims: true)).asType(.bfloat16)
            .swappedAxes(1, 2)
        assertClose(actual, expected, atol: 0.004)

        let fullyMasked = stacked([causal, MLXArray.zeros(like: causal)], axis: 0)[
            0..., .newAxis, 0..., 0...]
        let paddedOut = singleTileAttention(q: q, k: k, v: v, mask: .array(fullyMasked))
        #expect(arrayEqual(actual[0], paddedOut[0]).item(Bool.self))
        #expect((paddedOut[1] .== 0).all().item(Bool.self))

        // Packed [k, index_k] cache & sparse top-k gather (kLen > topk)
        let config = try makeTinyConfig(topk: 3)
        let attn = Mistral5SparseAttention(config)
        let cache = KVCacheSimple()
        let x = MLXRandom.normal([1, 10, config.hiddenSize])
        let out = attn(x, cache: cache)
        #expect(out.shape == [1, 10, config.hiddenSize])
        let cachedK = cache.state[0]
        #expect(cachedK.shape == [1, 1, 10, config.headDim + config.dsa.headDim])
        let decodeOut = attn(MLXRandom.normal([1, 1, config.hiddenSize]), cache: cache)
        #expect(decodeOut.shape == [1, 1, config.hiddenSize])
        #expect(cache.offset == 11)
    }

    @Test("ShortcutMoE activation rounding, router bias isolation, routedScale, and MXFP4")
    func shortcutMoEAndMXFP4() throws {
        MLXRandom.seed(77)
        // Verify activation rounding distinction in bfloat16.
        let probe = MLXArray([Float(3.1415927), 0.7777, 1.3333, 5.1234]).asType(.bfloat16)
        let routedAct = mistral5RoutedActivation(probe, limit: 16.0)
        let denseAct = mistral5ClampedRelu2(probe, limit: 16.0)
        #expect(routedAct.dtype == .bfloat16)
        #expect(denseAct.dtype == .bfloat16)
        let clampedF32 = mistral5ClampedRelu(probe, limit: 16.0)
        #expect(arrayEqual(routedAct, square(clampedF32.asType(.bfloat16))).item(Bool.self))
        #expect(arrayEqual(denseAct, square(clampedF32).asType(.bfloat16)).item(Bool.self))

        // Verify router bias changes selection without altering normalized mixing weights.
        let config = try makeTinyConfig(routerBiasSpace: "score")
        let moe = Mistral5ShortcutMoE(config)
        let x = MLXRandom.normal([1, 4, config.hiddenSize])
        let (baseIds, baseWeights) = moe.route(x)
        #expect(baseIds.shape == [1, 4, config.moe.numExpertsPerTok])
        let weightSums = baseWeights.sum(axis: -1)
        assertClose(
            weightSums, MLXArray.full(weightSums.shape, values: MLXArray(config.moe.routedScale)),
            atol: 1e-4)

        let rawLogits = moe.gate(x.asType(.float32))
        let rawScores = sigmoid(rawLogits)
        try moe.update(
            parameters: ModuleParameters.unflattened([
                "router_biases": MLXArray([Float(0), 0, 100.0, 100.0])
            ]),
            verify: .none)
        let (biasedIds, biasedWeights) = moe.route(x)
        let picked = biasedIds.asArray(Int32.self)
        #expect(picked.allSatisfy { $0 == 2 || $0 == 3 })
        let expectedSelected = takeAlong(rawScores, biasedIds, axis: -1)
        let expectedWeights =
            expectedSelected / expectedSelected.sum(axis: -1, keepDims: true)
            * config.moe.routedScale
        assertClose(biasedWeights, expectedWeights, atol: 1e-5)

        // Verify MXFP4 QuantizedSwitchLinear forward pass on packed experts.
        let qExperts = Mistral5PackedExperts(config)
        let fc1Q = QuantizedSwitchLinear(qExperts.fc1, groupSize: 32, bits: 4, mode: .mxfp4)
        let fc2Q = QuantizedSwitchLinear(qExperts.fc2, groupSize: 32, bits: 4, mode: .mxfp4)
        qExperts.update(
            modules: ModuleChildren.unflattened([("fc1", fc1Q), ("fc2", fc2Q)]))
        let latentX = MLXRandom.normal([2, 10, config.moe.expertLatentDim]).asType(.bfloat16)
        let expertIds = MLXArray(
            Array(0 ..< 40).map { Int32($0 % 4) },
            [2, 10, 2]
        )
        let expertWeights = MLXArray.full([2, 10, 2], values: MLXArray(Float(0.5)))
        let qOut = qExperts.weighted(latentX, indices: expertIds, weights: expertWeights)
        #expect(qOut.dtype == .bfloat16)
        #expect(qOut.shape == [2, 10, config.moe.expertLatentDim])
        #expect(isFinite(qOut).all().item(Bool.self))
    }

    @Test(
        "Full Mistral5TextModel prefill, decode, padding parity, and FP32 logits",
        arguments: [3, 64])
    func fullModelPaddingAndDecode(topk: Int) throws {
        MLXRandom.seed(11)
        let config = try makeTinyConfig(topk: topk)
        let model = Mistral5TextModel(config)
        let length = 11
        let x = MLXArray(Int32(1) ..< Int32(length + 1))[.newAxis, 0...]
        let pad = MLXArray.full([1, 2], values: MLXArray(Int32(11)))
        let batch = concatenated(
            [
                concatenated([pad, x[0..., ..<(length - 2)]], axis: 1),
                x,
                concatenated([x[0..., ..<(length - 2)], pad], axis: 1),
            ], axis: 0)
        let positions = MLXArray(Int32(0) ..< Int32(length))
        let mask = stacked(
            [
                positions .>= 2,
                positions .>= 0,
                positions .< Int32(length - 2),
            ], axis: 0
        ).asType(.int32)

        let expected = model(x, cache: nil)
        #expect(expected.dtype == .float32)
        #expect(expected.shape == [1, length, config.vocabSize])

        let logits = model.forwardWithPaddingMask(batch, cache: nil, paddingMask: mask)
        #expect(logits.dtype == .float32)
        assertClose(logits[0, 2...], expected[0, ..<(length - 2)], atol: 2e-5)
        assertClose(logits[1], expected[0], atol: 2e-5)
        assertClose(logits[2, ..<(length - 2)], expected[0, ..<(length - 2)], atol: 2e-5)

        // Padding in a prefill chunk must remain invisible to later decode steps.
        let cache = try model.newCache(parameters: nil)
        #expect(cache[0] is ArraysCache)
        #expect(cache[1] is ArraysCache)
        #expect(cache[2] is KVCacheSimple)
        #expect(cache[3] is ArraysCache)
        _ = model.forwardWithPaddingMask(batch, cache: cache, paddingMask: mask)
        let decodeToken = MLXArray.full([3, 1], values: MLXArray(Int32(length - 1)))
        let decodeLogits = model(decodeToken, cache: cache)
        #expect(decodeLogits.dtype == .float32)
        assertClose(decodeLogits[0, 0], expected[0, length - 2], atol: 2e-5)
        assertClose(decodeLogits[2, 0], expected[0, length - 2], atol: 2e-5)
    }

    @Test("OutputProjection produces FP32 logits matching step-by-step projection")
    func outputProjectionFP32() {
        MLXRandom.seed(17)
        let head = Mistral5OutputProjection(256, 512, bias: false)
        try? head.update(
            parameters: ModuleParameters.unflattened(["weight": head.weight.asType(.bfloat16)]),
            verify: .all)
        let x = MLXRandom.normal([3, 4, 256]).asType(.bfloat16)
        let logits = head(x)
        #expect(logits.dtype == .float32)
        let ref = matmul(x.asType(.float32), head.weight.transposed())
        assertClose(logits, ref, atol: 1e-5)
        let steps = concatenated((0 ..< 4).map { head(x[0..., $0 ..< ($0 + 1)]) }, axis: 1)
        #expect(arrayEqual(logits, steps).item(Bool.self))
    }

    @Test("Real HF params.json decodes cleanly with null lower_bound and FP8 flags")
    func realHFParamsDecoding() throws {
        let path = "/Volumes/ML-FT/mistral5-nano-safetensors/params.json"
        guard FileManager.default.fileExists(atPath: path) else {
            return
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let config = try Mistral5TextConfiguration.fromConsolidated(paramsData: data)
        #expect(config.hiddenSize == 3072)
        #expect(config.intermediateSize == 12288)
        #expect(config.vocabSize == 262144)
        #expect(config.numAttentionHeads == 16)
        #expect(config.numKeyValueHeads == 1)
        #expect(config.headDim == 256)
        #expect(config.hybridLayerPattern.count == 72)
        #expect(config.blocks.count == 40)
        #expect(config.gdp.nQKHeads == 24)
        #expect(config.gdp.nVHeads == 24)
        #expect(config.gdp.qkHeadDim == 128)
        #expect(config.gdp.vHeadDim == 64)
        #expect(config.gdp.decay.lowerBound == nil)
        #expect(config.dsa.topk == 2048)
        #expect(config.dsa.nHeads == 4)
        #expect(config.dsa.headDim == 128)
        #expect(config.dsa.fp8Indexer == true)
        #expect(config.dsa.fp8KVCache == true)
        #expect(config.dsa.sharing != nil)
        #expect(config.moe.numExperts == 512)
        #expect(config.moe.numExpertsPerTok == 10)
        #expect(config.moe.expertLatentDim == 768)
        #expect(config.moe.expertHiddenDim == 4096)
        #expect(config.moe.expertPartitions == 1)
        #expect(config.numResiduals == 3)
        #expect(abs(config.maxForget - 0.1) < 1e-6)
    }

    @Test("Converted mistral5-nano-mlx config.json decodes cleanly")
    func realMLXConfigDecoding() throws {
        let path = "/Volumes/ML-FT/mistral5-nano-mlx/config.json"
        guard FileManager.default.fileExists(atPath: path) else {
            return
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let config = try JSONDecoder().decode(Mistral5TextConfiguration.self, from: data)
        #expect(config.modelType == "mistral5_text")
        #expect(config.hiddenSize == 3072)
        #expect(config.intermediateSize == 12288)
        #expect(config.vocabSize == 262144)
        #expect(config.numAttentionHeads == 16)
        #expect(config.numKeyValueHeads == 1)
        #expect(config.headDim == 256)
        #expect(config.blocks.count == 40)
        #expect(config.gdp.decay.lowerBound == nil)
        #expect(config.dsa.fp8Indexer == true)
        #expect(config.dsa.fp8KVCache == true)
        #expect(config.dsa.sharing != nil)
        #expect(config.moe.numExperts == 512)
        #expect(config.moe.numExpertsPerTok == 10)
    }

    private func loadOracleModel(fixtureDir: String) throws -> (
        Mistral5TextModel, [String: MLXArray]
    ) {
        let paramsURL = URL(fileURLWithPath: "\(fixtureDir)/params.json")
        let weightsURL = URL(fileURLWithPath: "\(fixtureDir)/mlx_names.safetensors")
        let expectedURL = URL(fileURLWithPath: "\(fixtureDir)/expected.safetensors")

        let config = try Mistral5TextConfiguration.fromConsolidated(
            paramsData: try Data(contentsOf: paramsURL))
        let model = Mistral5TextModel(config)

        for layer in model.model.layers {
            if let moe = layer.ffn as? Mistral5ShortcutMoE {
                let experts = moe.experts
                let fc1Q = QuantizedSwitchLinear(
                    experts.fc1, groupSize: 32, bits: 4, mode: .mxfp4)
                let fc2Q = QuantizedSwitchLinear(
                    experts.fc2, groupSize: 32, bits: 4, mode: .mxfp4)
                experts.update(
                    modules: ModuleChildren.unflattened([("fc1", fc1Q), ("fc2", fc2Q)]))
            }
        }

        let weights = try MLX.loadArrays(url: weightsURL)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        let expected = try MLX.loadArrays(url: expectedURL)
        return (model, expected)
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        max(abs(a.asType(.float32) - b.asType(.float32))).item(Float.self)
    }

    @Test(
        "Oracle FP32 full parity against mlx-vlm reference fixtures",
        arguments: ["f32_dense", "f32_sparse"]
    )
    func oracleFP32Parity(fixture: String) throws {
        let fixtureDir = "/Volumes/ML-FT/mistral5-oracle/fixtures/\(fixture)"
        guard FileManager.default.fileExists(atPath: "\(fixtureDir)/expected.safetensors") else {
            return
        }
        let (model, expected) = try loadOracleModel(fixtureDir: fixtureDir)
        let atol: Float = 2e-5
        var summary: [String] = []

        for n in [1, 7, 11, 45] {
            let prefix = "n\(n)"
            let idsAll = expected["\(prefix).ids"]!
            let ids = idsAll[0..., ..<n]
            let cache = model.makeCache()

            let x = model.model.embedTokens(ids)
            var streams = broadcast(
                x[.ellipsis, .newAxis, 0...],
                to: [1, n, model.configuration.numResiduals, x.dim(-1)])

            var maxLayerDiff: Float = 0
            for (li, layer) in model.model.layers.enumerated() {
                let mixerIn = layer.attentionNorm(layer.attentionConnection.read(streams))
                let expMixerIn = expected["\(prefix).layer\(li).mixer_in"]!
                let dIn = maxAbsDiff(mixerIn, expMixerIn)
                maxLayerDiff = max(maxLayerDiff, dIn)
                #expect(dIn <= atol, "\(fixture) \(prefix) layer\(li).mixer_in diff=\(dIn)")

                let mixerOut: MLXArray
                if let gdp = layer.attention as? Mistral5GatedDeltaProduct {
                    mixerOut = gdp(mixerIn, cache: nil)
                } else if let attn = layer.attention as? Mistral5SparseAttention {
                    mixerOut = attn(mixerIn, cache: nil)
                } else {
                    fatalError("Unexpected mixer")
                }
                let expMixerOut = expected["\(prefix).layer\(li).mixer_out"]!
                let dOut = maxAbsDiff(mixerOut, expMixerOut)
                maxLayerDiff = max(maxLayerDiff, dOut)
                #expect(dOut <= atol, "\(fixture) \(prefix) layer\(li).mixer_out diff=\(dOut)")

                if let moe = layer.ffn as? Mistral5ShortcutMoE,
                    let reader = layer.shortcutMoEReader
                {
                    let scRaw = reader(streams)
                    let sc =
                        (moe.shortcutMoEPreNorm as? Mistral5RMSNorm)?(scRaw) ?? scRaw
                    let (ix, wt) = moe.route(sc)
                    let order = argSort(ix, axis: -1)
                    let sortedIx = takeAlong(ix, order, axis: -1).asType(.uint32)
                    let sortedWt = takeAlong(wt, order, axis: -1)
                    let expIx = expected["\(prefix).layer\(li).experts"]!.asType(.uint32)
                    let expWt = expected["\(prefix).layer\(li).expert_weights"]!
                    #expect(
                        arrayEqual(sortedIx, expIx).item(Bool.self),
                        "\(fixture) \(prefix) layer\(li).experts mismatch")
                    let dWt = maxAbsDiff(sortedWt, expWt)
                    maxLayerDiff = max(maxLayerDiff, dWt)
                    #expect(
                        dWt <= atol, "\(fixture) \(prefix) layer\(li).expert_weights diff=\(dWt)")
                }

                streams = layer(streams, cache: cache[li])
                let expStreams = expected["\(prefix).layer\(li).streams"]!
                let dStreams = maxAbsDiff(streams, expStreams)
                maxLayerDiff = max(maxLayerDiff, dStreams)
                #expect(
                    dStreams <= atol, "\(fixture) \(prefix) layer\(li).streams diff=\(dStreams)")

                for (ci, c) in cache[li].state.enumerated() {
                    let expC = expected["\(prefix).layer\(li).cache\(ci)"]!
                    let dC = maxAbsDiff(c, expC)
                    maxLayerDiff = max(maxLayerDiff, dC)
                    #expect(dC <= atol, "\(fixture) \(prefix) layer\(li).cache\(ci) diff=\(dC)")
                }
            }

            let logits = model(ids, cache: nil)
            let dLogits = maxAbsDiff(logits, expected["\(prefix).logits"]!)
            #expect(dLogits <= atol, "\(fixture) \(prefix) logits diff=\(dLogits)")

            var decodeSteps: [MLXArray] = []
            for t in n ..< (n + 4) {
                decodeSteps.append(model(idsAll[0..., t ..< (t + 1)], cache: cache))
            }
            let decodeLogits = concatenated(decodeSteps, axis: 1)
            let dDecode = maxAbsDiff(decodeLogits, expected["\(prefix).decode_logits"]!)
            #expect(dDecode <= atol, "\(fixture) \(prefix) decode_logits diff=\(dDecode)")

            let c2 = model.makeCache()
            let cut = max(1, n / 2)
            var chunkParts: [MLXArray] = []
            chunkParts.append(model(idsAll[0..., ..<cut], cache: c2))
            if cut < n {
                chunkParts.append(model(idsAll[0..., cut ..< n], cache: c2))
            }
            let chunkedLogits = concatenated(chunkParts, axis: 1)
            let dChunk = maxAbsDiff(chunkedLogits, expected["\(prefix).chunked_logits"]!)
            #expect(dChunk <= atol, "\(fixture) \(prefix) chunked_logits diff=\(dChunk)")

            summary.append(
                "\(prefix): layers=\(maxLayerDiff) logits=\(dLogits) decode=\(dDecode) chunked=\(dChunk)"
            )
        }
        print("[ORACLE \(fixture)] " + summary.joined(separator: " | "))
    }

    @Test(
        "Oracle BF16 layer-by-layer parity from mixer_in",
        arguments: ["bf16_dense", "bf16_sparse"]
    )
    func oracleBF16LayerParity(fixture: String) throws {
        let fixtureDir = "/Volumes/ML-FT/mistral5-oracle/fixtures/\(fixture)"
        guard FileManager.default.fileExists(atPath: "\(fixtureDir)/expected.safetensors") else {
            return
        }
        let (model, expected) = try loadOracleModel(fixtureDir: fixtureDir)
        var summary: [String] = []

        for n in [1, 7, 11, 45] {
            let prefix = "n\(n)"
            var maxOutDiff: Float = 0
            for (li, layer) in model.model.layers.enumerated() {
                let mixerIn = expected["\(prefix).layer\(li).mixer_in"]!
                let expOut = expected["\(prefix).layer\(li).mixer_out"]!
                let actualOut: MLXArray
                if let gdp = layer.attention as? Mistral5GatedDeltaProduct {
                    actualOut = gdp(mixerIn, cache: nil)
                } else if let attn = layer.attention as? Mistral5SparseAttention {
                    actualOut = attn(mixerIn, cache: nil)
                } else {
                    fatalError("Unexpected mixer")
                }
                #expect(actualOut.dtype == expOut.dtype)
                #expect(isFinite(actualOut).all().item(Bool.self))
                let dOut = maxAbsDiff(actualOut, expOut)
                maxOutDiff = max(maxOutDiff, dOut)
                // Allow bounded bf16 rounding tolerance (larger for sparse top-k flips).
                let limit: Float = fixture == "bf16_sparse" ? 0.5 : 0.05
                #expect(
                    dOut <= limit,
                    "\(fixture) \(prefix) layer\(li).mixer_out diff=\(dOut) > \(limit)")
            }
            summary.append("\(prefix): maxMixerOut=\(maxOutDiff)")
        }
        print("[ORACLE \(fixture)] " + summary.joined(separator: " | "))
    }

    @Test(
        "mistral5_logits GPU kernel matches FP32 reference for single, verify, and chunked rows",
        arguments: [1, 4, 8, 11]
    )
    func logitsKernelParity(rows: Int) {
        guard Device.defaultDevice() == .gpu else { return }
        MLXRandom.seed(UInt64(170 + rows))
        let head = Mistral5OutputProjection(256, 512, bias: false)
        try? head.update(
            parameters: ModuleParameters.unflattened(["weight": head.weight.asType(.bfloat16)]),
            verify: .all)
        let x = MLXRandom.normal([2, rows, 256]).asType(.bfloat16)
        let logits = head(x)
        #expect(logits.dtype == .float32)
        #expect(logits.shape == [2, rows, 512])
        let ref = matmul(x.asType(.float32), head.weight.transposed())
        assertClose(logits, ref, atol: 1e-5)
    }

    @Test(
        "Unit lower inverse Metal kernels match portableUnitLowerInverse",
        arguments: [24, 32]
    )
    func unitLowerInverseKernelsParity(heads: Int) {
        guard Device.defaultDevice() == .gpu else { return }
        MLXRandom.seed(UInt64(900 + heads))
        let raw = MLXRandom.normal([2, heads, 64, 64]) * 0.05
        let lower = tril(raw, k: -1)
        let actual = mistral5UnitLowerInverse(lower)
        let expected = portableUnitLowerInverse(lower)
        #expect(actual.dtype == .float32)
        #expect(actual.shape == lower.shape)
        assertClose(actual, expected, atol: 1e-5)
    }

    @Test(
        "GatedDeltaProduct GPU gatedDeltaKernel matches ops fallback (unmasked and masked)",
        arguments: [false, true]
    )
    func gdpKernelMatchesOps(masked: Bool) {
        guard Device.defaultDevice() == .gpu, isGatedDeltaKernelAvailable else { return }
        MLXRandom.seed(masked ? 401 : 400)
        let b = 2
        let t = 6
        let h = 4
        let dk = 32
        let dv = 16
        let q = unitNorm(MLXRandom.normal([b, t, h, dk])) * pow(Float(dk), -0.5)
        let k = unitNorm(MLXRandom.normal([b, t, h, dk]))
        let v = MLXRandom.normal([b, t, h, dv])
        let g = exp(-MLXRandom.uniform(low: 0, high: 0.5, [b, t, h]))
        let beta = MLXRandom.uniform(low: 0, high: 1, [b, t, h])
        let state = MLXRandom.normal([b, h, dv, dk])
        let mask: MLXArray? =
            masked
            ? (MLXArray(Int32(0) ..< Int32(t))[.newAxis, 0...]
                .>= MLXArray([Int32(0), 2])[0..., .newAxis]) : nil

        let (kY, kState) = gatedDeltaKernel(
            q: q, k: k, v: v, g: g, beta: beta, state: state, mask: mask)
        let (oY, oState) = mistral5GatedDeltaOps(
            q: q, k: k, v: v, g: g, beta: beta, state: state, mask: mask)
        assertClose(kState, oState, atol: 2e-5)
        if let mask {
            let validY = which(mask[.ellipsis, .newAxis, .newAxis], kY, MLXArray(Float(0)))
            let refY = which(mask[.ellipsis, .newAxis, .newAxis], oY, MLXArray(Float(0)))
            assertClose(validY, refY, atol: 2e-5)
        } else {
            assertClose(kY, oY, atol: 2e-5)
        }
    }

    @Test("Compiled causalSiLU handles varying sequence lengths (shapeless)")
    func causalSiLUShapelessLengths() {
        MLXRandom.seed(512)
        let w = MLXRandom.normal([64, 4, 1]).asType(.bfloat16)
        for n in [1, 7, 11, 45] {
            let x = MLXRandom.normal([2, n + 3, 64]).asType(.bfloat16)
            var raw = MLXArray.zeros([2, n, 64], dtype: .float32)
            for i in 0 ..< 4 {
                raw = raw + x[0..., i ..< (i + n), 0...].asType(.float32) * w[0..., i, 0]
            }
            let expected = (raw / (1 + exp(-raw))).asType(.bfloat16)
            let actual = causalSiLU(x, weight: w)
            #expect(actual.shape == [2, n, 64])
            #expect(actual.dtype == .bfloat16)
            #expect(arrayEqual(actual, expected).item(Bool.self))
        }
    }

    @Test("Mistral5TextModel exposes [THINK]/[/THINK] reasoningConfig and nextTokenLogits")
    func reasoningConfigAndNextTokenLogits() throws {
        let config = try makeTinyConfig()
        let model = Mistral5TextModel(config)
        let reasoning = try #require(model.reasoningConfig)
        #expect(reasoning.startDelimiter == "[THINK]")
        #expect(reasoning.endDelimiter == "[/THINK]")
        #expect(reasoning.promptStrategy == .alwaysOn)
        #expect(reasoning.isSpecialToken == true)
        #expect(reasoning.implicitEndDelimiters == ["[TOOL_CALLS]"])
        #expect(model.toolCallFormat == .mistral)

        let ids = MLXArray(Int32(1) ..< Int32(6))[.newAxis, 0...]
        let full = model(ids, cache: nil)
        let last = model.nextTokenLogits(LMInput.Text(tokens: ids), cache: nil, state: nil).logits
        #expect(last.shape == [1, 1, config.vocabSize])
        assertClose(last, full[0..., (-1)..., 0...], atol: 1e-5)
    }
}
