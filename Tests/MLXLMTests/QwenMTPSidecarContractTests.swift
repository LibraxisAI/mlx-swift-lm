// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

@Suite("Qwen35 & Qwen4Exp grant-ai MTPLX Sidecar Contract", .serialized)
struct QwenMTPSidecarContractTests {
    private static func baseTextConfig() -> [String: Any] {
        [
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": 1024,
            "mtp_num_hidden_layers": 1,
        ]
    }

    private static func validContract() -> [String: Any] {
        [
            "base_hidden_variant": "post_norm",
            "concat_order": "embedding_hidden",
            "hidden_variant": "post_norm",
            "mtp_position_mode": "local",
            "mtp_quant_group_size": 64,
            "mtp_quant_mode": "affine",
        ]
    }

    @Test("Qwen35MTP loads grant-ai sidecar contract including included:false and empty quantization map")
    func qwen35SidecarMetadataAccepted() throws {
        let root: [String: Any] = [
            "model_type": "qwen3_5",
            "text_config": Self.baseTextConfig(),
            "mtplx_mtp": ["included": false],
            "mtplx_mtp_quantization": [:] as [String: Any],
            "mlx_lm_extra_tensors": ["mtp_file": "mtp.safetensors"],
            "mtplx_mtp_contract": Self.validContract(),
        ]
        let data = try JSONSerialization.data(withJSONObject: root)
        let metadata = try Qwen35InlineMTPAssistant.loadMetadata(configurationData: data)
        #expect(metadata.prefix == "mtp.")
        #expect(metadata.sidecar?.file == "mtp.safetensors")
        #expect(metadata.sidecar?.groupSize == 64)
        #expect(metadata.quantization == nil)
    }

    @Test("QwenMTPSidecar rejects path traversal and non-safetensors filenames")
    func sidecarRejectsPathTraversal() {
        for bad in ["../mtp.safetensors", "/tmp/mtp.safetensors", "sub/mtp.safetensors", "mtp.bin", ".safetensors"] {
            let root: [String: Any] = [
                "mlx_lm_extra_tensors": ["mtp_file": bad],
                "mtplx_mtp_contract": Self.validContract(),
            ]
            #expect(throws: Error.self) {
                _ = try QwenMTPSidecar.contract(
                    root: root, invalid: { Qwen35InlineMTPError.invalidConfiguration($0) })
            }
        }
    }

    @Test("Qwen4Exp sanitize remaps grant-ai ple.conv_weight to ple.conv1d.weight")
    func qwen4ExpSanitizeRemapsPLEConvWeight() {
        var text = Qwen4ExpTextConfiguration()
        text.hiddenLayers = 2
        text.layerTypes = ["linear_attention", "linear_attention"]
        text.hiddenSize = 16
        text.hcCount = 2
        text.hcLowrank = 8
        text.pleLayerIds = [2]
        text.pleEmbedDim = 16
        text.pleConvKernelSize = 4
        text.numExperts = 0
        let model = Qwen4ExpModel(Qwen4ExpConfiguration(textConfig: text))

        let mlxLayout = MLXArray.zeros([32, 4, 1], dtype: .bfloat16)
        let sanitizedMLX = model.sanitize(weights: [
            "language_model.model.layers.1.ple.conv_weight": mlxLayout
        ])
        #expect(sanitizedMLX["language_model.model.layers.1.ple.conv_weight"] == nil)
        #expect(sanitizedMLX["language_model.model.layers.1.ple.conv1d.weight"]?.shape == [32, 4, 1])

        let ptLayout = MLXArray.zeros([32, 1, 4], dtype: .bfloat16)
        let sanitizedPT = model.sanitize(weights: [
            "language_model.model.layers.1.ple.conv_weight": ptLayout
        ])
        #expect(sanitizedPT["language_model.model.layers.1.ple.conv1d.weight"]?.shape == [32, 4, 1])
    }

    @Test("QwenMTPSidecar infers mixed-precision 4-bit g32 and 8-bit g64 from logical input dims")
    func sidecarInfersMixedPrecision4BitG32And8BitG64() throws {
        let sidecar = QwenMTPSidecar(file: "mtp.safetensors", groupSize: 64)
        let weights: [String: MLXArray] = [
            "layers.0.self_attn.q_proj.weight": MLXArray.zeros([128, 320], dtype: .uint32),
            "layers.0.self_attn.q_proj.scales": MLXArray.ones([128, 80], dtype: .bfloat16),
            "layers.0.self_attn.q_proj.biases": MLXArray.zeros([128, 80], dtype: .bfloat16),
            "layers.0.mlp.gate.weight": MLXArray.zeros([16, 640], dtype: .uint32),
            "layers.0.mlp.gate.scales": MLXArray.ones([16, 40], dtype: .bfloat16),
            "layers.0.mlp.gate.biases": MLXArray.zeros([16, 40], dtype: .bfloat16),
            "layers.0.mlp.switch_mlp.down_proj.weight": MLXArray.zeros([4, 2560, 80], dtype: .uint32),
            "layers.0.mlp.switch_mlp.down_proj.scales": MLXArray.ones([4, 2560, 20], dtype: .bfloat16),
            "layers.0.mlp.switch_mlp.down_proj.biases": MLXArray.zeros([4, 2560, 20], dtype: .bfloat16),
        ]
        let dims: [String: Int] = [
            "layers.0.self_attn.q_proj": 2560,
            "layers.0.mlp.gate": 2560,
            "layers.0.mlp.switch_mlp.down_proj": 640,
        ]
        let scaled = Set(dims.keys)
        let quant = try QwenMTPSidecar.inferredQuantization(
            sidecar: sidecar,
            explicit: nil,
            weights: weights,
            scaledPaths: scaled,
            logicalInputDims: dims,
            invalid: { Qwen4ExpInlineMTPError.invalidConfiguration($0) },
            missing: { Qwen4ExpInlineMTPError.missingQuantization($0) })
        let qProj = quant?.quantization(layer: "layers.0.self_attn.q_proj")
        #expect(qProj?.bits == 4)
        #expect(qProj?.groupSize == 32)
        let gate = quant?.quantization(layer: "layers.0.mlp.gate")
        #expect(gate?.bits == 8)
        #expect(gate?.groupSize == 64)
        let switchDown = quant?.quantization(layer: "layers.0.mlp.switch_mlp.down_proj")
        #expect(switchDown?.bits == 4)
        #expect(switchDown?.groupSize == 32)
    }

    @Test("Qwen4Exp PLE mmap loads monolithic grant-ai ngram-table.safetensors sidecar")
    func qwen4ExpPLEMonolithicNgramSidecarMmapGather() throws {
        var text = Qwen4ExpTextConfiguration()
        text.hiddenLayers = 2
        text.pleLayerIds = [2]
        text.ngramSize = 3
        text.headsPerNgram = 2
        text.pleEmbedDim = 128
        text.ngramVocabSizeBase = 10
        text.makeNgramVocabSizeDivisibleBy = 16
        text.splitNgramParts = 4
        let tables = Qwen4ExpNGramTables(text, pleIndex: 0)
        let rows = tables.paddedVocabSize
        let headDim = tables.headEmbedDim
        #expect(headDim == 32)

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-ngram-sidecar-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer {
            Qwen4ExpPLEResidency.reset()
            try? FileManager.default.removeItem(at: dir)
        }

        let config: [String: Any] = [
            "model_type": "qwen4_exp",
            "mlx_lm_extra_tensors": ["ngram_file": "ngram-table.safetensors"],
        ]
        try JSONSerialization.data(withJSONObject: config)
            .write(to: dir.appendingPathComponent("config.json"))

        let rawFloat = MLXArray(
            (0 ..< (rows * headDim)).map { Float($0 % 17) * 0.125 - 1.0 },
            [rows, headDim]
        ).asType(.bfloat16)
        let (qWeight, qScales, qBiases) = quantized(rawFloat, groupSize: 32, bits: 4, mode: .affine)
        let sidecarURL = dir.appendingPathComponent("ngram-table.safetensors")
        try MLX.save(
            arrays: [
                "ngram.weight": qWeight,
                "ngram.scales": qScales,
                "ngram.biases": qBiases!,
            ],
            metadata: ["ngram_bits": "4", "ngram_group_size": "32"],
            url: sidecarURL)

        Qwen4ExpPLEResidency.modelDirectory = dir
        let embedding = Qwen4ExpNGramEmbedding(text, layerIndex: 1, pleIndex: 0, mmap: true)
        defer { embedding.releaseExternalResources() }
        try embedding.validateExternalResources()

        let expectedFull = dequantized(
            qWeight, scales: qScales, biases: qBiases, groupSize: 32, bits: 4, mode: .affine
        ).asType(.bfloat16)
        let sampleIds = [0, 3, rows - 1, 7]
        let gathered = embedding.gather(ids: [sampleIds])
        let expected = expectedFull[MLXArray(sampleIds)].reshaped(1, tables.embedDim)
        eval(gathered, expected)
        #expect(allClose(gathered, expected, rtol: 0, atol: 0).item(Bool.self))

        let deferred = try #require(embedding.deferredGather(tokenRows: 1))
        deferred.fill(sampleIds)
        eval(deferred.values)
        #expect(allClose(deferred.values, expected, rtol: 0, atol: 0).item(Bool.self))
    }

    @Test("Qwen4Exp sanitize unshifts MTPLX pre-shifted trunk norms and leaves Fusion/GDN norms intact")
    func qwen4ExpSanitizeUnshiftsMTPLXNormsOnly() {
        var text = Qwen4ExpTextConfiguration()
        text.hiddenLayers = 2
        text.layerTypes = ["linear_attention", "linear_attention"]
        text.hiddenSize = 16
        text.hcCount = 2
        text.hcLowrank = 8
        text.pleLayerIds = [2]
        text.pleEmbedDim = 16
        text.pleConvKernelSize = 4
        text.numExperts = 0
        let model = Qwen4ExpModel(Qwen4ExpConfiguration(textConfig: text))

        let onePointTwoFive = MLXArray([Float(1.25), Float(0.75)], [2]).asType(.bfloat16)
        let gdnNorm = MLXArray([Float(0.95), Float(1.05)], [2]).asType(.bfloat16)
        let convWeight = MLXArray.zeros([32, 4, 1], dtype: .bfloat16)

        // MTPLX format="mlx" checkpoint carries `.ple.conv_weight` and +1-shifted trunk norms.
        let mtplx = model.sanitize(weights: [
            "language_model.model.layers.1.ple.conv_weight": convWeight,
            "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": onePointTwoFive,
            "language_model.model.layers.1.ple.norm_key.weight": onePointTwoFive,
            "language_model.model.layers.1.ple.norm_query.weight": onePointTwoFive,
            "language_model.model.layers.1.ple.norm_conv.weight": onePointTwoFive,
            "language_model.model.layers.3.self_attn.q_norm.weight": onePointTwoFive,
            "language_model.model.layers.3.self_attn.k_norm.weight": onePointTwoFive,
            "language_model.model.layers.3.self_attn.indexer.q_layernorm.weight": onePointTwoFive,
            "language_model.model.layers.3.self_attn.indexer.k_layernorm.weight": onePointTwoFive,
            "language_model.model.hyper_connection_mixer.hc_norm.weight": onePointTwoFive,
            "language_model.model.layers.0.linear_attn.norm.weight": gdnNorm,
        ])
        let expectedUnshifted = MLXArray([Float(0.25), Float(-0.25)], [2]).asType(.bfloat16)
        for key in [
            "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
            "language_model.model.layers.1.ple.norm_key.weight",
            "language_model.model.layers.1.ple.norm_query.weight",
            "language_model.model.layers.1.ple.norm_conv.weight",
            "language_model.model.layers.3.self_attn.q_norm.weight",
            "language_model.model.layers.3.self_attn.k_norm.weight",
            "language_model.model.layers.3.self_attn.indexer.q_layernorm.weight",
            "language_model.model.layers.3.self_attn.indexer.k_layernorm.weight",
            "language_model.model.hyper_connection_mixer.hc_norm.weight",
        ] {
            let actual = mtplx[key]!
            eval(actual)
            #expect(allClose(actual, expectedUnshifted, rtol: 0, atol: 1e-2).item(Bool.self))
        }
        // GDN gated norm is 1-centered in both formats and must NOT be unshifted.
        let actualGDN = mtplx["language_model.model.layers.0.linear_attn.norm.weight"]!
        eval(actualGDN)
        #expect(allClose(actualGDN, gdnNorm, rtol: 0, atol: 0).item(Bool.self))

        // Standard Fusion/HF checkpoint carries `.ple.conv1d.weight` and zero-centered norms.
        let fusion = model.sanitize(weights: [
            "language_model.model.layers.1.ple.conv1d.weight": convWeight,
            "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight": expectedUnshifted,
        ])
        let fusionHC = fusion["language_model.model.layers.0.attn_hyper_connection.hc_norm.weight"]!
        eval(fusionHC)
        #expect(allClose(fusionHC, expectedUnshifted, rtol: 0, atol: 0).item(Bool.self))
    }

    @Test("Qwen4ExpMTP sidecar normalizer unshifts trunk norms on format=mlx while preserving pre_fc norms")
    func qwen4ExpMTPSidecarNormUnshift() {
        let oneCentered = MLXArray([Float(1.5), Float(0.5)], [2]).asType(.bfloat16)
        let zeroCenteredPreFC = MLXArray([Float(-0.75), Float(-0.25)], [2]).asType(.bfloat16)
        let input: [String: MLXArray] = [
            "hyper_connection_mixer.hc_norm.weight": oneCentered,
            "layers.0.attn_hyper_connection.hc_norm.weight": oneCentered,
            "layers.0.self_attn.q_norm.weight": oneCentered,
            "layers.0.self_attn.k_norm.weight": oneCentered,
            "layers.0.self_attn.indexer.q_layernorm.weight": oneCentered,
            "layers.0.self_attn.indexer.k_layernorm.weight": oneCentered,
            "pre_fc_norm_embedding.weight": zeroCenteredPreFC,
            "pre_fc_norm_hidden.weight": zeroCenteredPreFC,
        ]
        let normalized = Qwen4ExpInlineMTPAssistant.normalizeSidecarNorms(
            input, metadata: ["format": "mlx"])
        let expectedTrunk = MLXArray([Float(0.5), Float(-0.5)], [2]).asType(.bfloat16)
        for key in [
            "hyper_connection_mixer.hc_norm.weight",
            "layers.0.attn_hyper_connection.hc_norm.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
            "layers.0.self_attn.indexer.q_layernorm.weight",
            "layers.0.self_attn.indexer.k_layernorm.weight",
        ] {
            let actual = normalized[key]!
            eval(actual)
            #expect(allClose(actual, expectedTrunk, rtol: 0, atol: 1e-2).item(Bool.self))
        }
        for key in ["pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"] {
            let actual = normalized[key]!
            eval(actual)
            #expect(allClose(actual, zeroCenteredPreFC, rtol: 0, atol: 0).item(Bool.self))
        }

        // Without format=mlx metadata, weights remain untouched.
        let untouched = Qwen4ExpInlineMTPAssistant.normalizeSidecarNorms(input, metadata: [:])
        let hcUntouched = untouched["hyper_connection_mixer.hc_norm.weight"]!
        eval(hcUntouched)
        #expect(allClose(hcUntouched, oneCentered, rtol: 0, atol: 0).item(Bool.self))
    }
}
