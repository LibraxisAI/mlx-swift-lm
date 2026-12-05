// Copyright © 2026 Apple Inc.
//
// Fork: adapted to the fork's native `Qwen4ExpModel` / `Qwen4ExpConfiguration`
// (`Libraries/MLXLLM/Models/Qwen4Exp.swift`, fork.yaml section
// "Qwen 3.8 Next (native Qwen4 architecture)" and "Upstream tests adapted to the fork").
// Resident (`mmapPLE: false`) construction exercises the in-memory PLE tables without
// claiming the process-wide mmap PLE directory lane (`Qwen4ExpPLEResidency`).

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpTests: XCTestCase {

    // MARK: - Helpers

    private func configurationData(
        _ edit: (inout [String: Any]) -> Void = { _ in }
    ) throws -> Data {
        var root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(Qwen4ExpReferenceValues.configuration.utf8))
                as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        edit(&text)
        root["text_config"] = text
        return try JSONSerialization.data(withJSONObject: root)
    }

    private func configuration(
        _ edit: (inout [String: Any]) -> Void = { _ in }
    ) throws -> Qwen4ExpConfiguration {
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: configurationData(edit))
        try configuration.validateModelConfiguration()
        return configuration
    }

    private static let foldOne = [
        "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
        "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
    ]

    /// Generates the exact `tools/qwen4-exp-reference.py` (`mlx-lm`) parameter dictionary
    /// in sorted `mlx-lm` parameter-name order, then maps it to the fork's `mlx-vlm`
    /// checkpoint layout (`language_model.model.*`, raw zero-centered norms, split
    /// `block_inject_weight`, equal `ngram_embedding.shards.*`, and fused `switch_mlp`).
    private func referenceModel() throws -> Qwen4ExpModel {
        let cfg = try configuration {
            // `Qwen4ExpReferenceValues` omits `output_gate_type` (mlx-lm default: `silu`),
            // `mrope_section` for `head_dim = 32` (`rotary_dim = 8` -> `half_dim = 4`),
            // and splits the 4 n-gram heads into 4 equal row shards.
            $0["output_gate_type"] = "silu"
            $0["split_ngram_parts"] = 4
            $0["rope_parameters"] = [
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
            ] as [String: Any]
        }
        let model = Qwen4ExpModel(cfg, mmapPLE: false)
        let text = cfg.textConfig

        // Reconstruct mlx-lm's exact sorted parameter shape list from the fork's text model.
        var mlxLMShapes: [String: [Int]] = [:]
        for (name, parameter) in model.languageModel.parameters().flattened() {
            if name.hasSuffix(".block_inject_weight.weight")
                || name.contains(".ple.ple_embedding.ngram_embedding.")
            {
                continue
            }
            if name.hasSuffix(".input_mix_weight_down.weight") {
                let hasInject = !name.contains("hyper_connection_mixer.")
                let rows = hasInject ? text.hcLowrank + text.hcCount : text.hcLowrank
                mlxLMShapes[name] = [rows, parameter.dim(1)]
                continue
            }
            if name.hasSuffix(".mlp.switch_mlp.gate_up_proj.weight") {
                let base = String(name.dropLast("gate_up_proj.weight".count))
                let half = [parameter.dim(0), parameter.dim(1) / 2, parameter.dim(2)]
                mlxLMShapes[base + "gate_proj.weight"] = half
                mlxLMShapes[base + "up_proj.weight"] = half
                continue
            }
            mlxLMShapes[name] = parameter.shape
        }
        for (pleIndex, layerId) in text.pleLayerIds.enumerated() {
            let tables = Qwen4ExpNGramTables(text, pleIndex: pleIndex)
            let prefix = "model.layers.\(layerId - 1).ple.ple_embedding.ngram_embedding."
            for (head, vocab) in tables.headVocabSizes.enumerated() {
                mlxLMShapes["\(prefix)\(head).weight"] = [vocab, tables.headEmbedDim]
            }
        }

        var mlxLMWeights: [String: MLXArray] = [:]
        for (i, key) in mlxLMShapes.keys.sorted().enumerated() {
            let shape = mlxLMShapes[key]!
            let size = shape.reduce(1, *)
            let indices = MLXArray(Int32(0) ..< Int32(size))
            var values = ((indices * 7 + Int32(i * 13)) % 97 - 48).asType(.float32) / 256
            if shape.count == 1 && key.hasSuffix(".weight") {
                values = values + 1
            }
            mlxLMWeights[key] = values.reshaped(shape)
        }

        let checkpoint = try checkpointLayout(
            mlxLMWeights,
            lowrank: text.hcLowrank,
            prefix: "model.language_model.",
            raw: true,
            shard: "shards."
        )
        let sanitized = model.sanitize(weights: checkpoint)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(model)
        return model
    }

    private var referenceTokens: MLXArray {
        let rows = Qwen4ExpReferenceValues.tokens
        return MLXArray(rows.flatMap { $0 }).reshaped(rows.count, -1)
    }

    private struct CBv2RowState {
        let recurrent: CBv2RecurrentRequestState
        let cache: CBv2LayerCache
    }

    private func makeCBv2RowState(_ model: Qwen4ExpModel) throws -> CBv2RowState {
        let text = model.languageModel
        let kind = text.cbv2LayerKinds[0]
        let row = CBv2FullSequenceKV(
            promptLength: 64, maxLength: 128,
            kvHeads: text.configuration.kvHeads, headDim: text.configuration.headDim)
        let cache = CBv2LayerCache(layerIndex: kind.modelLayerIndex ?? 3, kind: kind, rows: [row])
        let recurrent = try CBv2RecurrentRequestState(spec: text.cbv2RecurrentStateSpec)
        return CBv2RowState(recurrent: recurrent, cache: cache)
    }

    private func cbv2Step(
        _ model: Qwen4ExpModel, _ tokens: MLXArray, state: CBv2RowState
    ) throws -> MLXArray {
        let text = model.languageModel
        let transaction = try state.recurrent.bind()
        let hidden = text.model.cbv2Forward(
            tokens, caches: [state.cache], recurrentState: [transaction])
        let logits = text.headLogits(hidden)
        let recurrentArrays = try transaction.evaluate()
        eval([logits] + recurrentArrays + state.cache.innerState())
        try transaction.commit()
        return logits
    }

    private func forwardRows(_ model: Qwen4ExpModel, _ tokens: MLXArray) throws -> MLXArray {
        let rows = try (0 ..< tokens.dim(0)).map { row -> MLXArray in
            let state = try makeCBv2RowState(model)
            return try cbv2Step(model, tokens[row ..< (row + 1)], state: state)
        }
        return concatenated(rows, axis: 0)
    }

    private func assertMatchesReference(
        _ logits: MLXArray, _ label: String, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        // Fork `Qwen4Exp` pins hidden residuals, recurrent conv rows and QSA KV to
        // bfloat16 (`Qwen4ExpActivation`, `Qwen4ExpNativeSparseGQA.activationType`),
        // whereas `Qwen4ExpReferenceValues` was generated in IEEE float32.
        let positions = MLXArray(Qwen4ExpReferenceValues.positions.map(Int32.init))
        let slice = take(logits, positions, axis: 1)[
            .ellipsis, ..<Qwen4ExpReferenceValues.vocabularySlice]
        let actual = ["logits": slice, "logsumexp": logits.logSumExp(axis: -1)]
        for (key, array) in actual {
            let values = try XCTUnwrap(Qwen4ExpReferenceValues.outputs[key], key)
            XCTAssertEqual(array.size, values.count, key, file: file, line: line)
            XCTAssertTrue(all(isFinite(array)).item(Bool.self), "\(label) \(key) finite", file: file, line: line)
            let difference = abs(array - MLXArray(values, array.shape)).max().item(Float.self)
            XCTAssertLessThan(difference, 0.35, "\(label) \(key)", file: file, line: line)
        }
    }

    private func flattened(_ model: Module) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    }

    private func assertSame(
        _ actual: [String: MLXArray], _ expected: [String: MLXArray], _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(Set(actual.keys), Set(expected.keys), label, file: file, line: line)
        for (key, value) in expected {
            guard let other = actual[key] else { continue }
            XCTAssertTrue(
                other.shape == value.shape && arrayEqual(other, value).item(Bool.self),
                "\(label): \(key)", file: file, line: line)
        }
    }

    /// `weights` of an `mlx-lm`-shaped model as an HF / `mlx-vlm` checkpoint stores them:
    /// under `prefix`, with unfolded norms when `raw`, `block_inject_weight` split out,
    /// and equal n-gram row shards.
    private func checkpointLayout(
        _ weights: [String: MLXArray], lowrank: Int, prefix: String, raw: Bool, shard: String
    ) throws -> [String: MLXArray] {
        var checkpoint = [String: MLXArray]()
        for (key, value) in weights {
            var key = key
            if let range = key.range(of: "model.") {
                key.replaceSubrange(range, with: prefix)
            }
            let fold = raw && Self.foldOne.contains { key.hasSuffix($0) }
            checkpoint[key] = fold ? value - 1 : value
        }
        for key in Array(checkpoint.keys) where key.hasSuffix("input_mix_weight_down.weight") {
            if key.contains("hyper_connection_mixer.") { continue }
            let base = String(key.dropLast("weight".count))
            let inject = base.replacingOccurrences(
                of: "input_mix_weight_down", with: "block_inject_weight")
            for name in ["weight", "scales", "biases"] {
                guard let value = checkpoint.removeValue(forKey: base + name) else { continue }
                checkpoint[base + name] = value[..<lowrank]
                checkpoint[inject + name] = value[lowrank...]
            }
        }
        for layer in [0, 1] {
            let tables = "\(prefix)layers.\(layer).ple.ple_embedding.ngram_embedding."
            for name in ["weight", "scales", "biases"] {
                let parts = (0 ..< 4).compactMap {
                    checkpoint.removeValue(forKey: "\(tables)\($0).\(name)")
                }
                if parts.isEmpty { continue }
                let table = concatenated(parts)
                let rows = (table.dim(0) + 127) / 128 * 128
                let padded = concatenated([
                    table,
                    MLXArray.zeros([rows - table.dim(0), table.dim(1)], dtype: table.dtype),
                ])
                for (i, part) in padded.split(parts: 4).enumerated() {
                    checkpoint["\(tables)\(shard)\(i).\(name)"] = part
                }
            }
        }
        return checkpoint
    }

    // MARK: - Configuration and registry

    func testRegistryCreatesModel() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: try configurationData { $0["ple_layer_ids"] = [] },
            modelType: "qwen4_exp")
        XCTAssertTrue(model is Qwen4ExpModel)
        XCTAssertEqual(model.toolCallFormat, .qwen35)
        XCTAssertEqual(model.reasoningConfig, QwenReasoningProtocol.tagged)
    }

    func testConfigurationDefaults() throws {
        let text = try configuration().textConfig
        XCTAssertEqual(text.eosTokenId, [1, 2])
        XCTAssertEqual(text.ropeTheta, 10_000_000)
        XCTAssertEqual(text.partialRotaryFactor, 0.25)
        XCTAssertEqual(text.seed, 1234)
        XCTAssertEqual(text.pleConvKernelSize, 4)
        XCTAssertEqual(text.outputGateType, "sigmoid")
        XCTAssertEqual(
            text.layerTypes,
            [
                "linear_attention", "linear_attention", "linear_attention",
                "qwen_sparse_attention",
            ])
    }

    func testReleasedConfigurationDecodes() throws {
        // Qwen/Qwen3.8-Flash-Next config.json; `layer_types` repeats 3 linear + 1 full.
        let rawLayerTypes: [String] = Array(
            Array(
                repeating: [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                ], count: 12
            ).joined())
        let expectedLayerTypes = rawLayerTypes.map {
            $0 == "full_attention" ? "qwen_sparse_attention" : $0
        }
        let layerTypesJSON = rawLayerTypes.map { "\"\($0)\"" }.joined(separator: ",")
        let json = """
            {
              "architectures": ["Qwen4ExpForConditionalGeneration"],
              "image_token_id": 248056, "language_model_only": false,
              "model_type": "qwen4_exp", "tie_word_embeddings": false,
              "video_token_id": 248057, "vision_end_token_id": 248054,
              "vision_start_token_id": 248053,
              "vision_config": {"depth": 27, "hidden_size": 1152, "model_type": "qwen4_exp"},
              "text_config": {
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 248044,
                "dtype": "bfloat16", "eos_token_id": 248044, "full_attention_interval": 4,
                "hc_count": 4, "hc_lowrank": 320, "head_dim": 256, "heads_per_ngram": 8,
                "hidden_act": "silu", "hidden_size": 2560, "indexer_budget": 2048,
                "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
                "indexer_n_heads": 4, "initializer_range": 0.02,
                "layer_types": [\(layerTypesJSON)],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 128,
                "mamba_ssm_dtype": "float32", "max_position_embeddings": 262144,
                "model_type": "qwen4_exp_text", "moe_intermediate_size": 640,
                "mtp": {
                  "hybrid": true, "layer_types": ["full_attention"],
                  "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
                  "rope_theta": 10000000
                },
                "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
                "ngram_size": 3, "ngram_vocab_size_base": 20000000, "num_attention_heads": 24,
                "num_experts": 512, "num_experts_per_tok": 10, "num_hidden_layers": 48,
                "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                "output_router_logits": false, "pad_token_id": null,
                "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2560, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
                "rope_parameters": {
                  "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                  "rope_type": "default"
                },
                "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 640,
                "split_ngram_parts": 128, "tie_word_embeddings": false, "use_cache": true,
                "vocab_size": 248320
              }
            }
            """
        let configuration = try JSONDecoder.json5().decode(
            Qwen4ExpConfiguration.self, from: Data(json.utf8))
        try configuration.validateModelConfiguration()
        let text = configuration.textConfig
        XCTAssertEqual(text.layerTypes, expectedLayerTypes)
        XCTAssertEqual(text.eosTokenId, [248044])
        XCTAssertEqual(text.ropeTheta, 10_000_000)
        XCTAssertEqual(text.partialRotaryFactor, 0.25)
        XCTAssertEqual(text.outputGateType, "sigmoid")
        XCTAssertEqual(text.pleLayerIds, [2])
    }

    func testConfigurationRejectsLayoutsThePortCannotRun() throws {
        let invalid: [(String, (inout [String: Any]) -> Void)] = [
            ("PLE on an attention layer", { $0["ple_layer_ids"] = [4] }),
            ("two indexer key heads", { $0["indexer_kv_heads"] = 2 }),
            ("no attention layer", { $0["full_attention_interval"] = 8 }),
            ("indexer budget below one block", { $0["indexer_budget"] = 2 }),
            ("PLE width not divisible by heads", { $0["ple_embed_dim"] = 130 }),
        ]
        for (label, edit) in invalid {
            XCTAssertThrowsError(try configuration(edit), label)
        }
    }

    // MARK: - Python reference

    func testLogitsMatchPythonReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let tokens = referenceTokens
            let full = try forwardRows(model, tokens)
            try assertMatchesReference(full, "full forward")

            let prefill = Qwen4ExpReferenceValues.prefill
            let cachedRows = try (0 ..< tokens.dim(0)).map { row -> MLXArray in
                let rowTokens = tokens[row ..< (row + 1)]
                let state = try makeCBv2RowState(model)
                var steps = [try cbv2Step(model, rowTokens[0..., ..<prefill], state: state)]
                for i in prefill ..< rowTokens.dim(1) {
                    steps.append(
                        try cbv2Step(model, rowTokens[0..., i ..< (i + 1)], state: state))
                }
                return concatenated(steps, axis: 1)
            }
            let prefillAndDecode = concatenated(cachedRows, axis: 0)
            try assertMatchesReference(prefillAndDecode, "prefill and decode")
            assertClose(
                prefillAndDecode, full, atol: 1e-4,
                reducedAtol: Double(MatmulPrecision.splitTolerance))
        }
    }

    func testNGramConstantsMatchReferenceAndAreDroppedBySanitize() throws {
        let cfg = try configuration { $0["split_ngram_parts"] = 4 }
        let model = Qwen4ExpModel(cfg, mmapPLE: false)
        XCTAssertEqual(Qwen4ExpReferenceValues.ngramConstants.count, 6)
        for pleIndex in [0, 1] {
            let tables = Qwen4ExpNGramTables(cfg.textConfig, pleIndex: pleIndex)
            let base = "model.layers.\(pleIndex).ple.ple_embedding."
            XCTAssertEqual(
                tables.multipliers,
                Qwen4ExpReferenceValues.ngramConstants[base + "layer_multipliers"])
            XCTAssertEqual(
                tables.headOffsets.map(Int64.init),
                Qwen4ExpReferenceValues.ngramConstants[base + "ngram_heads_offsets"])
            XCTAssertEqual(
                tables.headVocabSizes.map(Int64.init),
                Qwen4ExpReferenceValues.ngramConstants[base + "ngram_heads_vocab_sizes"])
        }
        for (key, values) in Qwen4ExpReferenceValues.ngramConstants {
            for prefix in ["model.", "model.language_model.", "language_model.model."] {
                let name = prefix + key.dropFirst("model.".count)
                let sanitized = model.sanitize(weights: [name: MLXArray(values)])
                XCTAssertNil(sanitized[name], name)
            }
        }
    }

    // MARK: - Checkpoint layouts

    func testSanitizeLoadsQuantizedAndTransformersLayouts() throws {
        let model = try referenceModel()
        quantize(model: model, groupSize: 32, bits: 4) { _, module in
            guard module is Quantizable,
                let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })
            else { return false }
            return weight.1.dim(-1) % 32 == 0
        }
        let weights = flattened(model)
        XCTAssertNotNil(
            weights["language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.scales"]
        )
        assertSame(model.sanitize(weights: weights), weights, "already sanitized")

        let row = referenceTokens[0 ..< 1]
        let logits = model(row, cache: model.newCache(parameters: nil))
        XCTAssertTrue(all(isFinite(logits)).item(Bool.self))

        // HF `model.language_model.*` prefix + torch conv1d + MTP/vision keys dropped.
        let unquantized = try referenceModel()
        let denseWeights = flattened(unquantized)
        var hfCheckpoint: [String: MLXArray] = [
            "mtp.fc.weight": MLXArray.zeros([2]),
            "vision_tower.patch_embed.proj.weight": MLXArray.zeros([2]),
        ]
        for (name, var value) in denseWeights {
            let key =
                name.hasPrefix("language_model.model.")
                ? "model.language_model." + name.dropFirst("language_model.model.".count)
                : name
            if key.hasSuffix("conv1d.weight") {
                value = value.transposed(0, 2, 1)
            }
            hfCheckpoint[key] = value
        }
        assertSame(unquantized.sanitize(weights: hfCheckpoint), denseWeights, "transformers")
    }

    // MARK: - Caches & Consistency

    func testCachePerLayerTypeAndQuantizedKV() throws {
        let model = try referenceModel()
        var cache = model.newCache(parameters: nil)
        // 4 decoder layers (3 MambaCache + 1 KVCacheSimple) + 2 PLE ArraysCaches.
        XCTAssertEqual(cache.count, 6)
        XCTAssertEqual(cache.prefix(3).map { $0 is MambaCache }, [true, true, true])
        XCTAssertTrue(cache[3] is KVCacheSimple)
        XCTAssertEqual(cache.suffix(2).map { $0 is ArraysCache }, [true, true])

        let row = referenceTokens[0 ..< 1]
        _ = model(row[0..., ..<15], cache: cache)
        eval(cache)
        XCTAssertEqual(cache[3].offset, 15)

        maybeQuantizeKVCache(cache: &cache, kvBits: 8, kvGroupSize: 32, quantizedKVStart: 0)
        XCTAssertTrue(cache[3] is QuantizedKVCache)
        let next = model(row[0..., 15 ..< 16], cache: cache)
        eval(next)
        XCTAssertEqual(cache[3].offset, 16)
        XCTAssertTrue(all(isFinite(next)).item(Bool.self))
    }

    func testPromptCacheRoundTrip() throws {
        let model = try referenceModel()
        let row = referenceTokens[0 ..< 1]
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-exp-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let fresh = directory.appendingPathComponent("fresh.safetensors")
        try savePromptCache(url: fresh, cache: model.newCache(parameters: nil))
        let (restoredFresh, _) = try loadPromptCache(url: fresh)
        XCTAssertEqual(restoredFresh.map(\.offset), [0, 0, 0, 0, 0, 0])

        let cache = model.newCache(parameters: nil)
        _ = model(row[0..., ..<15], cache: cache)
        let url = directory.appendingPathComponent("warm.safetensors")
        try savePromptCache(url: url, cache: cache)
        let (restored, _) = try loadPromptCache(url: url)

        let next = row[0..., 15 ..< 16]
        let expected = model(next, cache: cache)
        let actual = model(next, cache: restored)
        assertClose(
            actual, expected, atol: 1e-4,
            reducedAtol: Double(MatmulPrecision.splitTolerance))
    }

    func testChunkedPrefillMatchesOneShot() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let row = referenceTokens[0 ..< 1]
            let full = model(row, cache: nil)

            let cache = model.newCache(parameters: nil)
            var chunks: [MLXArray] = []
            var start = 0
            for size in [3, 5, 9, 1, 4] {
                chunks.append(model(row[0..., start ..< (start + size)], cache: cache))
                start += size
            }
            XCTAssertEqual(start, row.dim(1))
            assertClose(
                concatenated(chunks, axis: 1), full, atol: 1e-4,
                reducedAtol: Double(MatmulPrecision.splitTolerance))
        }
    }
}
