import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Reference files come from upstream mlx-vlm. Set MISTRAL5_FIXTURES to their directory.
@Suite(.serialized)
struct Mistral5WeightsTests {
    static let fixtures = URL(
        fileURLWithPath: ProcessInfo.processInfo.environment["MISTRAL5_FIXTURES"]
            ?? "/Volumes/ML-FT/mistral5-oracle/fixtures")
    static let available = FileManager.default.fileExists(atPath: fixtures.path)

    @Test(
        .enabled(if: available),
        arguments: ["f32_dense", "f32_sparse", "bf16_dense", "bf16_sparse"])
    func publishedLayoutMatchesReference(name: String) throws {
        let directory = Self.fixtures.appendingPathComponent(name)
        let configuration = try Mistral5TextConfiguration.fromConsolidated(
            paramsData: Data(contentsOf: directory.appendingPathComponent("params.json")))
        let raw = try loadArrays(
            url: directory.appendingPathComponent("consolidated.safetensors"))
        let expected = try loadArrays(
            url: directory.appendingPathComponent("mlx_names.safetensors"))
        let actual = try Mistral5Weights.sanitize(raw, configuration: configuration)

        #expect(Set(actual.keys) == Set(expected.keys))
        for (key, value) in expected {
            let loaded = try #require(actual[key])
            #expect(loaded.dtype == value.dtype, "\(key)")
            #expect(loaded.shape == value.shape, "\(key)")
            #expect(arrayEqual(loaded, value).item(Bool.self), "\(key)")
        }
        // Names that are already converted pass through unchanged.
        let again = try Mistral5Weights.sanitize(actual, configuration: configuration)
        #expect(Set(again.keys) == Set(expected.keys))
    }

    @Test(.enabled(if: available), arguments: ["f32_dense", "f32_sparse"])
    func publishedWeightsGiveReferenceLogits(name: String) throws {
        let directory = Self.fixtures.appendingPathComponent(name)
        let model = Mistral5TextModel(
            try .fromConsolidated(
                paramsData: Data(contentsOf: directory.appendingPathComponent("params.json"))))
        try model.packExperts()
        let weights = try model.sanitize(
            weights: loadArrays(url: directory.appendingPathComponent("consolidated.safetensors")))
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)

        let expected = try loadArrays(
            url: directory.appendingPathComponent("expected.safetensors"))
        let ids = try #require(expected["n45.ids"])[0..., ..<45]
        let logits = try #require(expected["n45.logits"])
        #expect(allClose(model(ids, cache: nil), logits, rtol: 0, atol: 2e-5).item(Bool.self))
    }

    @Test(.enabled(if: available))
    func missingExpertIsNamed() throws {
        let directory = Self.fixtures.appendingPathComponent("f32_dense")
        let configuration = try Mistral5TextConfiguration.fromConsolidated(
            paramsData: Data(contentsOf: directory.appendingPathComponent("params.json")))
        var raw = try loadArrays(
            url: directory.appendingPathComponent("consolidated.safetensors"))
        raw["layers.3.experts.2.w1.weight"] = nil
        #expect(throws: Mistral5WeightError.missing("layers.3.experts.2.w1.weight")) {
            try Mistral5Weights.sanitize(raw, configuration: configuration)
        }
    }

    @Test func packedBankMatchesDenseExperts() throws {
        MLXRandom.seed(7)
        let dense = MLXRandom.normal([4, 64, 128]) * 0.1
        let (words, scales, _) = MLX.quantized(dense, groupSize: 32, bits: 4, mode: .mxfp4)
        let bank = try QuantizedSwitchLinear(
            mxfp4InputDims: 128, outputDims: 64, numExperts: 4, weight: words, scales: scales)
        let unpacked = MLX.dequantized(
            words, scales: scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)
        let x = MLXRandom.normal([1, 5, 1, 1, 128])
        let ids = MLXArray([0, 3, 1, 2, 2, 0, 3, 1, 0, 1] as [UInt32], [1, 5, 2])
        let expected = MLX.gatherMM(x, unpacked.swappedAxes(-1, -2), rhsIndices: ids)
        #expect(allClose(bank(x, ids), expected, atol: 1e-5).item(Bool.self))

        // The placeholder has the packed geometry and takes a strict update.
        let empty = try QuantizedSwitchLinear(
            mxfp4InputDims: 128, outputDims: 64, numExperts: 4)
        try empty.update(
            parameters: ModuleParameters.unflattened(["weight": words, "scales": scales]),
            verify: [.all])
        #expect(arrayEqual(empty(x, ids), bank(x, ids)).item(Bool.self))
        #expect(throws: QuantizedSwitchLinear.LoadError.invalidScales) {
            try QuantizedSwitchLinear(
                mxfp4InputDims: 128, outputDims: 64, numExperts: 4,
                weight: words, scales: scales.asType(.float32))
        }
        #expect(throws: QuantizedSwitchLinear.LoadError.nonDivisibleInput) {
            try QuantizedSwitchLinear(mxfp4InputDims: 48, outputDims: 64, numExperts: 4)
        }
    }
}
