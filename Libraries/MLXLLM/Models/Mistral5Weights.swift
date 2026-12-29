import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Maps Mistral's published per-slot tensors to the module names of ``Mistral5TextModel``.
enum Mistral5Weights {
    /// The draft head and the vision tower, which the text model does not load.
    static let excludedNamespaces = [
        "mtp_layers", "mtp_linear", "mtp_norm", "mtp_norm_e", "mtp_norm_h",
        "vision_encoder", "patch_merger", "vision_language_adapter", "pre_mm_projector_norm",
    ]

    /// Feed-forward tensors stored without an `ffn.` prefix in the published file.
    private static let moePrefixes = [
        "gate.", "router_biases", "routed_expert_", "shared_experts.", "shortcut_moe_pre_norm.",
    ]

    static func sanitize(
        _ weights: [String: MLXArray], configuration: Mistral5TextConfiguration
    ) throws -> [String: MLXArray] {
        guard weights["tok_embeddings.weight"] != nil else { return weights }

        let excluded = CheckpointNameMapping(excludedNamespaces.map { .excludePrefix($0) })
        var weights = weights.filter { excluded.mapName($0.key) != nil }
        try applyScales(&weights)

        func take(_ name: String) throws -> MLXArray {
            guard let value = weights.removeValue(forKey: name) else {
                throw Mistral5WeightError.missing(name)
            }
            return value
        }

        var out = [String: MLXArray]()
        var blockOfSlot = [Int: String]()
        for (index, spec) in configuration.blocks.enumerated() {
            let block = "model.layers.\(index)."
            let slot = "layers.\(spec.slotIndex)."
            blockOfSlot[spec.slotIndex] = block
            if spec.ffn != nil { blockOfSlot[spec.slotIndex + 1] = block }

            if spec.mixer == "M" {
                out[block + "attention.qkv.weight"] = concatenated(
                    try ["q", "k", "v"].map { try take("\(slot)attention.w\($0).weight") })
                out[block + "attention.conv.weight"] =
                    concatenated(
                        try ["q", "k", "v"].map { try take("\(slot)attention.\($0)_conv1d.weight") }
                    )[.ellipsis, .newAxis]
            }
            if spec.ffn == "E" {
                // Routed experts are stored on the mixer slot, not on the feed-forward slot.
                for (source, target) in [("w1", "fc1"), ("w2", "fc2")] {
                    let names = (0 ..< configuration.moe.numExperts).map {
                        "\(slot)experts.\($0).\(source)."
                    }
                    // Two E2M1 values per byte already have MLX's little-endian order.
                    out["\(block)ffn.experts.\(target).weight"] = stacked(
                        try names.map { try take($0 + "weight").view(dtype: .uint32) })
                    out["\(block)ffn.experts.\(target).scales"] = stacked(
                        try names.map { try take($0 + "weight_scale") })
                }
            }
        }

        for (name, value) in weights {
            out[try moduleName(name, blockOfSlot: blockOfSlot)] = value
        }
        return out
    }

    /// Published FP8 matrices keep wide values and a block scale; round them as the model does.
    private static func applyScales(_ weights: inout [String: MLXArray]) throws {
        for name in Array(weights.keys) where name.hasSuffix(".qscale_weight") {
            let target = name.dropLast("qscale_weight".count) + "weight"
            guard let scale = weights.removeValue(forKey: name),
                let weight = weights[String(target)]
            else {
                throw Mistral5WeightError.missing(String(target))
            }
            weights[String(target)] = roundFP8(weight, scale: scale)
        }
    }

    private static func moduleName(_ name: String, blockOfSlot: [Int: String]) throws -> String {
        if name == "output.weight" { return "lm_head.weight" }
        if name == "tok_embeddings.weight" { return "model.embed_tokens.weight" }
        guard name.hasPrefix("layers.") else { return "model." + name }

        let parts = name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, let slot = Int(parts[1]), let block = blockOfSlot[slot] else {
            throw Mistral5WeightError.unexpected(name)
        }
        var rest = String(parts[2])
            .replacingOccurrences(of: ".reader.", with: ".")
            .replacingOccurrences(of: ".writer.discount.", with: ".")
            .replacingOccurrences(of: ".writer.", with: ".")
        if rest.hasPrefix("ffn.ffn.") {
            rest = String(rest.dropFirst("ffn.".count))
        } else if moePrefixes.contains(where: rest.hasPrefix) {
            rest = "ffn." + rest
        } else if rest.hasPrefix("attention.") {
            rest =
                rest
                .replacingOccurrences(of: "attention.decay.", with: "attention.")
                .replacingOccurrences(of: "attention.o_norm.weight", with: "attention.o_norm")
        }
        return block + rest
    }
}

enum Mistral5WeightError: Error, Equatable {
    case missing(String)
    case unexpected(String)
}

extension Mistral5TextModel {
    public var excludedCheckpointNamespaces: [String] { Mistral5Weights.excludedNamespaces }

    public func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
        try Mistral5Weights.sanitize(weights, configuration: configuration)
    }

    /// Replaces the routed experts with empty MXFP4 banks that a strict weight update fills.
    func packExperts() throws {
        for layer in model.layers {
            guard let moe = layer.ffn as? Mistral5ShortcutMoE else { continue }
            let experts = moe.experts
            experts.update(
                modules: ModuleChildren.unflattened([
                    (
                        "fc1",
                        try QuantizedSwitchLinear(
                            mxfp4InputDims: experts.expertLatentDim,
                            outputDims: experts.expertHiddenDim,
                            numExperts: experts.numExperts)
                    ),
                    (
                        "fc2",
                        try QuantizedSwitchLinear(
                            mxfp4InputDims: experts.expertHiddenDim / experts.parts,
                            outputDims: experts.expertLatentDim,
                            numExperts: experts.parts * experts.numExperts)
                    ),
                ]))
        }
    }
}
