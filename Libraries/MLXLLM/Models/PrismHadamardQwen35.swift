// Copyright © 2026 Eigen Labs.
import Foundation
import MLXLMCommon

/// Text factory for Prism's folded Qwen3.8-27B pack. Vision remains a VLM-factory concern.
public final class PrismHadamardQwen35TextModel: Qwen35Model, PrismHadamardLoading,
    CheckpointWeightLoadFiltering
{
    public let prismCheckpoint: PrismHadamardCheckpointConfiguration
    private let textConfiguration: Qwen35TextConfiguration

    public init(configurationData: Data) throws {
        prismCheckpoint = try JSONDecoder().decode(PrismHadamardCheckpointConfiguration.self, from: configurationData)
        let config = try JSONDecoder.json5().decode(Qwen35Configuration.self, from: configurationData)
        textConfiguration = config.textConfig
        super.init(config)
    }
    public override var cbv2Capabilities: CBv2ModelCapabilities {
        var value = super.cbv2Capabilities
        value.supportsMTP = false
        return value
    }
    public override var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        super.cbv2RecurrentStateSpec
    }
    public var checkpointWeightLoadFilter: CheckpointWeightLoadFilter {
        { !$0.hasPrefix("vision_tower.") }
    }
    public var skipWholeShardPrefetch: Bool { true }
}

/// Qwen3.5 text model loaded from a Hadamard-rotated ternary pack
/// (`model_type: prism_hadamard_qwen35`, `base_model_type: qwen3_5`).
///
/// The stock ``Qwen35Model`` with the manifest's modules replaced by rotated layers before the
/// weights load. `HadamardQuantizedCheckpointPolicy` prepares the checkpoint after
/// ``Qwen35Model`` has mapped its names.
public final class PrismHadamardQwen35Model: Qwen35Model {

    /// The pack's manifest, validated for the Qwen3.5 text class.
    public let checkpointPolicy: HadamardQuantizedCheckpointPolicy

    /// Builds the base model and substitutes the manifest modules.
    ///
    /// - Throws: `HadamardQuantizedCheckpointError` when the manifest is not one this loader
    ///   can honor or names a module the base model does not have.
    public init(_ configuration: Qwen35Configuration, manifest: HadamardQuantizedManifest)
        throws
    {
        checkpointPolicy = try HadamardQuantizedCheckpointPolicy(
            manifest: manifest, baseModelType: "qwen3_5", tensorNamespace: "mlx-vlm-qwen3_5",
            pathPrefix: "language_model.")
        super.init(configuration)
        try checkpointPolicy.substituteModules(in: self)
    }

    public override func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws
        -> ModelCheckpoint
    {
        try checkpointPolicy.prepare(super.prepareCheckpoint(checkpoint))
    }
}

/// Registry creator for `prism_hadamard_qwen35`: routes sidecar `hadamard.json` packs to the
/// fork's CBv2 `PrismHadamardQwen35TextModel` and inline-signs packs to `PrismHadamardQwen35Model`.
func createPrismHadamardQwen35Model(configuration data: Data) throws -> any LanguageModel {
    if let root = try? JSONSerialization.jsonObject(with: data, options: [.json5Allowed])
        as? [String: Any],
        root["hadamard_config"] != nil
    {
        return try PrismHadamardQwen35TextModel(configurationData: data)
    }
    let decoder = JSONDecoder.json5()
    let manifest = try decoder.decode(HadamardQuantizedManifest.self, from: data)
    let configuration = try decoder.decode(Qwen35Configuration.self, from: data)
    return try PrismHadamardQwen35Model(configuration, manifest: manifest)
}
