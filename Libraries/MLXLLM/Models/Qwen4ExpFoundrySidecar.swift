// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// Qwen4ExpFoundrySidecar.swift
//
// Frozen Layout Contract `P-FUSE` (`libraxis.foundry.v1`):
// Optional pre-fused checkpoint manifest (`lbrx_foundry.json` next to
// `config.json`, or `config.json["lbrx_prefused"]`).
//
// When absent, Qwen4Exp retains 100% existing HF / oQ4e loader behavior.
// When present, schema, flags, and tensor geometries are validated fail-closed
// (never silently dropping or double-fusing tensors).

import Foundation
import MLX
import MLXLMCommon

public enum Qwen4ExpFoundrySidecarError: Error, LocalizedError, Equatable, Sendable {
    case invalidManifest(String)
    case unsupportedSchema(String)
    case unsupportedPrefusion(feature: String, detail: String)
    case conflictingLayout(layerPrefix: String, detail: String)
    case invalidTensorGeometry(key: String, expected: String, actual: String)
    case invalidFRSpecVocab(String)

    public var errorDescription: String? {
        switch self {
        case .invalidManifest(let detail):
            return "Invalid lbrx_foundry.json / lbrx_prefused manifest: \(detail)."
        case .unsupportedSchema(let schema):
            return "Unsupported foundry layout schema '\(schema)' (expected '\(Qwen4ExpFoundrySidecar.supportedSchema)')."
        case .unsupportedPrefusion(let feature, let detail):
            return "Unsupported W1 foundry prefusion '\(feature)': \(detail)."
        case .conflictingLayout(let layerPrefix, let detail):
            return "Conflicting pre-fused and split tensors at '\(layerPrefix)': \(detail)."
        case .invalidTensorGeometry(let key, let expected, let actual):
            return "Invalid pre-fused tensor geometry for '\(key)': expected \(expected), got \(actual)."
        case .invalidFRSpecVocab(let detail):
            return "Invalid FR-Spec vocabulary sidecar: \(detail)."
        }
    }
}

/// Decoded `libraxis.foundry.v1` layout sidecar (`lbrx_foundry.json` or
/// `config.json["lbrx_prefused"]`).
public struct Qwen4ExpFoundrySidecar: Codable, Equatable, Sendable {
    public static let supportedSchema = "libraxis.foundry.v1"
    public static let manifestFilename = "lbrx_foundry.json"
    public static let defaultFRSpecFilename = "mtp_frspec_ids.safetensors"

    public var schema: String
    public var moeGateUp: Bool
    public var gdnInProj: Bool
    public var qsaQKVIndexer: Bool
    public var mtpFC: Bool
    public var pleDedupSidecar: Bool
    public var frspecVocabFile: String?

    enum CodingKeys: String, CodingKey {
        case schema
        case prefused
        case moeGateUp = "moe_gate_up"
        case gdnInProj = "gdn_in_proj"
        case qsaQKVIndexer = "qsa_qkv_indexer"
        case mtpFC = "mtp_fc"
        case pleDedupSidecar = "ple_dedup_sidecar"
        case frspecVocabFile = "frspec_vocab_file"
    }

    private struct PrefusedFlags: Decodable {
        var moeGateUp: Bool?
        var gdnInProj: Bool?
        var qsaQKVIndexer: Bool?
        var mtpFC: Bool?
        var pleDedupSidecar: Bool?
        var frspecVocabFile: String?

        enum CodingKeys: String, CodingKey {
            case moeGateUp = "moe_gate_up"
            case gdnInProj = "gdn_in_proj"
            case qsaQKVIndexer = "qsa_qkv_indexer"
            case mtpFC = "mtp_fc"
            case pleDedupSidecar = "ple_dedup_sidecar"
            case frspecVocabFile = "frspec_vocab_file"
        }
    }

    public init(
        schema: String = Qwen4ExpFoundrySidecar.supportedSchema,
        moeGateUp: Bool = false,
        gdnInProj: Bool = false,
        qsaQKVIndexer: Bool = false,
        mtpFC: Bool = false,
        pleDedupSidecar: Bool = false,
        frspecVocabFile: String? = nil
    ) {
        self.schema = schema
        self.moeGateUp = moeGateUp
        self.gdnInProj = gdnInProj
        self.qsaQKVIndexer = qsaQKVIndexer
        self.mtpFC = mtpFC
        self.pleDedupSidecar = pleDedupSidecar
        self.frspecVocabFile = frspecVocabFile
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        schema = try container.decodeIfPresent(String.self, forKey: .schema) ?? Self.supportedSchema
        let nested = try container.decodeIfPresent(PrefusedFlags.self, forKey: .prefused)
        moeGateUp =
            try nested?.moeGateUp
            ?? container.decodeIfPresent(Bool.self, forKey: .moeGateUp)
            ?? false
        gdnInProj =
            try nested?.gdnInProj
            ?? container.decodeIfPresent(Bool.self, forKey: .gdnInProj)
            ?? false
        qsaQKVIndexer =
            try nested?.qsaQKVIndexer
            ?? container.decodeIfPresent(Bool.self, forKey: .qsaQKVIndexer)
            ?? false
        mtpFC =
            try nested?.mtpFC
            ?? container.decodeIfPresent(Bool.self, forKey: .mtpFC)
            ?? false
        pleDedupSidecar =
            try nested?.pleDedupSidecar
            ?? container.decodeIfPresent(Bool.self, forKey: .pleDedupSidecar)
            ?? false
        frspecVocabFile =
            try nested?.frspecVocabFile
            ?? container.decodeIfPresent(String.self, forKey: .frspecVocabFile)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schema, forKey: .schema)
        try container.encode(moeGateUp, forKey: .moeGateUp)
        try container.encode(gdnInProj, forKey: .gdnInProj)
        try container.encode(qsaQKVIndexer, forKey: .qsaQKVIndexer)
        try container.encode(mtpFC, forKey: .mtpFC)
        try container.encode(pleDedupSidecar, forKey: .pleDedupSidecar)
        try container.encodeIfPresent(frspecVocabFile, forKey: .frspecVocabFile)
    }

    private func matchesFlags(_ other: Qwen4ExpFoundrySidecar) -> Bool {
        moeGateUp == other.moeGateUp
            && gdnInProj == other.gdnInProj
            && qsaQKVIndexer == other.qsaQKVIndexer
            && mtpFC == other.mtpFC
            && pleDedupSidecar == other.pleDedupSidecar
            && frspecVocabFile == other.frspecVocabFile
    }

    public func validate() throws {
        guard schema == Self.supportedSchema else {
            throw Qwen4ExpFoundrySidecarError.unsupportedSchema(schema)
        }
        if mtpFC {
            throw Qwen4ExpFoundrySidecarError.unsupportedPrefusion(
                feature: "mtp_fc",
                detail: "fc_embedding and fc_hidden consume distinct normalized inputs and remain split in W1")
        }
        if pleDedupSidecar {
            throw Qwen4ExpFoundrySidecarError.unsupportedPrefusion(
                feature: "ple_dedup_sidecar",
                detail: "PLE deduplication sidecar is reserved false in W1")
        }
        if let file = frspecVocabFile {
            let trimmed = file.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty,
                trimmed == URL(fileURLWithPath: trimmed).lastPathComponent,
                trimmed.hasSuffix(".safetensors")
            else {
                throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                    "unsafe or invalid frspec_vocab_file '\(file)'")
            }
        }
    }

    /// Load optional `lbrx_foundry.json` next to `config.json` and/or
    /// `config.json["lbrx_prefused"]`. Throws fail-closed if both exist and disagree.
    /// Returns `nil` when neither is present.
    public static func load(from directory: URL) throws -> Qwen4ExpFoundrySidecar? {
        let sidecarURL = directory.appendingPathComponent(manifestFilename)
        let fileManifest: Qwen4ExpFoundrySidecar?
        if FileManager.default.fileExists(atPath: sidecarURL.path) {
            let data: Data
            do {
                data = try Data(contentsOf: sidecarURL)
            } catch {
                throw Qwen4ExpFoundrySidecarError.invalidManifest(String(describing: error))
            }
            let manifest: Qwen4ExpFoundrySidecar
            do {
                manifest = try JSONDecoder().decode(Qwen4ExpFoundrySidecar.self, from: data)
            } catch {
                throw Qwen4ExpFoundrySidecarError.invalidManifest(String(describing: error))
            }
            try manifest.validate()
            fileManifest = manifest
        } else {
            fileManifest = nil
        }

        let configURL = directory.appendingPathComponent("config.json")
        let embeddedManifest: Qwen4ExpFoundrySidecar?
        if FileManager.default.fileExists(atPath: configURL.path),
            let configData = try? Data(contentsOf: configURL),
            let root = try? JSONSerialization.jsonObject(with: configData) as? [String: Any],
            let rawPrefused = root["lbrx_prefused"], !(rawPrefused is NSNull)
        {
            guard let prefusedObj = rawPrefused as? [String: Any] else {
                throw Qwen4ExpFoundrySidecarError.invalidManifest(
                    "config.json[\"lbrx_prefused\"] must be a JSON object")
            }
            let manifestData = try JSONSerialization.data(withJSONObject: prefusedObj)
            let manifest = try JSONDecoder().decode(Qwen4ExpFoundrySidecar.self, from: manifestData)
            try manifest.validate()
            embeddedManifest = manifest
        } else {
            embeddedManifest = nil
        }

        if let fileManifest, let embeddedManifest {
            guard fileManifest.matchesFlags(embeddedManifest) else {
                throw Qwen4ExpFoundrySidecarError.invalidManifest(
                    "lbrx_foundry.json prefused flags disagree with config.json[\"lbrx_prefused\"]")
            }
            return fileManifest
        }
        return fileManifest ?? embeddedManifest
    }

    /// Load optional `mtp_frspec_ids.safetensors` (`"ids"` or `"frspec_token_ids"`
    /// alias) and validate unique in-range token IDs `[0, vocabSize)`.
    /// Returns `nil` when absent (falling back cleanly to full/compact head).
    /// Throws when explicitly declared or present on disk with corrupt/out-of-range IDs.
    public static func loadFRSpecVocabIDs(
        from directory: URL,
        sidecar: Qwen4ExpFoundrySidecar?,
        vocabSize: Int
    ) throws -> MLXArray? {
        let explicitFile = sidecar?.frspecVocabFile
        let filename = explicitFile ?? defaultFRSpecFilename
        let fileURL = directory.appendingPathComponent(filename)
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            return nil
        }

        let arrays: [String: MLXArray]
        do {
            let loaded = try loadArraysAndMetadata(url: fileURL)
            arrays = loaded.0
        } catch {
            throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                "failed to read \(filename): \(error)")
        }

        let rawTensor: MLXArray
        if let ids = arrays["ids"] {
            rawTensor = ids
        } else if let alias = arrays["frspec_token_ids"] {
            rawTensor = alias
        } else {
            throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                "\(filename) must contain an 'ids' or 'frspec_token_ids' tensor")
        }

        guard rawTensor.ndim == 1 else {
            throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                "FR-Spec ids tensor must be rank-1, got shape \(rawTensor.shape)")
        }
        let count = rawTensor.dim(0)
        guard count > 0, count < vocabSize else {
            throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                "FR-Spec id count \(count) must be within 1 ..< \(vocabSize)")
        }
        guard rawTensor.dtype == .int32 || rawTensor.dtype == .int64 || rawTensor.dtype == .uint32
        else {
            throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                "FR-Spec ids tensor must have integer dtype, got \(rawTensor.dtype)")
        }

        let ids32 = rawTensor.dtype == .int32 ? rawTensor : rawTensor.asType(.int32)
        eval(ids32)
        let host = ids32.asArray(Int32.self)
        var seen = Set<Int32>()
        seen.reserveCapacity(host.count)
        let upper = Int32(clamping: vocabSize)
        for token in host {
            guard token >= 0, token < upper else {
                throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                    "FR-Spec token id \(token) is outside [0, \(vocabSize))")
            }
            guard seen.insert(token).inserted else {
                throw Qwen4ExpFoundrySidecarError.invalidFRSpecVocab(
                    "FR-Spec vocabulary contains duplicate token id \(token)")
            }
        }
        return ids32
    }

    // MARK: - Pre-Fused Checkpoint Validation & Zero-Copy Slicing

    /// Validate and adopt pre-fused tensors into `weights` and propagate
    /// per-layer quantization policies to sliced child paths.
    public func apply(
        weights: [String: MLXArray],
        perLayerQuantization: inout BaseConfiguration.PerLayerQuantization?,
        configuration: Qwen4ExpTextConfiguration
    ) throws -> [String: MLXArray] {
        try validate()
        var result = weights

        if moeGateUp {
            try validateAndAdoptMoEGateUp(
                weights: &result,
                perLayerQuantization: &perLayerQuantization,
                configuration: configuration)
        }
        if gdnInProj {
            try slicePreFusedGDNInProj(
                weights: &result,
                perLayerQuantization: &perLayerQuantization,
                configuration: configuration)
        }
        if qsaQKVIndexer {
            try slicePreFusedQSAQKVIndexer(
                weights: &result,
                perLayerQuantization: &perLayerQuantization,
                configuration: configuration)
        }
        return result
    }

    /// Quantization path aliases bridging pre-fused manifest keys onto split
    /// module paths so `applyCheckpoint` resolves quantization policies cleanly.
    public static func quantizationPathAliases(for path: String) -> [String] {
        var aliases: [String] = []
        func appendCandidates(for name: String) {
            for candidate in namespaceCandidates(for: name)
            where candidate != path && !aliases.contains(candidate) {
                aliases.append(candidate)
            }
        }

        let gdnSuffixes = [
            ".linear_attn.in_proj_qkv",
            ".linear_attn.in_proj_z",
            ".linear_attn.in_proj_b",
            ".linear_attn.in_proj_a",
        ]
        for suffix in gdnSuffixes where path.hasSuffix(suffix) {
            let prefix = String(path.dropLast(suffix.count))
            appendCandidates(for: "\(prefix).linear_attn.in_proj_qkvzba")
        }

        let qsaSuffixes = [
            ".self_attn.q_proj",
            ".self_attn.k_proj",
            ".self_attn.v_proj",
            ".self_attn.indexer.index_qk_proj",
        ]
        for suffix in qsaSuffixes where path.hasSuffix(suffix) {
            let prefix = String(path.dropLast(suffix.count))
            appendCandidates(for: "\(prefix).self_attn.qkv_index_proj")
            appendCandidates(for: "\(prefix).self_attn.qkv_index_qk_proj")
        }

        let sharedSuffixes = [
            ".mlp.shared_expert.gate_proj",
            ".mlp.shared_expert.up_proj",
        ]
        for suffix in sharedSuffixes where path.hasSuffix(suffix) {
            let prefix = String(path.dropLast(suffix.count))
            appendCandidates(for: "\(prefix).mlp.shared_expert.gate_up_proj")
        }
        return aliases
    }

    private func validateAndAdoptMoEGateUp(
        weights: inout [String: MLXArray],
        perLayerQuantization: inout BaseConfiguration.PerLayerQuantization?,
        configuration: Qwen4ExpTextConfiguration
    ) throws {
        // 1. Routed switch_mlp.gate_up_proj: [E, 2*I, in] (axis=1).
        let expectedExperts = configuration.numExperts
        let expectedRoutedRows = 2 * configuration.moeIntermediateSize
        let switchMarker = ".mlp.switch_mlp.gate_up_proj."
        var switchPrefixes = Set<String>()
        for key in weights.keys where key.contains(switchMarker) {
            if let range = key.range(of: switchMarker) {
                switchPrefixes.insert(String(key[..<range.lowerBound]))
            }
        }
        for prefix in switchPrefixes.sorted() {
            let base = "\(prefix).mlp.switch_mlp."
            if hasAnyKey(in: weights, prefix: "\(base)gate_proj.")
                || hasAnyKey(in: weights, prefix: "\(base)up_proj.")
            {
                throw Qwen4ExpFoundrySidecarError.conflictingLayout(
                    layerPrefix: "\(prefix).mlp.switch_mlp",
                    detail: "both gate_up_proj and split gate_proj/up_proj are present")
            }
            for suffix in tensorSuffixes(in: weights, base: "\(base)gate_up_proj.") {
                let key = "\(base)gate_up_proj.\(suffix)"
                guard let tensor = weights[key] else { continue }
                if suffix == "bias" {
                    guard tensor.ndim == 2,
                        tensor.dim(0) == expectedExperts,
                        tensor.dim(1) == expectedRoutedRows
                    else {
                        throw Qwen4ExpFoundrySidecarError.invalidTensorGeometry(
                            key: key,
                            expected: "[\(expectedExperts), \(expectedRoutedRows)]",
                            actual: "\(tensor.shape)")
                    }
                } else {
                    guard tensor.ndim == 3,
                        tensor.dim(0) == expectedExperts,
                        tensor.dim(1) == expectedRoutedRows
                    else {
                        throw Qwen4ExpFoundrySidecarError.invalidTensorGeometry(
                            key: key,
                            expected: "[\(expectedExperts), \(expectedRoutedRows), *]",
                            actual: "\(tensor.shape)")
                    }
                }
            }
        }

        // 2. Shared expert gate_up_proj: [2*sharedI, in] (axis=0) -> zero-copy slice to gate_proj & up_proj.
        let sharedI = configuration.sharedExpertIntermediateSize
        let expectedSharedRows = 2 * sharedI
        let sharedMarker = ".mlp.shared_expert.gate_up_proj."
        var sharedPrefixes = Set<String>()
        for key in weights.keys where key.contains(sharedMarker) {
            if let range = key.range(of: sharedMarker) {
                sharedPrefixes.insert(String(key[..<range.lowerBound]))
            }
        }
        for prefix in sharedPrefixes.sorted() {
            let base = "\(prefix).mlp.shared_expert."
            let fusedPath = "\(base)gate_up_proj"
            if hasAnyKey(in: weights, prefix: "\(base)gate_proj.")
                || hasAnyKey(in: weights, prefix: "\(base)up_proj.")
            {
                throw Qwen4ExpFoundrySidecarError.conflictingLayout(
                    layerPrefix: "\(prefix).mlp.shared_expert",
                    detail: "both gate_up_proj and split gate_proj/up_proj are present")
            }
            let suffixes = tensorSuffixes(in: weights, base: "\(fusedPath).")
            for suffix in suffixes {
                let key = "\(fusedPath).\(suffix)"
                guard let tensor = weights.removeValue(forKey: key) else { continue }
                try validateAxisZero(
                    tensor, key: key, expectedRows: expectedSharedRows,
                    allowRankOne: suffix == "bias")
                weights["\(base)gate_proj.\(suffix)"] = sliceAxisZero(tensor, 0 ..< sharedI)
                weights["\(base)up_proj.\(suffix)"] = sliceAxisZero(
                    tensor, sharedI ..< expectedSharedRows)
            }
            propagateQuantization(
                from: fusedPath,
                to: ["\(base)gate_proj", "\(base)up_proj"],
                in: &perLayerQuantization)
        }
    }

    private func slicePreFusedGDNInProj(
        weights: inout [String: MLXArray],
        perLayerQuantization: inout BaseConfiguration.PerLayerQuantization?,
        configuration: Qwen4ExpTextConfiguration
    ) throws {
        let keyDim = configuration.linearNumKeyHeads * configuration.linearKeyHeadDim
        let valueDim = configuration.linearNumValueHeads * configuration.linearValueHeadDim
        let qkvRows = 2 * keyDim + valueDim
        let zRows = valueDim
        let bRows = configuration.linearNumValueHeads
        let aRows = configuration.linearNumValueHeads
        let totalRows = qkvRows + zRows + bRows + aRows

        let marker = ".linear_attn.in_proj_qkvzba."
        var prefixes = Set<String>()
        for key in weights.keys where key.contains(marker) {
            if let range = key.range(of: marker) {
                prefixes.insert(String(key[..<range.lowerBound]))
            }
        }
        for prefix in prefixes.sorted() {
            let base = "\(prefix).linear_attn."
            let fusedPath = "\(base)in_proj_qkvzba"
            let splitTargets = [
                "\(base)in_proj_qkv",
                "\(base)in_proj_z",
                "\(base)in_proj_b",
                "\(base)in_proj_a",
            ]
            for target in splitTargets where hasAnyKey(in: weights, prefix: "\(target).") {
                throw Qwen4ExpFoundrySidecarError.conflictingLayout(
                    layerPrefix: "\(prefix).linear_attn",
                    detail: "both in_proj_qkvzba and split \(target) are present")
            }
            let ranges = [
                0 ..< qkvRows,
                qkvRows ..< (qkvRows + zRows),
                (qkvRows + zRows) ..< (qkvRows + zRows + bRows),
                (qkvRows + zRows + bRows) ..< totalRows,
            ]
            for suffix in tensorSuffixes(in: weights, base: "\(fusedPath).") {
                let key = "\(fusedPath).\(suffix)"
                guard let tensor = weights.removeValue(forKey: key) else { continue }
                try validateAxisZero(
                    tensor, key: key, expectedRows: totalRows, allowRankOne: suffix == "bias")
                for (target, range) in zip(splitTargets, ranges) {
                    weights["\(target).\(suffix)"] = sliceAxisZero(tensor, range)
                }
            }
            propagateQuantization(
                from: fusedPath, to: splitTargets, in: &perLayerQuantization)
        }
    }

    private func slicePreFusedQSAQKVIndexer(
        weights: inout [String: MLXArray],
        perLayerQuantization: inout BaseConfiguration.PerLayerQuantization?,
        configuration: Qwen4ExpTextConfiguration
    ) throws {
        let qRows = configuration.attentionHeads * configuration.headDim * 2
        let kRows = configuration.kvHeads * configuration.headDim
        let vRows = configuration.kvHeads * configuration.headDim
        let idxRows = (configuration.indexerNHeads + configuration.indexerKVHeads)
            * configuration.indexerHeadDim
        let totalRows = qRows + kRows + vRows + idxRows

        let primaryMarker = ".self_attn.qkv_index_proj."
        let aliasMarker = ".self_attn.qkv_index_qk_proj."
        var prefixes = Set<String>()
        for key in weights.keys {
            if let range = key.range(of: primaryMarker) {
                prefixes.insert(String(key[..<range.lowerBound]))
            } else if let range = key.range(of: aliasMarker) {
                prefixes.insert(String(key[..<range.lowerBound]))
            }
        }
        for prefix in prefixes.sorted() {
            let base = "\(prefix).self_attn."
            let primaryPath = "\(base)qkv_index_proj"
            let aliasPath = "\(base)qkv_index_qk_proj"
            let hasPrimary = hasAnyKey(in: weights, prefix: "\(primaryPath).")
            let hasAlias = hasAnyKey(in: weights, prefix: "\(aliasPath).")
            if hasPrimary && hasAlias {
                throw Qwen4ExpFoundrySidecarError.conflictingLayout(
                    layerPrefix: "\(prefix).self_attn",
                    detail: "both qkv_index_proj and qkv_index_qk_proj aliases are present")
            }
            let fusedPath = hasPrimary ? primaryPath : aliasPath
            let splitTargets = [
                "\(base)q_proj",
                "\(base)k_proj",
                "\(base)v_proj",
                "\(base)indexer.index_qk_proj",
            ]
            for target in splitTargets where hasAnyKey(in: weights, prefix: "\(target).") {
                throw Qwen4ExpFoundrySidecarError.conflictingLayout(
                    layerPrefix: "\(prefix).self_attn",
                    detail: "both \(fusedPath) and split \(target) are present")
            }
            let ranges = [
                0 ..< qRows,
                qRows ..< (qRows + kRows),
                (qRows + kRows) ..< (qRows + kRows + vRows),
                (qRows + kRows + vRows) ..< totalRows,
            ]
            for suffix in tensorSuffixes(in: weights, base: "\(fusedPath).") {
                let key = "\(fusedPath).\(suffix)"
                guard let tensor = weights.removeValue(forKey: key) else { continue }
                try validateAxisZero(
                    tensor, key: key, expectedRows: totalRows, allowRankOne: suffix == "bias")
                for (target, range) in zip(splitTargets, ranges) {
                    weights["\(target).\(suffix)"] = sliceAxisZero(tensor, range)
                }
            }
            propagateQuantization(
                from: fusedPath, to: splitTargets, in: &perLayerQuantization)
        }
    }

    private func hasAnyKey(in weights: [String: MLXArray], prefix: String) -> Bool {
        weights.keys.contains { $0.hasPrefix(prefix) }
    }

    private func tensorSuffixes(in weights: [String: MLXArray], base: String) -> [String] {
        weights.keys.compactMap { key in
            key.hasPrefix(base) ? String(key.dropFirst(base.count)) : nil
        }.sorted()
    }

    private func validateAxisZero(
        _ tensor: MLXArray, key: String, expectedRows: Int, allowRankOne: Bool
    ) throws {
        let validRank = tensor.ndim == 2 || (allowRankOne && tensor.ndim == 1)
        guard validRank, tensor.dim(0) == expectedRows else {
            let rankDesc = allowRankOne ? "[\(expectedRows)] or [\(expectedRows), *]" : "[\(expectedRows), *]"
            throw Qwen4ExpFoundrySidecarError.invalidTensorGeometry(
                key: key, expected: rankDesc, actual: "\(tensor.shape)")
        }
    }

    private func sliceAxisZero(_ tensor: MLXArray, _ range: Range<Int>) -> MLXArray {
        if tensor.ndim == 1 {
            return tensor[range]
        }
        return tensor[range, 0...]
    }

    private func propagateQuantization(
        from sourcePath: String,
        to targetPaths: [String],
        in perLayerQuantization: inout BaseConfiguration.PerLayerQuantization?
    ) {
        guard var table = perLayerQuantization else { return }
        let candidates = Self.namespaceCandidates(for: sourcePath)
        guard let option = candidates.compactMap({ table.perLayerQuantization[$0] }).first else {
            return
        }
        for target in targetPaths {
            if table.perLayerQuantization[target] == nil {
                table.perLayerQuantization[target] = option
            }
        }
        perLayerQuantization = table
    }

    private static func namespaceCandidates(for path: String) -> [String] {
        let prefixes = [
            "language_model.model.", "model.language_model.", "language_model.", "model.",
        ]
        var suffix = path
        for prefix in prefixes where path.hasPrefix(prefix) {
            suffix = String(path.dropFirst(prefix.count))
            break
        }
        var result = [path]
        for candidate in [
            "language_model.model." + suffix,
            "model.language_model." + suffix,
            "model." + suffix,
            "language_model." + suffix,
            suffix,
        ] where !result.contains(candidate) {
            result.append(candidate)
        }
        return result
    }
}
