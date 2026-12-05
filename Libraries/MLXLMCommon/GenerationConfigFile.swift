// Copyright © 2024 Apple Inc.

import Foundation

/// JSON wrapper for `generation_config.json` file.
///
/// This file can override values from `config.json`, particularly `eos_token_id`.
/// Following mlx-lm Python behavior, if `generation_config.json` exists and contains
/// `eos_token_id`, it takes precedence over the value in `config.json`.
///
/// It can also declare `suppress_tokens`: token IDs that must never be sampled
/// during generation (see `SuppressTokensLogitsProcessor` in Hugging Face
/// transformers). Model factories merge these into the model's
/// ``SuppressedTokensProviding/suppressedTokenIds``.
public struct GenerationConfigFile: Codable, Sendable {
    public var eosTokenIds: IntOrIntArray?
    public var stopStrings: Set<String>
    public var suppressTokens: IntOrIntArray?

    package struct SamplingDefaults: Sendable, Equatable {
        package var temperature: Float?
        package var topP: Float?
        package var topK: Int?
        package var repetitionPenalty: Float?
        package var presencePenalty: Float?
    }

    package var sampling = SamplingDefaults()

    enum CodingKeys: String, CodingKey {
        case eosTokenIds = "eos_token_id"
        case stopStrings = "stop_strings"
        case stop
        case suppressTokens = "suppress_tokens"
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case repetitionPenalty = "repetition_penalty"
        case presencePenalty = "presence_penalty"
    }

    public init(
        eosTokenIds: IntOrIntArray? = nil, stopStrings: Set<String> = [],
        suppressTokens: IntOrIntArray? = nil
    ) {
        self.eosTokenIds = eosTokenIds
        self.stopStrings = stopStrings
        self.suppressTokens = suppressTokens
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        eosTokenIds = try container.decodeIfPresent(IntOrIntArray.self, forKey: .eosTokenIds)
        suppressTokens = try container.decodeIfPresent(IntOrIntArray.self, forKey: .suppressTokens)

        // A malformed sampling field must not discard EOS or suppression metadata.
        if let temperature = try? container.decode(Float.self, forKey: .temperature),
            temperature.isFinite, temperature >= 0
        {
            sampling.temperature = temperature
        }
        if let topP = try? container.decode(Float.self, forKey: .topP),
            topP >= 0, topP <= 1
        {
            sampling.topP = topP
        }
        if let topK = try? container.decode(Int.self, forKey: .topK), topK >= 0 {
            sampling.topK = topK
        }
        if let penalty = try? container.decode(Float.self, forKey: .repetitionPenalty),
            penalty.isFinite, penalty > 0
        {
            sampling.repetitionPenalty = penalty
        }
        if let penalty = try? container.decode(Float.self, forKey: .presencePenalty),
            penalty.isFinite
        {
            sampling.presencePenalty = penalty
        }

        stopStrings = []
        stopStrings.formUnion(Self.decodeStringSet(from: container, forKey: .stopStrings))
        stopStrings.formUnion(Self.decodeStringSet(from: container, forKey: .stop))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(eosTokenIds, forKey: .eosTokenIds)
        try container.encodeIfPresent(suppressTokens, forKey: .suppressTokens)
        try container.encodeIfPresent(sampling.temperature, forKey: .temperature)
        try container.encodeIfPresent(sampling.topP, forKey: .topP)
        try container.encodeIfPresent(sampling.topK, forKey: .topK)
        try container.encodeIfPresent(sampling.repetitionPenalty, forKey: .repetitionPenalty)
        try container.encodeIfPresent(sampling.presencePenalty, forKey: .presencePenalty)
        if !stopStrings.isEmpty {
            try container.encode(stopStrings.sorted(), forKey: .stopStrings)
        }
    }

    package static func load(from directory: URL) -> Self? {
        guard
            let data = try? Data(
                contentsOf: directory.appending(component: "generation_config.json"))
        else { return nil }
        return try? JSONDecoder.json5().decode(Self.self, from: data)
    }

    private static func decodeStringSet(
        from container: KeyedDecodingContainer<CodingKeys>,
        forKey key: CodingKeys
    ) -> Set<String> {
        if let values = try? container.decode([String].self, forKey: key) {
            return Set(values)
        }
        if let value = try? container.decode(String.self, forKey: key) {
            return [value]
        }
        return []
    }
}
