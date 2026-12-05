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
public struct GenerationConfigFile: Codable, Sendable, Equatable {
    public var eosTokenIds: IntOrIntArray?
    public var stopStrings: Set<String>
    public var suppressTokens: IntOrIntArray?
    public var temperature: Float?
    public var topP: Float?
    public var topK: Int?
    public var minP: Float?
    public var repetitionPenalty: Float?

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
        case minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case presencePenalty = "presence_penalty"
    }

    public init(
        eosTokenIds: IntOrIntArray? = nil,
        stopStrings: Set<String> = [],
        temperature: Float? = nil,
        topP: Float? = nil,
        topK: Int? = nil,
        minP: Float? = nil,
        repetitionPenalty: Float? = nil,
        suppressTokens: IntOrIntArray? = nil
    ) {
        self.eosTokenIds = eosTokenIds
        self.stopStrings = stopStrings
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.suppressTokens = suppressTokens
        self.sampling = SamplingDefaults(
            temperature: temperature,
            topP: topP,
            topK: topK,
            repetitionPenalty: repetitionPenalty)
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
            self.temperature = temperature
        }
        if let topP = try? container.decode(Float.self, forKey: .topP),
            topP >= 0, topP <= 1
        {
            sampling.topP = topP
            self.topP = topP
        }
        if let topK = try? container.decode(Int.self, forKey: .topK), topK >= 0 {
            sampling.topK = topK
            self.topK = topK
        }
        if let minP = try? container.decode(Float.self, forKey: .minP),
            minP >= 0, minP <= 1
        {
            self.minP = minP
        }
        if let penalty = try? container.decode(Float.self, forKey: .repetitionPenalty),
            penalty.isFinite, penalty > 0
        {
            sampling.repetitionPenalty = penalty
            self.repetitionPenalty = penalty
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
        try container.encodeIfPresent(sampling.temperature ?? temperature, forKey: .temperature)
        try container.encodeIfPresent(sampling.topP ?? topP, forKey: .topP)
        try container.encodeIfPresent(sampling.topK ?? topK, forKey: .topK)
        try container.encodeIfPresent(minP, forKey: .minP)
        try container.encodeIfPresent(
            sampling.repetitionPenalty ?? repetitionPenalty, forKey: .repetitionPenalty)
        try container.encodeIfPresent(sampling.presencePenalty, forKey: .presencePenalty)
        if !stopStrings.isEmpty {
            try container.encode(stopStrings.sorted(), forKey: .stopStrings)
        }
    }

    /// Applies only values explicitly supplied by the checkpoint, preserving
    /// caller-selected hardware, cache, prefill, and token-limit settings.
    public func applyingSamplingDefaults(
        to parameters: GenerateParameters = .init()
    ) -> GenerateParameters {
        var parameters = parameters
        if let temperature { parameters.temperature = temperature }
        if let topP { parameters.topP = topP }
        if let topK { parameters.topK = topK }
        if let minP { parameters.minP = minP }
        if let repetitionPenalty { parameters.repetitionPenalty = repetitionPenalty }
        return parameters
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
