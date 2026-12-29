import Foundation

/// Errors thrown when decoding or validating a Mistral 5 text configuration.
public enum Mistral5ConfigurationError: Error, LocalizedError, Equatable {
    case invalidKeyValueHeadCount(Int)
    case mismatchedGDPHeadCounts(qk: Int, v: Int)
    case unsupportedRouterBiasSpace(String)
    case layerCountMismatch(expected: Int, actual: Int)
    case invalidPatternCharacter(index: Int, character: Character, pattern: String)
    case missingField(String)

    public var errorDescription: String? {
        switch self {
        case .invalidKeyValueHeadCount(let count):
            "Mistral 5 requires n_kv_heads == 1 (got \(count))"
        case .mismatchedGDPHeadCounts(let qk, let v):
            "Mistral 5 requires matching GDP head counts (qk=\(qk), v=\(v))"
        case .unsupportedRouterBiasSpace(let value):
            "Unsupported Mistral 5 router_bias_space: \(value)"
        case .layerCountMismatch(let expected, let actual):
            "Mistral 5 n_layers (\(expected)) does not match hybrid_layer_pattern length (\(actual))"
        case .invalidPatternCharacter(let index, let character, let pattern):
            "Expected mixer ('M' or '*') at position \(index) in pattern '\(pattern)', got '\(character)'"
        case .missingField(let key):
            "Missing required Mistral 5 configuration field: \(key)"
        }
    }
}

public struct Mistral5DecayConfig: Codable, Sendable, Equatable {
    public var lowerBound: Float?

    enum CodingKeys: String, CodingKey {
        case lowerBound = "lower_bound"
    }

    public init(lowerBound: Float? = nil) {
        self.lowerBound = lowerBound
    }
}

public struct Mistral5GDPConfig: Codable, Sendable, Equatable {
    public var nQKHeads: Int
    public var nVHeads: Int
    public var qkHeadDim: Int
    public var vHeadDim: Int
    public var convKernelSize: Int
    public var numHouseholder: Int
    public var decay: Mistral5DecayConfig

    enum CodingKeys: String, CodingKey {
        case nQKHeads = "n_qk_heads"
        case nVHeads = "n_v_heads"
        case qkHeadDim = "qk_head_dim"
        case vHeadDim = "v_head_dim"
        case convKernelSize = "conv_kernel_size"
        case numHouseholder = "num_householder"
        case decay
    }

    public init(
        nQKHeads: Int,
        nVHeads: Int,
        qkHeadDim: Int,
        vHeadDim: Int,
        convKernelSize: Int,
        numHouseholder: Int,
        decay: Mistral5DecayConfig = .init()
    ) {
        self.nQKHeads = nQKHeads
        self.nVHeads = nVHeads
        self.qkHeadDim = qkHeadDim
        self.vHeadDim = vHeadDim
        self.convKernelSize = convKernelSize
        self.numHouseholder = numHouseholder
        self.decay = decay
    }
}

public struct Mistral5DSAConfig: Codable, Sendable, Equatable {
    public var topk: Int
    public var nHeads: Int
    public var headDim: Int
    public var normEps: Float
    public var fp8KVCache: Bool
    public var fp8Indexer: Bool
    public var sharing: String?

    enum CodingKeys: String, CodingKey {
        case topk
        case nHeads = "n_heads"
        case headDim = "head_dim"
        case normEps = "norm_eps"
        case fp8KVCache = "fp8_kv_cache"
        case fp8Indexer = "fp8_indexer"
        case sharing
    }

    public init(
        topk: Int,
        nHeads: Int,
        headDim: Int,
        normEps: Float = 1e-6,
        fp8KVCache: Bool = false,
        fp8Indexer: Bool = false,
        sharing: String? = nil
    ) {
        self.topk = topk
        self.nHeads = nHeads
        self.headDim = headDim
        self.normEps = normEps
        self.fp8KVCache = fp8KVCache
        self.fp8Indexer = fp8Indexer
        self.sharing = sharing
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.topk = try container.decode(Int.self, forKey: .topk)
        self.nHeads = try container.decode(Int.self, forKey: .nHeads)
        self.headDim = try container.decode(Int.self, forKey: .headDim)
        self.normEps = try container.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-6
        self.fp8KVCache = try container.decodeIfPresent(Bool.self, forKey: .fp8KVCache) ?? false
        self.fp8Indexer = try container.decodeIfPresent(Bool.self, forKey: .fp8Indexer) ?? false
        self.sharing = try container.decodeIfPresent(String.self, forKey: .sharing)
    }
}

public struct Mistral5MoEConfig: Codable, Sendable, Equatable {
    public var numExperts: Int
    public var numExpertsPerTok: Int
    public var expertLatentDim: Int
    public var expertHiddenDim: Int
    public var routedScale: Float
    public var routerBiasSpace: String

    enum CodingKeys: String, CodingKey {
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case expertLatentDim = "expert_latent_dim"
        case expertHiddenDim = "expert_hidden_dim"
        case routedScale = "routed_scale"
        case routerBiasSpace = "router_bias_space"
    }

    /// Flash's reference sums four BF16 partial results for each routed FFN.
    public var expertPartitions: Int {
        expertHiddenDim == 7168 ? 4 : 1
    }

    public init(
        numExperts: Int,
        numExpertsPerTok: Int,
        expertLatentDim: Int,
        expertHiddenDim: Int,
        routedScale: Float,
        routerBiasSpace: String
    ) {
        self.numExperts = numExperts
        self.numExpertsPerTok = numExpertsPerTok
        self.expertLatentDim = expertLatentDim
        self.expertHiddenDim = expertHiddenDim
        self.routedScale = routedScale
        self.routerBiasSpace = routerBiasSpace
    }
}

/// One decoded block pairing a mixer slot with an optional FFN slot.
public struct Mistral5BlockSpec: Sendable, Equatable {
    public let slotIndex: Int
    public let mixer: Character
    public let ffn: Character?

    public var isLinear: Bool { mixer == "M" }

    public init(slotIndex: Int, mixer: Character, ffn: Character?) {
        self.slotIndex = slotIndex
        self.mixer = mixer
        self.ffn = ffn
    }
}

public struct Mistral5TextConfiguration: Codable, Sendable, Equatable {
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var vocabSize: Int
    public var numAttentionHeads: Int
    public var headDim: Int
    public var hybridLayerPattern: String
    public var gdp: Mistral5GDPConfig
    public var dsa: Mistral5DSAConfig
    public var moe: Mistral5MoEConfig
    public var numResiduals: Int
    public var maxForget: Float
    public var rmsNormEps: Float
    public var squaredReluTanhClampScale: Float
    public var maxPositionEmbeddings: Int
    public var modelType: String
    public var numKeyValueHeads: Int

    public let blocks: [Mistral5BlockSpec]

    public var numHiddenLayers: Int { blocks.count }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case vocabSize = "vocab_size"
        case numAttentionHeads = "num_attention_heads"
        case headDim = "head_dim"
        case hybridLayerPattern = "hybrid_layer_pattern"
        case gdp
        case dsa
        case moe
        case numResiduals = "num_residuals"
        case maxForget = "max_forget"
        case rmsNormEps = "rms_norm_eps"
        case squaredReluTanhClampScale = "squared_relu_tanh_clamp_scale"
        case maxPositionEmbeddings = "max_position_embeddings"
        case modelType = "model_type"
        case numKeyValueHeads = "num_key_value_heads"
    }

    public init(
        hiddenSize: Int,
        intermediateSize: Int,
        vocabSize: Int,
        numAttentionHeads: Int,
        headDim: Int,
        hybridLayerPattern: String,
        gdp: Mistral5GDPConfig,
        dsa: Mistral5DSAConfig,
        moe: Mistral5MoEConfig,
        numResiduals: Int,
        maxForget: Float,
        rmsNormEps: Float = 1e-5,
        squaredReluTanhClampScale: Float = 16.0,
        maxPositionEmbeddings: Int = 1_048_576,
        modelType: String = "mistral5",
        numKeyValueHeads: Int = 1
    ) throws {
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.vocabSize = vocabSize
        self.numAttentionHeads = numAttentionHeads
        self.headDim = headDim
        self.hybridLayerPattern = hybridLayerPattern
        self.gdp = gdp
        self.dsa = dsa
        self.moe = moe
        self.numResiduals = numResiduals
        self.maxForget = maxForget
        self.rmsNormEps = rmsNormEps
        self.squaredReluTanhClampScale = squaredReluTanhClampScale
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.modelType = modelType
        self.numKeyValueHeads = numKeyValueHeads
        self.blocks = try Self.validateAndParse(
            numKeyValueHeads: numKeyValueHeads,
            gdp: gdp,
            moe: moe,
            hybridLayerPattern: hybridLayerPattern
        )
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        let intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        let vocabSize = try container.decode(Int.self, forKey: .vocabSize)
        let numAttentionHeads = try container.decode(Int.self, forKey: .numAttentionHeads)
        let headDim = try container.decode(Int.self, forKey: .headDim)
        let hybridLayerPattern = try container.decode(String.self, forKey: .hybridLayerPattern)
        let gdp = try container.decode(Mistral5GDPConfig.self, forKey: .gdp)
        let dsa = try container.decode(Mistral5DSAConfig.self, forKey: .dsa)
        let moe = try container.decode(Mistral5MoEConfig.self, forKey: .moe)
        let numResiduals = try container.decode(Int.self, forKey: .numResiduals)
        let maxForget = try container.decode(Float.self, forKey: .maxForget)
        let rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        let squaredReluTanhClampScale =
            try container.decodeIfPresent(Float.self, forKey: .squaredReluTanhClampScale) ?? 16.0
        let maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        let modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "mistral5"
        let numKeyValueHeads =
            try container.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? 1

        try self.init(
            hiddenSize: hiddenSize,
            intermediateSize: intermediateSize,
            vocabSize: vocabSize,
            numAttentionHeads: numAttentionHeads,
            headDim: headDim,
            hybridLayerPattern: hybridLayerPattern,
            gdp: gdp,
            dsa: dsa,
            moe: moe,
            numResiduals: numResiduals,
            maxForget: maxForget,
            rmsNormEps: rmsNormEps,
            squaredReluTanhClampScale: squaredReluTanhClampScale,
            maxPositionEmbeddings: maxPositionEmbeddings,
            modelType: modelType,
            numKeyValueHeads: numKeyValueHeads
        )
    }

    /// Adapt native Mistral 5 `params.json` without modifying the snapshot.
    public static func fromConsolidated(paramsData: Data) throws -> Mistral5TextConfiguration {
        let params = try JSONDecoder().decode(ConsolidatedParams.self, from: paramsData)
        guard params.nLayers == params.hybridLayerPattern.count else {
            throw Mistral5ConfigurationError.layerCountMismatch(
                expected: params.nLayers,
                actual: params.hybridLayerPattern.count
            )
        }
        let wide = params.residual.wideResidual
        return try Mistral5TextConfiguration(
            hiddenSize: params.dim,
            intermediateSize: params.hiddenDim,
            vocabSize: params.vocabSize,
            numAttentionHeads: params.nHeads,
            headDim: params.headDim,
            hybridLayerPattern: params.hybridLayerPattern,
            gdp: params.gdp,
            dsa: params.dsa,
            moe: params.moe,
            numResiduals: wide.numResiduals,
            maxForget: wide.retention.maxForget,
            rmsNormEps: params.normEps,
            squaredReluTanhClampScale: params.squaredReluTanhClampScale,
            maxPositionEmbeddings: params.maxPositionEmbeddings,
            numKeyValueHeads: params.nKVHeads
        )
    }

    public static func parseBlocks(pattern: String) throws -> [Mistral5BlockSpec] {
        let chars = Array(pattern)
        var result: [Mistral5BlockSpec] = []
        var i = 0
        while i < chars.count {
            let mixer = chars[i]
            guard mixer == "M" || mixer == "*" else {
                throw Mistral5ConfigurationError.invalidPatternCharacter(
                    index: i, character: mixer, pattern: pattern)
            }
            let hasFFN = i + 1 < chars.count && (chars[i + 1] == "-" || chars[i + 1] == "E")
            let ffn: Character? = hasFFN ? chars[i + 1] : nil
            result.append(Mistral5BlockSpec(slotIndex: i, mixer: mixer, ffn: ffn))
            i += hasFFN ? 2 : 1
        }
        return result
    }

    private static func validateAndParse(
        numKeyValueHeads: Int,
        gdp: Mistral5GDPConfig,
        moe: Mistral5MoEConfig,
        hybridLayerPattern: String
    ) throws -> [Mistral5BlockSpec] {
        guard numKeyValueHeads == 1 else {
            throw Mistral5ConfigurationError.invalidKeyValueHeadCount(numKeyValueHeads)
        }
        guard gdp.nVHeads == gdp.nQKHeads else {
            throw Mistral5ConfigurationError.mismatchedGDPHeadCounts(
                qk: gdp.nQKHeads, v: gdp.nVHeads)
        }
        guard moe.routerBiasSpace == "logit" || moe.routerBiasSpace == "score" else {
            throw Mistral5ConfigurationError.unsupportedRouterBiasSpace(moe.routerBiasSpace)
        }
        return try parseBlocks(pattern: hybridLayerPattern)
    }
}

private struct ConsolidatedParams: Decodable {
    let dim: Int
    let hiddenDim: Int
    let vocabSize: Int
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let nLayers: Int
    let hybridLayerPattern: String
    let normEps: Float
    let squaredReluTanhClampScale: Float
    let maxPositionEmbeddings: Int
    let gdp: Mistral5GDPConfig
    let dsa: Mistral5DSAConfig
    let moe: Mistral5MoEConfig
    let residual: Residual

    struct Residual: Decodable {
        let wideResidual: WideResidual

        enum CodingKeys: String, CodingKey {
            case wideResidual = "wide_residual"
        }
    }

    struct WideResidual: Decodable {
        let numResiduals: Int
        let retention: Retention

        enum CodingKeys: String, CodingKey {
            case numResiduals = "num_residuals"
            case retention
        }
    }

    struct Retention: Decodable {
        let maxForget: Float

        enum CodingKeys: String, CodingKey {
            case maxForget = "max_forget"
        }
    }

    enum CodingKeys: String, CodingKey {
        case dim
        case hiddenDim = "hidden_dim"
        case vocabSize = "vocab_size"
        case nHeads = "n_heads"
        case nKVHeads = "n_kv_heads"
        case headDim = "head_dim"
        case nLayers = "n_layers"
        case hybridLayerPattern = "hybrid_layer_pattern"
        case normEps = "norm_eps"
        case squaredReluTanhClampScale = "squared_relu_tanh_clamp_scale"
        case maxPositionEmbeddings = "max_position_embeddings"
        case gdp
        case dsa
        case moe
        case residual
    }
}
