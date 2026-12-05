// Copyright © 2024-2026 Jinho Jang (eric@jangq.ai)
//
// Gemma 4 VLM — vision-language model with:
//   - Linear patch embedding with 2D position embeddings
//   - 2D multidimensional RoPE for vision encoder
//   - VisionPooler for downsampling patches
//   - MultimodalEmbedder projecting vision features into text space
//   - Full Gemma4 text decoder (MoE 26B or Dense 31B)
//
// Python reference: mlx_vlm/models/gemma4/

import CoreImage
import CoreMedia
import Foundation
import MLX
@_spi(GemmaEncoder) import MLXLLM
import MLXLMCommon
import MLXNN

// Darkbloom note: vision and projector components are ported from vMLX's
// Gemma4 VLM, with RuntimeMoETopKOverride and cache-scope integration
// omitted because those surfaces do not exist in this LMInput integration.
// Language work delegates to MLXLLM's canonical Gemma4TextModel, preserving
// its CBv2 and MTP/capture surfaces directly.

// Local replacement for vMLX's `QwenVL.intExtent` (absent in our tree). Rejects
// zero-area / non-finite extents so the scale-factor math below cannot divide by
// zero or trap inside `Int(floor(.nan))` / `Int(.infinity)`.
private func gemma4IntExtent(_ size: CGSize) throws -> (Int, Int) {
    let w = size.width
    let h = size.height
    guard w.isFinite, h.isFinite, w > 0, h > 0 else {
        throw VLMError.imageProcessingFailure(
            "Gemma4: image has a zero-area or non-finite extent (w=\(w), h=\(h)).")
    }
    return (Int(h), Int(w))
}

/// Vision RMSNorm — full float32 computation for precision
private class VisionRMSNorm: Module, UnaryLayer {
    let weight: MLXArray
    let eps: Float
    let fused: Bool
    let usePower: Bool
    init(dimensions: Int, eps: Float = 1e-6, fused: Bool = false, usePower: Bool = false) {
        self.weight = MLXArray.ones([dimensions])
        self.eps = eps
        self.fused = fused
        self.usePower = usePower
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if fused { return MLXFast.rmsNorm(x, weight: weight, eps: eps) }
        let xf = x.asType(.float32)
        let v = (usePower ? DiffusionGemmaVisionMath.square(xf) : xf * xf).mean(
            axis: -1, keepDims: true)
        return ((xf * rsqrt(v + eps)) * weight.asType(.float32)).asType(x.dtype)
    }
}

private func visionRmsNormNoScale(_ x: MLXArray, eps: Float = 1e-6, usePower: Bool = false)
    -> MLXArray
{
    let xf = x.asType(.float32)
    let v = (usePower ? DiffusionGemmaVisionMath.square(xf) : xf * xf).mean(
        axis: -1, keepDims: true)
    return (xf * rsqrt(v + eps)).asType(x.dtype)
}

// MARK: - Configurations

/// Keep the existing Gemma4 path unchanged. DiffusionGemma's pinned vision
/// reference has different normalization/SDPA/grid contracts despite sharing
/// the same checkpoint parameter names.
enum Gemma4VisionContract {
    case gemma4
    case diffusionGemma
}

public struct Gemma4VisionConfig: Codable, Sendable {
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let patchSize: Int
    let positionEmbeddingSize: Int
    let defaultOutputLength: Int
    let poolingKernelSize: Int
    let standardize: Bool
    let useClippedLinears: Bool
    let ropeTheta: Float

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case patchSize = "patch_size"
        case positionEmbeddingSize = "position_embedding_size"
        case defaultOutputLength = "default_output_length"
        case poolingKernelSize = "pooling_kernel_size"
        case standardize
        case useClippedLinears = "use_clipped_linears"
    }

    enum TopKeys: String, CodingKey {
        case ropeParameters = "rope_parameters"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3072
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 16
        let attentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
        numAttentionHeads = attentionHeads
        numKeyValueHeads =
            try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? attentionHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 64
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        positionEmbeddingSize =
            try c.decodeIfPresent(Int.self, forKey: .positionEmbeddingSize) ?? 10240
        defaultOutputLength = try c.decodeIfPresent(Int.self, forKey: .defaultOutputLength) ?? 280
        poolingKernelSize = try c.decodeIfPresent(Int.self, forKey: .poolingKernelSize) ?? 3
        standardize = try c.decodeIfPresent(Bool.self, forKey: .standardize) ?? false
        useClippedLinears = try c.decodeIfPresent(Bool.self, forKey: .useClippedLinears) ?? false

        if let rc = try? decoder.container(keyedBy: TopKeys.self),
            let rp = try? rc.decodeIfPresent(
                [String: StringOrNumber].self, forKey: .ropeParameters),
            let t = rp["rope_theta"]?.asFloat()
        {
            ropeTheta = t
        } else {
            ropeTheta = 100.0
        }
    }
}

public struct Gemma4Configuration: Codable, Sendable {
    let textConfig: MLXLLM.Gemma4TextConfiguration
    let visionConfig: Gemma4VisionConfig
    let audioConfig: Gemma4AudioConfiguration?
    let modelType: String
    let imageTokenId: Int
    let audioTokenId: Int?
    let videoTokenId: Int?
    let visionSoftTokensPerImage: Int
    let audioSoftTokensPerImage: Int
    let audioMsPerToken: Int
    let quantization: BaseConfiguration.Quantization?

    public var textConfiguration: MLXLLM.Gemma4TextConfiguration { textConfig }

    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case audioConfig = "audio_config"
        case modelType = "model_type"
        case imageTokenId = "image_token_id"
        case audioTokenId = "audio_token_id"
        case videoTokenId = "video_token_id"
        case visionSoftTokensPerImage = "vision_soft_tokens_per_image"
        case audioSoftTokensPerImage = "audio_soft_tokens_per_image"
        case audioMsPerToken = "audio_ms_per_token"
        case quantization
        case quantizationConfig = "quantization_config"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let rootBaseConfiguration = try? BaseConfiguration(from: decoder)
        let rootPerLayerQuantization = rootBaseConfiguration?.perLayerQuantization
        let decodedRootQuantization =
            try c.decodeIfPresent(
                BaseConfiguration.Quantization.self, forKey: .quantization)
            ?? c.decodeIfPresent(
                BaseConfiguration.Quantization.self, forKey: .quantizationConfig)
        let rootQuantization =
            rootPerLayerQuantization?.quantization
            ?? decodedRootQuantization
        var textConfig = try MLXLLM.Gemma4TextConfiguration(
            from: c.superDecoder(forKey: .textConfig),
            defaults: .visionLanguageModel)
        textConfig.mergeQuantization(rootQuantization)
        textConfig.mergeQuantization(rootPerLayerQuantization)
        self.textConfig = textConfig
        visionConfig = try c.decode(Gemma4VisionConfig.self, forKey: .visionConfig)
        audioConfig = try c.decodeIfPresent(Gemma4AudioConfiguration.self, forKey: .audioConfig)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "gemma4"
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 258_880
        audioTokenId = try c.decodeIfPresent(Int.self, forKey: .audioTokenId) ?? 258_881
        // Default to the Gemma4 video token id so the model stays in sync with the
        // processor (which emits video placeholders) even when config.json omits it.
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 258_884
        visionSoftTokensPerImage =
            try c.decodeIfPresent(Int.self, forKey: .visionSoftTokensPerImage)
            ?? visionConfig.defaultOutputLength
        audioSoftTokensPerImage =
            try c.decodeIfPresent(Int.self, forKey: .audioSoftTokensPerImage) ?? 750
        audioMsPerToken = try c.decodeIfPresent(Int.self, forKey: .audioMsPerToken) ?? 40
        quantization = rootQuantization
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(textConfig, forKey: .textConfig)
        try c.encode(visionConfig, forKey: .visionConfig)
        try c.encodeIfPresent(audioConfig, forKey: .audioConfig)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(imageTokenId, forKey: .imageTokenId)
        try c.encodeIfPresent(audioTokenId, forKey: .audioTokenId)
        try c.encodeIfPresent(videoTokenId, forKey: .videoTokenId)
        try c.encode(visionSoftTokensPerImage, forKey: .visionSoftTokensPerImage)
        try c.encode(audioSoftTokensPerImage, forKey: .audioSoftTokensPerImage)
        try c.encode(audioMsPerToken, forKey: .audioMsPerToken)
        if let quantization {
            let overrides = textConfig.perLayerQuantization?.perLayerQuantization ?? [:]
            if overrides.isEmpty {
                try c.encode(quantization, forKey: .quantization)
            } else {
                try c.encode(
                    Gemma4RootQuantizationConfiguration(
                        fallback: quantization, overrides: overrides),
                    forKey: .quantization)
            }
        }
    }
}

private struct Gemma4RootQuantizationConfiguration: Encodable {
    let fallback: BaseConfiguration.Quantization
    let overrides: [String: BaseConfiguration.QuantizationOption]

    private struct DynamicKey: CodingKey {
        let stringValue: String
        let intValue: Int? = nil
        init(stringValue: String) { self.stringValue = stringValue }
        init(intValue: Int) { self.stringValue = "\(intValue)" }
    }

    func encode(to encoder: Encoder) throws {
        try fallback.encode(to: encoder)
        var container = encoder.container(keyedBy: DynamicKey.self)
        for (path, option) in overrides {
            switch option {
            case .skip:
                try container.encode(false, forKey: DynamicKey(stringValue: path))
            case .quantize(let quantization):
                try container.encode(quantization, forKey: DynamicKey(stringValue: path))
            }
        }
    }
}

// MARK: - Vision Components

private func rotateHalf(_ x: MLXArray) -> MLXArray {
    let half = x.dim(-1) / 2
    return concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1)
}

private func applyMultidimensionalRope(
    _ inputs: MLXArray, positions: MLXArray, base: Float,
    contract: Gemma4VisionContract = .gemma4
) -> MLXArray {
    let headDim = inputs.dim(-1)
    let ndim = positions.dim(-1)
    let chPerDim = 2 * (headDim / (2 * ndim))
    let halfPerDim = chPerDim / 2

    var parts: [MLXArray] = []
    for d in 0 ..< ndim {
        let xPart = inputs[.ellipsis, (d * chPerDim) ..< ((d + 1) * chPerDim)]
        let freqExp = (2.0 / Float(chPerDim)) * MLXArray(0 ..< halfPerDim).asType(.float32)
        let timescale =
            contract == .diffusionGemma
            ? DiffusionGemmaVisionMath.positivePower(base: base, exponents: freqExp)
            : pow(base, freqExp)
        let sinInp = positions[.ellipsis, d ..< (d + 1)].asType(.float32) / timescale
        var cosD = cos(sinInp)
        var sinD = sin(sinInp)
        cosD = concatenated([cosD, cosD], axis: -1).asType(inputs.dtype)
        sinD = concatenated([sinD, sinD], axis: -1).asType(inputs.dtype)
        cosD = expandedDimensions(cosD, axis: 2)
        sinD = expandedDimensions(sinD, axis: 2)
        parts.append(xPart * cosD + rotateHalf(xPart) * sinD)
    }
    return concatenated(parts, axis: -1)
}

private func oneHot(_ indices: MLXArray, numClasses: Int) -> MLXArray {
    (expandedDimensions(indices, axis: -1) .== MLXArray(0 ..< Int32(numClasses))).asType(.float32)
}

extension Gemma4VisionConfig {
    fileprivate func projection(_ input: Int, _ output: Int) -> any UnaryLayer {
        if useClippedLinears {
            return Gemma4ClippableLinear(inFeatures: input, outFeatures: output, useClipping: true)
        }
        return Linear(input, output, bias: false)
    }
}

// Vision Attention
private class VisionAttn: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let ropeBase: Float
    let contract: Gemma4VisionContract

    @ModuleInfo(key: "q_proj") var qProj: any UnaryLayer
    @ModuleInfo(key: "k_proj") var kProj: any UnaryLayer
    @ModuleInfo(key: "v_proj") var vProj: any UnaryLayer
    @ModuleInfo(key: "o_proj") var oProj: any UnaryLayer
    @ModuleInfo(key: "q_norm") var qNorm: VisionRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: VisionRMSNorm

    init(_ cfg: Gemma4VisionConfig, contract: Gemma4VisionContract = .gemma4) {
        self.contract = contract
        numHeads = cfg.numAttentionHeads
        numKVHeads = cfg.numKeyValueHeads
        headDim = cfg.headDim
        ropeBase = cfg.ropeTheta
        _qProj.wrappedValue = cfg.projection(cfg.hiddenSize, numHeads * headDim)
        _kProj.wrappedValue = cfg.projection(cfg.hiddenSize, numKVHeads * headDim)
        _vProj.wrappedValue = cfg.projection(cfg.hiddenSize, numKVHeads * headDim)
        _oProj.wrappedValue = cfg.projection(numHeads * headDim, cfg.hiddenSize)
        _qNorm.wrappedValue = VisionRMSNorm(
            dimensions: headDim, usePower: contract == .diffusionGemma)
        _kNorm.wrappedValue = VisionRMSNorm(
            dimensions: headDim, usePower: contract == .diffusionGemma)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, positions: MLXArray, mask: MLXArray?,
        trace: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        var q = qProj(x).reshaped(B, L, numHeads, headDim)
        var k = kProj(x).reshaped(B, L, numKVHeads, headDim)
        var v = vProj(x).reshaped(B, L, numKVHeads, headDim)
        trace?("qRaw", q)
        trace?("kRaw", k)
        trace?("vRaw", v)
        if let trace {
            let squared = DiffusionGemmaVisionMath.square(q)
            let mean = squared.mean(axis: -1, keepDims: true)
            trace("qSquared", squared)
            trace("qMean", mean)
            trace("qInv", rsqrt(mean + Float(1e-6)))
        }
        q = qNorm(q)
        k = kNorm(k)
        v = visionRmsNormNoScale(v, usePower: contract == .diffusionGemma)
        trace?("qNorm", q)
        trace?("kNorm", k)
        trace?("vNorm", v)
        q = applyMultidimensionalRope(q, positions: positions, base: ropeBase, contract: contract)
        k = applyMultidimensionalRope(k, positions: positions, base: ropeBase, contract: contract)
        trace?("qRope", q)
        trace?("kRope", k)
        q = q.transposed(0, 2, 1, 3)
        k = k.transposed(0, 2, 1, 3)
        v = v.transposed(0, 2, 1, 3)
        // vmlx #52: Gemma 4 vision tower weights are float16 and attention
        // scores can exceed ±65504, producing -inf → NaN propagation through
        // embed_vision → model emits only <pad> tokens. Promote Q/K/V to
        // float32 for the SDPA, then cast back. Mirrors the Python
        // v1.3.29 patch.
        let origDType = q.dtype
        if origDType == .float16 && contract == .gemma4 {
            q = q.asType(.float32)
            k = k.asType(.float32)
            v = v.asType(.float32)
        }
        if contract == .diffusionGemma {
            // Same zero-padding as MLX-VLM ensure_fused_sdpa; the released
            // 72-wide heads use the 80-wide fused reduction, then slice back.
            let target = [64, 80, 128].first { headDim <= $0 } ?? headDim
            if target != headDim {
                let widths: [IntOrPair] = [0, 0, 0, [0, target - headDim]]
                q = padded(q, widths: widths)
                k = padded(k, widths: widths)
                v = padded(v, widths: widths)
            }
        }
        var out = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: 1.0,
            mask: mask != nil ? .array(mask!) : .none)
        if contract == .diffusionGemma { out = out[.ellipsis, ..<headDim] }
        if origDType == .float16 && contract == .gemma4 {
            out = out.asType(.float16)
        }
        trace?("attended", out)
        let projected = oProj(out.transposed(0, 2, 1, 3).reshaped(B, L, -1))
        trace?("attention", projected)
        return projected
    }
}

private class VisionMLP: Module {
    let contract: Gemma4VisionContract
    @ModuleInfo(key: "gate_proj") var gateProj: any UnaryLayer
    @ModuleInfo(key: "up_proj") var upProj: any UnaryLayer
    @ModuleInfo(key: "down_proj") var downProj: any UnaryLayer
    init(_ cfg: Gemma4VisionConfig, contract: Gemma4VisionContract = .gemma4) {
        self.contract = contract
        _gateProj.wrappedValue = cfg.projection(cfg.hiddenSize, cfg.intermediateSize)
        _upProj.wrappedValue = cfg.projection(cfg.hiddenSize, cfg.intermediateSize)
        _downProj.wrappedValue = cfg.projection(cfg.intermediateSize, cfg.hiddenSize)
        super.init()
    }
    func callAsFunction(_ x: MLXArray, trace: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let gate = gateProj(x)
        let activated =
            contract == .diffusionGemma ? geluApproximate(gate) : safeGeluApproximate(gate)
        let up = upProj(x)
        trace?("gate", gate)
        trace?("up", up)
        trace?("activation", activated)
        let down = downProj(activated * up)
        trace?("down", down)
        return down
    }
}

private class VisionBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: VisionAttn
    @ModuleInfo var mlp: VisionMLP
    @ModuleInfo(key: "input_layernorm") var inputLN: VisionRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttnLN: VisionRMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFFLN: VisionRMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFFLN: VisionRMSNorm

    init(_ cfg: Gemma4VisionConfig, contract: Gemma4VisionContract = .gemma4) {
        _selfAttn.wrappedValue = VisionAttn(cfg, contract: contract)
        self.mlp = VisionMLP(cfg, contract: contract)
        let fused = contract == .diffusionGemma
        _inputLN.wrappedValue = VisionRMSNorm(
            dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps, fused: fused)
        _postAttnLN.wrappedValue = VisionRMSNorm(
            dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps, fused: fused)
        _preFFLN.wrappedValue = VisionRMSNorm(
            dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps, fused: fused)
        _postFFLN.wrappedValue = VisionRMSNorm(
            dimensions: cfg.hiddenSize, eps: cfg.rmsNormEps, fused: fused)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, positions: MLXArray, mask: MLXArray?,
        trace: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        let normalized = inputLN(x)
        trace?("inputNorm", normalized)
        let post = postAttnLN(selfAttn(normalized, positions: positions, mask: mask, trace: trace))
        trace?("postAttention", post)
        var h = x + post
        trace?("residual", h)
        let pre = preFFLN(h)
        trace?("preFFN", pre)
        h = h + postFFLN(mlp(pre, trace: trace))
        trace?("output", h)
        return h
    }
}

private class VisionPatchEmbedder: Module {
    let patchSize: Int
    let posEmbSize: Int
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ModuleInfo(key: "position_embedding_table") var posTable: MLXArray

    init(_ cfg: Gemma4VisionConfig) {
        patchSize = cfg.patchSize
        posEmbSize = cfg.positionEmbeddingSize
        _inputProj.wrappedValue = Linear(
            3 * cfg.patchSize * cfg.patchSize, cfg.hiddenSize, bias: false)
        _posTable.wrappedValue = MLXArray.ones([2, cfg.positionEmbeddingSize, cfg.hiddenSize])
        super.init()
    }

    func callAsFunction(pixels: MLXArray, patchPos: MLXArray, padPos: MLXArray) -> MLXArray {
        let (B, C, H, W) = (pixels.dim(0), pixels.dim(1), pixels.dim(2), pixels.dim(3))
        let p = patchSize
        let patches = pixels.reshaped(B, C, H / p, p, W / p, p)
            .transposed(0, 2, 4, 3, 5, 1).reshaped(B, (H / p) * (W / p), C * p * p)
        let normalized = 2 * (patches - 0.5)
        let embedded = inputProj(normalized.asType(inputProj.weight.dtype))

        let oh = oneHot(patchPos, numClasses: posEmbSize)
            .transposed(0, 2, 1, 3).asType(posTable.dtype)
        var posEmb = matmul(oh, posTable).sum(axis: 1)
        posEmb = MLX.where(
            expandedDimensions(padPos, axis: -1), MLXArray(Float(0), dtype: posEmb.dtype), posEmb)
        return embedded + posEmb
    }
}

private class VisionPooler: Module {
    let defaultLen: Int
    let rootH: Float
    init(_ cfg: Gemma4VisionConfig) {
        defaultLen = cfg.defaultOutputLength
        rootH = sqrt(Float(cfg.hiddenSize))
        super.init()
    }
    /// Pool `h` down to `outputLen` soft tokens. Images use the default (image)
    /// budget; video frames pass a smaller per-frame budget (e.g. 70 vs 280) so a
    /// frame resized to the video patch budget pools to its own token count.
    func callAsFunction(
        _ h: MLXArray, patchPos: MLXArray, padPos: MLXArray, outputLen: Int? = nil
    ) -> (MLXArray, MLXArray) {
        let outLen = outputLen ?? defaultLen
        let L = h.dim(1)
        if L == outLen { return (h * rootH, logicalNot(padPos)) }
        let k = Int(sqrt(Float(L / outLen)))
        let kSq = Float(k * k)
        let clamped = maximum(patchPos, MLXArray(Int32(0)))
        let maxX = clamped[.ellipsis, 0].max(axis: -1, keepDims: true) + 1
        let ki = floor(clamped.asType(.float32) / Float(k)).asType(.int32)
        let linearIdx = ki[.ellipsis, 0] + (maxX / MLXArray(Int32(k))) * ki[.ellipsis, 1]
        let w = oneHot(linearIdx, numClasses: outLen) / kSq
        let out = matmul(w.transposed(0, 2, 1), h)
        let mask = logicalNot(all(w .== Float(0), axis: 1))
        return (out.asType(h.dtype) * rootH, mask)
    }
}

private class VisionEncoder: Module {
    @ModuleInfo var layers: [VisionBlock]
    init(_ cfg: Gemma4VisionConfig, contract: Gemma4VisionContract = .gemma4) {
        _layers.wrappedValue = (0 ..< cfg.numHiddenLayers).map { _ in
            VisionBlock(cfg, contract: contract)
        }
        super.init()
    }
    func callAsFunction(
        _ x: MLXArray, pos: MLXArray, mask: MLXArray?,
        trace: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        var h = x
        for (index, layer) in layers.enumerated() {
            let observe: ((String, MLXArray) -> Void)? = trace.map { callback in
                { name, array in callback("block\(index)." + name, array) }
            }
            h = layer(h, positions: pos, mask: mask, trace: observe)
        }
        return h
    }
}

// Shared tower implementation; architecture-specific projectors remain separate.
class Gemma4VisionTower: Module {
    let cfg: Gemma4VisionConfig
    let contract: Gemma4VisionContract
    @ModuleInfo(key: "patch_embedder") private var patchEmb: VisionPatchEmbedder
    @ModuleInfo private var encoder: VisionEncoder
    @ModuleInfo private var pooler: VisionPooler
    @ModuleInfo(key: "std_bias") var stdBias: MLXArray?
    @ModuleInfo(key: "std_scale") var stdScale: MLXArray?

    init(_ cfg: Gemma4VisionConfig, contract: Gemma4VisionContract = .gemma4) {
        self.cfg = cfg
        self.contract = contract
        _patchEmb.wrappedValue = VisionPatchEmbedder(cfg)
        self.encoder = VisionEncoder(cfg, contract: contract)
        self.pooler = VisionPooler(cfg)
        if cfg.standardize {
            _stdBias.wrappedValue = MLXArray.zeros([cfg.hiddenSize])
            _stdScale.wrappedValue = MLXArray.ones([cfg.hiddenSize])
        }
        super.init()
    }

    /// Encode one image or video frame. `outputLength` sets the pooling budget.
    /// The returned soft tokens cover only the real patch grid.
    func callAsFunction(
        _ pixels: MLXArray, outputLength: Int? = nil,
        trace: ((String, MLXArray) -> Void)? = nil
    ) -> MLXArray {
        if contract == .diffusionGemma {
            return diffusionFeatures(pixels, outputLength: outputLength, trace: trace)
        }
        let (B, _, H, W) = (pixels.dim(0), pixels.dim(1), pixels.dim(2), pixels.dim(3))
        let outLen = outputLength ?? cfg.defaultOutputLength
        let poolArea = cfg.poolingKernelSize * cfg.poolingKernelSize
        let localMaxPatches = max(1, outLen) * poolArea
        let p = cfg.patchSize
        var pH = H / p
        let pW = W / p

        // Truncate oversized grids CONSISTENTLY: drop whole trailing rows so the
        // patch embedding (built from the same cropped pixels), the position grid,
        // and the pooler all agree on the patch count. Previously `nReal` was
        // clamped to `maxPatches` but `posFlat` was still built for every `pH * pW`
        // patch, so the `reshaped(1, nReal, 2)` below trapped before the clamp could
        // help — and the pixels stayed untruncated, mismatching the clamped
        // positions. Cropping rows keeps `pW` (and the per-row x positions) intact.
        var croppedPixels = pixels
        if pH * pW > localMaxPatches {
            pH = max(1, localMaxPatches / max(1, pW))
            croppedPixels = pixels[0..., 0..., ..<(pH * p), 0...]
        }
        let nReal = pH * pW
        let nPad = localMaxPatches - nReal

        // Build position grid [nReal, 2] then expand to [B, nReal, 2]
        var posFlat = [Int32]()
        posFlat.reserveCapacity(nReal * 2)
        for y in 0 ..< pH {
            for x in 0 ..< pW {
                posFlat.append(Int32(x))
                posFlat.append(Int32(y))
            }
        }
        var patchPos = MLXArray(posFlat).reshaped(1, nReal, 2)
        patchPos = repeated(patchPos, count: B, axis: 0)
        var padPos = MLXArray.zeros([B, localMaxPatches]).asType(.bool)

        if nPad > 0 {
            let padFlat = [Int32](repeating: -1, count: nPad * 2)
            let pp = MLXArray(padFlat).reshaped(1, nPad, 2)
            patchPos = concatenated([patchPos, repeated(pp, count: B, axis: 0)], axis: 1)
            padPos = concatenated(
                [
                    MLXArray.zeros([B, nReal]).asType(.bool),
                    MLXArray.ones([B, nPad]).asType(.bool),
                ], axis: 1)
        }

        var emb = patchEmb(
            pixels: croppedPixels, patchPos: patchPos[0..., ..<nReal],
            padPos: padPos[0..., ..<nReal])
        if nPad > 0 {
            emb = concatenated(
                [emb, MLXArray.zeros([B, nPad, cfg.hiddenSize]).asType(emb.dtype)], axis: 1)
        }

        let valid = logicalNot(padPos).asType(.float32)
        var mask = expandedDimensions(valid, axis: 1) * expandedDimensions(valid, axis: 2)
        let zeroVal = MLXArray(Float(0), dtype: emb.dtype)
        let negInfVal = MLXArray(Float(-1e9), dtype: emb.dtype)
        mask = MLX.where(mask .> MLXArray(Float(0), dtype: mask.dtype), zeroVal, negInfVal)
        mask = expandedDimensions(mask, axis: 1)

        var hidden = encoder(emb, pos: patchPos, mask: mask)
        if nPad > 0 {
            // The pooler clamps padding coordinates to (0, 0). Clear their activations.
            hidden = MLX.where(
                expandedDimensions(padPos, axis: -1), MLXArray(Float(0), dtype: hidden.dtype),
                hidden)
        }
        let (pooled, _) = pooler(hidden, patchPos: patchPos, padPos: padPos, outputLen: outLen)
        let realOutputLength = max(1, nReal / poolArea)
        var features = pooled[0..., ..<realOutputLength]
        if cfg.standardize, let sb = stdBias, let ss = stdScale {
            features = (features - sb) * ss
        }
        return features
    }

    /// Raw images are already resized to a patch/pool-aligned grid by the
    /// processor. The reference uses the actual grid, not a padded maximum
    /// budget; changing that length also changes attention and pooled features.
    private func diffusionFeatures(
        _ pixels: MLXArray, outputLength: Int?,
        trace: ((String, MLXArray) -> Void)?
    ) -> MLXArray {
        let batch = pixels.dim(0)
        let height = pixels.dim(2) / cfg.patchSize
        let width = pixels.dim(3) / cfg.patchSize
        let count = height * width
        let length = count / (cfg.poolingKernelSize * cfg.poolingKernelSize)
        precondition(
            height.isMultiple(of: cfg.poolingKernelSize)
                && width.isMultiple(of: cfg.poolingKernelSize))
        precondition(length > 0 && (outputLength == nil || outputLength == length))
        var positions = [Int32]()
        for y in 0 ..< height { for x in 0 ..< width { positions += [Int32(x), Int32(y)] } }
        let patchPos = repeated(MLXArray(positions).reshaped(1, count, 2), count: batch, axis: 0)
        let padding = MLXArray.zeros([batch, count], dtype: .bool)
        let embeddings = patchEmb(pixels: pixels, patchPos: patchPos, padPos: padding)
        trace?("embedding", embeddings)
        let mask = MLXArray.zeros([batch, 1, count, count], dtype: embeddings.dtype)
        let hidden = encoder(embeddings, pos: patchPos, mask: mask, trace: trace)
        let (pooled, _) = pooler(hidden, patchPos: patchPos, padPos: padding, outputLen: length)
        var result = pooled.reshaped(1, batch * length, cfg.hiddenSize)
        if cfg.standardize, let bias = stdBias, let scale = stdScale {
            result = (result - bias) * scale
        }
        trace?("features", result)
        return result
    }
}

private func maskedScatter(input: MLXArray, mask: MLXArray, source: MLXArray) throws -> MLXArray {
    let inputShape = input.shape
    let inputFlat = input.flattened()
    let maskFlat = mask.flattened()
    let sourceFlat = source.flattened()

    let maskValues = maskFlat.asArray(Bool.self)
    let positions = maskValues.enumerated().compactMap { i, v in v ? UInt32(i) : nil }

    guard !positions.isEmpty else { return input }

    let posArray = MLXArray(positions)
    // Keep incompatible model and processor geometry recoverable.
    guard sourceFlat.shape[0] == posArray.shape[0] else {
        throw VLMError.processing(
            """
            Gemma4 maskedScatter: size mismatch between vision features and image token positions. \
            Vision features: \(sourceFlat.shape[0]), image positions: \(posArray.shape[0]). \
            Check that the prompt matches the processed media and the model's patch and pooling sizes.
            """)
    }
    inputFlat[posArray] = sourceFlat
    return inputFlat.reshaped(inputShape)
}

// MARK: - Gemma4 VLM

public class Gemma4: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_tower") private var visionTower: Gemma4VisionTower
    @ModuleInfo(key: "language_model") private var languageModel: Gemma4TextModel
    @ModuleInfo(key: "embed_vision") private var embedVision: Gemma4MultimodalEmbedder
    @ModuleInfo(key: "audio_tower") private var audioTower: Gemma4AudioModel?
    @ModuleInfo(key: "embed_audio") private var embedAudio: Gemma4MultimodalEmbedder?

    public let config: Gemma4Configuration
    /// The exact text tower owned by this VLM. Continuous Batching V2 uses
    /// this instance directly so multimodal serving never constructs a second
    /// language module or duplicates the checkpoint's resident weights.
    public var textModel: Gemma4TextModel { languageModel }
    public var vocabularySize: Int { config.textConfig.vocabSize }
    public var kvHeads: [Int] {
        let tc = config.textConfig
        return (0 ..< tc.numHiddenLayers).map { i in
            let lt = i < tc.layerTypes.count ? tc.layerTypes[i] : "sliding_attention"
            return lt == "full_attention"
                ? (tc.numGlobalKeyValueHeads ?? tc.numKeyValueHeads) : tc.numKeyValueHeads
        }
    }
    public var kvCacheStart: KVCacheStart { .deferred }

    public func newCache(parameters: GenerateParameters?) -> [any KVCache] {
        languageModel.newCache(parameters: parameters)
    }

    public init(_ config: Gemma4Configuration) {
        self.config = config
        _visionTower.wrappedValue = Gemma4VisionTower(config.visionConfig)
        _languageModel.wrappedValue = Gemma4TextModel(config.textConfig)
        _embedVision.wrappedValue = Gemma4MultimodalEmbedder(
            embeddingDim: config.visionConfig.hiddenSize,
            textHiddenSize: config.textConfig.hiddenSize,
            eps: config.visionConfig.rmsNormEps)
        if let audioConfig = config.audioConfig {
            _audioTower.wrappedValue = Gemma4AudioModel(config: audioConfig)
            _embedAudio.wrappedValue = Gemma4MultimodalEmbedder(
                embeddingDim: audioConfig.outputProjectionDimensions,
                textHiddenSize: config.textConfig.hiddenSize,
                eps: audioConfig.rmsNormEps)
        }
    }

    @_spi(GemmaEncoder) public func hiddenStates(_ input: LMInput) throws -> MLXArray {
        if input.image == nil, input.video == nil, input.audio == nil {
            let tokens =
                input.text.tokens.ndim == 1
                ? input.text.tokens.expandedDimensions(axis: 0)
                : input.text.tokens
            return languageModel.model(tokens, cache: nil)
        }
        let (emb, visualTokenMask) = try multimodalEmbeddings(input)
        return languageModel.model(
            input.text.tokens, cache: nil, inputEmbedding: emb,
            imageTokenMask: visualTokenMask)
    }

    private func multimodalEmbeddings(
        _ input: LMInput
    ) throws -> (emb: MLXArray, visualTokenMask: MLXArray?) {
        var emb = languageModel.scaledInputEmbeddings(input.text.tokens)
        var visualTokenMask: MLXArray? = nil

        if let pixels = input.image?.pixels {
            let imgFeatures = encodeVisionFeatures(
                pixels: pixels,
                frames: input.image?.frames,
                outputLengths: input.image?.outputLengths,
                dtype: emb.dtype)
            let imgMask = MLX.equal(input.text.tokens, MLXArray(Int32(config.imageTokenId)))
            let imgMaskExp = MLX.broadcast(expandedDimensions(imgMask, axis: -1), to: emb.shape)
            emb = try maskedScatter(input: emb, mask: imgMaskExp, source: imgFeatures)
            visualTokenMask = imgMask
        }

        if let videoPixels = input.video?.pixels, let videoTokenId = config.videoTokenId {
            let vidFeatures = encodeVisionFeatures(
                pixels: videoPixels, frames: input.video?.frames, dtype: emb.dtype, isVideo: true)
            let vidMask = MLX.equal(input.text.tokens, MLXArray(Int32(videoTokenId)))
            let vidMaskExp = MLX.broadcast(expandedDimensions(vidMask, axis: -1), to: emb.shape)
            emb = try maskedScatter(input: emb, mask: vidMaskExp, source: vidFeatures)
            visualTokenMask = visualTokenMask.map { logicalOr($0, vidMask) } ?? vidMask
        }

        if let audio = input.audio {
            guard let audioTower, let embedAudio, let audioTokenId = config.audioTokenId else {
                throw VLMError.processing("Audio input was provided, but audio_config is missing.")
            }
            let features = audio.features.ndim == 2
                ? audio.features.expandedDimensions(axis: 0) : audio.features
            guard features.ndim == 3, features.dim(1) > 0,
                features.dim(2) == audioTower.config.subsamplingConvChannels[0]
            else {
                throw VLMError.processing("Gemma4 audio features have an invalid shape.")
            }
            let frameShape = [features.dim(0), features.dim(1)]
            let mask = audio.mask.map { $0.ndim == 1 ? $0.expandedDimensions(axis: 0) : $0 }
                ?? MLXArray.ones(frameShape, dtype: .bool)
            guard mask.shape == frameShape else {
                throw VLMError.processing("Gemma4 audio mask has an invalid shape.")
            }
            let (encodings, subsampledMask) = audioTower(encodings: features, mask: mask)
            let audioFeatures = embedAudio(encodings)
            let compact = gemma4CompactPrefixRows(features: audioFeatures, validMask: subsampledMask)
                .asType(emb.dtype)
            let audioMask = MLX.equal(input.text.tokens, MLXArray(Int32(audioTokenId)))
            let audioMaskExp = MLX.broadcast(expandedDimensions(audioMask, axis: -1), to: emb.shape)
            emb = try maskedScatter(input: emb, mask: audioMaskExp, source: compact)
        }
        return (emb, visualTokenMask)
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let typedCache = castCache(cache)

        // Text-only fast path: run chunked prefill directly through the text
        // tower instead of materializing a full [1, L, hidden] embedding tensor
        // and running all 30k-60k tokens in one forward pass (which spikes
        // Metal allocations past 200 GB and exhausts macOS VM compressor
        // segments).
        if input.image == nil, input.video == nil, input.audio == nil,
            config.textConfig.useBidirectionalAttention != "all"
        {
            let y = gemma4TextOnlyPromptTokens(input).expandedDimensions(axis: 0)
            let totalPositions = y.dim(1)
            let stepSize = prefill.resolvedStepSize()
            if totalPositions <= stepSize || prefill.chunking == .unchunked {
                let out = languageModel(y, cache: typedCache)
                prefill.progress?(totalPositions, totalPositions)
                return .logits(.init(logits: out))
            }
            let processed = try prefill.forEachChunk(total: totalPositions) { range in
                _ = languageModel(y[0..., range], cache: typedCache)
                // Evaluate each prefill chunk synchronously before allocating
                // the next so transient attention/MoE buffers are reclaimed per
                // 512-token slice rather than stacking across the whole prompt.
                eval(cache)
                if Memory.cacheMemory > Memory.cacheLimit {
                    Memory.clearCache()
                }
            }
            let out = languageModel(y[0..., processed...], cache: typedCache)
            prefill.progress?(totalPositions, totalPositions)
            return .logits(.init(logits: out))
        }

        let (emb, visualTokenMask) = try multimodalEmbeddings(input)

        let totalPositions = input.text.tokens.dim(-1)
        if config.textConfig.useBidirectionalAttention != "all",
            totalPositions > prefill.resolvedStepSize(),
            prefill.chunking != .unchunked
        {
            let tokens2D =
                input.text.tokens.ndim == 1
                ? input.text.tokens.expandedDimensions(axis: 0)
                : input.text.tokens
            let emb2D = emb.ndim == 2 ? emb.expandedDimensions(axis: 0) : emb
            if let visualTokenMask {
                let mask2D =
                    visualTokenMask.ndim == 1
                    ? visualTokenMask.expandedDimensions(axis: 0)
                    : visualTokenMask
                let chunks = Self.multimodalPrefillChunks(
                    visualMask: mask2D,
                    totalPositions: totalPositions,
                    stepSize: prefill.resolvedStepSize()
                )
                if chunks.count > 1 {
                    for chunk in chunks.dropLast() {
                        try Task.checkCancellation()
                        let range = chunk.start ..< chunk.end
                        _ = languageModel(
                            tokens2D[0..., range],
                            inputEmbedding: emb2D[0..., range, 0...],
                            cache: typedCache,
                            imageTokenMask: chunk.hasVisual ? mask2D[0..., range] : nil)
                        eval(cache)
                        if Memory.cacheMemory > Memory.cacheLimit {
                            Memory.clearCache()
                        }
                        prefill.progress?(chunk.end, totalPositions)
                    }
                    let tail = chunks.last!
                    let tailRange = tail.start ..< tail.end
                    let out = languageModel(
                        tokens2D[0..., tailRange],
                        inputEmbedding: emb2D[0..., tailRange, 0...],
                        cache: typedCache,
                        imageTokenMask: tail.hasVisual ? mask2D[0..., tailRange] : nil)
                    prefill.progress?(totalPositions, totalPositions)
                    return .logits(.init(logits: out))
                }
            } else {
                let processed = try prefill.forEachChunk(total: totalPositions) { range in
                    _ = languageModel(
                        tokens2D[0..., range],
                        inputEmbedding: emb2D[0..., range, 0...],
                        cache: typedCache,
                        imageTokenMask: nil)
                    eval(cache)
                    if Memory.cacheMemory > Memory.cacheLimit {
                        Memory.clearCache()
                    }
                }
                let out = languageModel(
                    tokens2D[0..., processed...],
                    inputEmbedding: emb2D[0..., processed..., 0...],
                    cache: typedCache,
                    imageTokenMask: nil)
                prefill.progress?(totalPositions, totalPositions)
                return .logits(.init(logits: out))
            }
        }

        let out = languageModel(
            input.text.tokens, inputEmbedding: emb, cache: typedCache,
            imageTokenMask: visualTokenMask)
        prefill.progress?(totalPositions, totalPositions)
        return .logits(.init(logits: out))
    }

    struct MultimodalPrefillChunk: Equatable {
        let start: Int
        let end: Int
        let hasVisual: Bool
    }

    /// Partition a multimodal sequence into prefill chunks of ~`stepSize`
    /// without ever splitting a contiguous visual-token span across two chunks.
    /// Gemma-4's blockwise bidirectional vision attention operates within each
    /// contiguous visual block, so keeping every block whole inside one chunk
    /// preserves exact numerical equivalence with single-pass prefill while
    /// bounding peak Metal attention/MoE memory.
    static func multimodalPrefillChunks(
        visualMask: MLXArray,
        totalPositions: Int,
        stepSize: Int
    ) -> [MultimodalPrefillChunk] {
        guard totalPositions > 0 else { return [] }
        let collapsed = visualMask.dim(0) == 1 ? visualMask[0] : visualMask.any(axis: 0)
        let flags = collapsed.asArray(Bool.self)
        guard flags.count == totalPositions else {
            return [.init(start: 0, end: totalPositions, hasVisual: true)]
        }
        return multimodalPrefillChunks(flags: flags, stepSize: stepSize)
    }

    static func multimodalPrefillChunks(
        flags: [Bool],
        stepSize: Int
    ) -> [MultimodalPrefillChunk] {
        let total = flags.count
        guard total > 0 else { return [] }
        let step = max(1, stepSize)
        var chunks: [MultimodalPrefillChunk] = []
        var start = 0
        while start < total {
            var end = min(start + step, total)
            if end < total, flags[end - 1], flags[end] {
                while end < total && flags[end] {
                    end += 1
                }
            }
            var hasVisual = false
            for idx in start ..< end where flags[idx] {
                hasVisual = true
                break
            }
            chunks.append(.init(start: start, end: end, hasVisual: hasVisual))
            start = end
        }
        return chunks
    }

    /// Encode one batch of images / video frames through the vision tower and
    /// project into the text embedding space. Each frame is sliced to its real
    /// dimensions stored in `frames`. The real pooled grid determines the number
    /// of soft tokens for each image or video frame.
    private func encodeVisionFeatures(
        pixels: MLXArray,
        frames: [THW]?,
        outputLengths: [Int]? = nil,
        dtype: DType,
        isVideo: Bool = false
    ) -> MLXArray {
        let featuresList = visionFeatureList(
            pixels: pixels,
            frames: frames,
            outputLengths: outputLengths,
            isVideo: isVideo)
        return (featuresList.count == 1 ? featuresList[0] : concatenated(featuresList, axis: 1))
            .asType(dtype)
    }

    /// Shared tower + projector loop: one `[1, softTokens, textHidden]` array
    /// per image / video frame, in the projector's native dtype (callers cast).
    /// Split out of `encodeVisionFeatures` so the external per-image seam
    /// (`perImageVisionFeatures`) reuses exactly the arrays `prepare` scatters.
    private func visionFeatureList(
        pixels: MLXArray,
        frames: [THW]?,
        outputLengths: [Int]? = nil,
        isVideo: Bool
    ) -> [MLXArray] {
        let B = pixels.dim(0)
        var featuresList = [MLXArray]()
        featuresList.reserveCapacity(B)
        let p = config.visionConfig.patchSize
        let poolSq = config.visionConfig.poolingKernelSize * config.visionConfig.poolingKernelSize
        func gridOutputLength(h: Int, w: Int) -> Int {
            max(1, ((h / p) * (w / p)) / max(1, poolSq))
        }
        func resolvedOutputLength(index: Int, h: Int, w: Int) -> Int {
            let grid = gridOutputLength(h: h, w: w)
            if isVideo { return grid }
            if let outputLengths, index < outputLengths.count {
                return max(outputLengths[index], grid)
            }
            return max(config.visionConfig.defaultOutputLength, grid)
        }
        for i in 0 ..< B {
            // Extract each frame at its original dimensions (stored in frames)
            // to avoid processing zero-padded regions through the vision tower.
            if let frames, i < frames.count {
                let h = frames[i].h
                let w = frames[i].w
                let single = pixels[i, 0..., ..<h, ..<w].expandedDimensions(axis: 0)
                let outLen = resolvedOutputLength(index: i, h: h, w: w)
                featuresList.append(embedVision(visionTower(single, outputLength: outLen)))
            } else {
                let single = pixels[i].expandedDimensions(axis: 0)
                let outLen = resolvedOutputLength(index: i, h: pixels.dim(2), w: pixels.dim(3))
                featuresList.append(embedVision(visionTower(single, outputLength: outLen)))
            }
        }
        return featuresList
    }

    private func castCache(_ cache: [any KVCache]) -> [KVCache]? {
        guard !cache.isEmpty else { return nil }
        return cache.map { $0 }
    }

    private func castCache(_ cache: [any KVCache]?) -> [KVCache]? {
        guard let cache else { return nil }
        return castCache(cache)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: castCache(cache))
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var normalized = [String: MLXArray]()
        for (k, v) in weights {
            var nk = k
            var value = v
            if nk.hasPrefix("model.") { nk = String(nk.dropFirst("model.".count)) }
            if audioTower == nil, nk.hasPrefix("audio_tower.") || nk.hasPrefix("embed_audio.") {
                continue
            }
            let isClippedAudio =
                nk.hasPrefix("audio_tower.") && config.audioConfig?.useClippedLinears == true
            let isVisionWeight = nk.hasPrefix("vision_tower.")
            let isClippedVision =
                config.visionConfig.useClippedLinears && nk.hasPrefix("vision_tower.encoder.")
            if !isClippedAudio, !isClippedVision,
                nk.contains("input_min") || nk.contains("input_max") || nk.contains("output_min")
                    || nk.contains("output_max")
            {
                continue
            }
            if nk.contains("rotary_emb") { continue }
            // Remap language_model keys to include model. prefix — EXCEPT
            // `language_model.lm_head.*`. The untied head lives directly
            // under `Gemma4TextModel` at `language_model.lm_head`, not under
            // its inner `model` module. The vocab-trim loop below keeps the
            // same boundary.
            if nk.hasPrefix("language_model.") && !nk.hasPrefix("language_model.model.")
                && !nk.hasPrefix("language_model.lm_head")
            {
                nk = "language_model.model." + String(nk.dropFirst("language_model.".count))
            }
            if nk.contains(".switch_mlp.") {
                nk = nk.replacingOccurrences(of: ".switch_mlp.", with: ".experts.switch_glu.")
            }
            // Some unclipped checkpoints still wrap their projection weights under .linear.
            if isVisionWeight && !isClippedVision && nk.contains(".linear.") {
                nk = nk.replacingOccurrences(of: ".linear.", with: ".")
            }
            if nk.hasPrefix("audio_tower."), nk.hasSuffix(".conv.weight"), value.ndim == 4 {
                let alreadyMLX =
                    value.dim(0) >= value.dim(1)
                    && value.dim(1) == value.dim(2)
                if !alreadyMLX {
                    value = value.transposed(0, 2, 3, 1)
                }
            } else if nk.hasPrefix("audio_tower."), nk.hasSuffix("depthwise_conv1d.weight"),
                value.ndim == 3, value.dim(-1) != 1
            {
                value = value.swappedAxes(1, 2)
            }
            normalized[nk] = value
        }

        // Keep vision tensors outside the text sanitizer: vision layer names
        // also contain `layers.N.self_attn` and must never be interpreted as
        // Gemma 4 language-layer indices. Language tensors retain their
        // `language_model.` ownership prefix in the VLM module tree.
        let textWeights = normalized.filter { $0.key.hasPrefix("language_model.") }
        var p = normalized.filter { !$0.key.hasPrefix("language_model.") }
        for (k, v) in languageModel.sanitize(weights: textWeights) {
            p[k] = v
        }
        let ev = config.textConfig.vocabSize
        for k in [
            "language_model.model.embed_tokens.weight", "language_model.model.embed_tokens.scales",
            "language_model.model.embed_tokens.biases", "language_model.lm_head.weight",
            "language_model.lm_head.scales", "language_model.lm_head.biases",
        ] {
            if let w = p[k], w.dim(0) != ev { p[k] = w[0 ..< ev] }
        }
        return p
    }
}

extension Gemma4: LoRAModel {
    public var loraLayers: [Module] { languageModel.decoderLayers }
}

// MARK: - External vision-embedding seam (CBv2 multimodal prefill)

extension Gemma4 {
    /// The token id every image soft-token position carries in the tokenized
    /// prompt (`image_token_id`). The processor writes one per pooled cell
    /// between the image's `boi` and `eoi` delimiters.
    /// External engines locate the per-image placeholder runs with it.
    public var imagePlaceholderTokenId: Int { config.imageTokenId }

    /// Per-image soft-token embeddings — the EXACT arrays `prepare` scatters
    /// over the image placeholder positions (vision tower + multimodal
    /// projector, `embedVision(visionTower(frame))`): one
    /// `[1, softTokens, textHidden]` array per image, in the text embedding
    /// space and the language model's token-embedding dtype (matching
    /// `prepare`'s `emb.dtype`).
    ///
    /// This is the seam external continuous-batching engines (CBv2
    /// multimodal prefill) use to precompute the embeddings they splice at
    /// the placeholder spans; `prepare` itself is unchanged and shares the
    /// same private loop, so the two paths cannot drift.
    public func perImageVisionFeatures(
        pixels: MLXArray,
        frames: [THW]?,
        outputLengths: [Int]? = nil
    ) -> [MLXArray] {
        // Same dtype resolution as `prepare`: the token-embedding output
        // dtype (dtype/shape are lazy graph metadata — nothing evaluates).
        let dtype = languageModel.scaledInputEmbeddings(
            MLXArray([Int32(0)]).reshaped([1, 1])
        ).dtype
        return visionFeatureList(
            pixels: pixels,
            frames: frames,
            outputLengths: outputLengths,
            isVideo: false
        ).map { $0.asType(dtype) }
    }

    /// The token id every VIDEO soft-token position carries in the tokenized
    /// prompt (`video_token_id`, default 258_884 — the processor emits one
    /// delimited `timestamp + boi + <placeholder>×count + eoi` block of these
    /// per sampled frame). External engines locate the per-frame placeholder
    /// runs with it. nil mirrors a config that explicitly disables video.
    public var videoPlaceholderTokenId: Int? { config.videoTokenId }

    /// Per-FRAME soft-token embeddings for a sampled video — the EXACT
    /// arrays `prepare` scatters over the video placeholder positions: the
    /// mirror of `perImageVisionFeatures` with the VIDEO patch budget
    /// (`isVideo` selects the per-frame, data-driven output length derived
    /// from the video-budget-resized grid — ~70 soft tokens per frame vs 280
    /// per image). One `[1, softTokens, textHidden]` array per frame, in the
    /// language model's token-embedding dtype (matching `prepare`'s
    /// `emb.dtype`). Shares the same private tower loop as `prepare`, so the
    /// two paths cannot drift.
    public func perVideoFrameVisionFeatures(pixels: MLXArray, frames: [THW]?) -> [MLXArray] {
        let dtype = languageModel.scaledInputEmbeddings(
            MLXArray([Int32(0)]).reshaped([1, 1])
        ).dtype
        return visionFeatureList(pixels: pixels, frames: frames, isVideo: true)
            .map { $0.asType(dtype) }
    }
}

// MARK: - Processor

/// Nested `video_processor` sub-config from `preprocessor_config.json`. Gemma4
/// ships a separate, lower per-frame soft-token budget for video than for images
/// (`video_processor.max_soft_tokens` ~70 vs the image `max_soft_tokens` 280).
private struct Gemma4VideoProcessorConfiguration: Codable {
    let maxSoftTokens: Int?
    enum CodingKeys: String, CodingKey {
        case maxSoftTokens = "max_soft_tokens"
    }
}

public struct Gemma4ProcessorConfiguration: Codable, Sendable {
    public let processorClass: String
    public let patchSize: Int
    public let maxSoftTokens: Int
    public let videoMaxSoftTokens: Int
    public let poolingKernelSize: Int
    public let imageSeqLength: Int
    public let audioSeqLength: Int
    public let audioTokenId: Int
    public let boaTokenId: Int
    public let eoaTokenId: Int
    public let audioSampleRate: Int
    // Gemma4 wraps every image / video-frame soft-token block with begin-of-image
    // (boi) and end-of-image (eoi) delimiter tokens, matching the Python
    // processor. These are ordinary vocab tokens (embedded normally, attended
    // causally) — they are NOT image/video soft tokens, so they do not affect the
    // maskedScatter count or the bidirectional visual-span mask.
    public let boiTokenId: Int
    public let eoiTokenId: Int?
    /// Read by upstream's `EmbeddingGemma2`, which refuses checkpoints that normalize.
    public let doNormalize: Bool

    enum CodingKeys: String, CodingKey {
        case processorClass = "processor_class"
        case patchSize = "patch_size"
        case maxSoftTokens = "max_soft_tokens"
        case poolingKernelSize = "pooling_kernel_size"
        case imageSeqLength = "image_seq_length"
        case audioSeqLength = "audio_seq_length"
        case audioTokenId = "audio_token_id"
        case boaTokenId = "boa_token_id"
        case eoaTokenId = "eoa_token_id"
        case audioSampleRate = "audio_sampling_rate"
        case boiTokenId = "boi_token_id"
        case eoiTokenId = "eoi_token_id"
        case doNormalize = "do_normalize"
    }

    /// `do_normalize` nested under `image_processor` in processor_config.json.
    private enum ImageProcessorTopKeys: String, CodingKey {
        case imageProcessor = "image_processor"
    }

    private struct ImageProcessorNormalization: Decodable {
        let doNormalize: Bool?

        enum CodingKeys: String, CodingKey {
            case doNormalize = "do_normalize"
        }
    }

    // `video_processor` is a nested block, so it is read via its own keyed
    // container below rather than the main `CodingKeys`. `videoMaxSoftTokens` is
    // therefore decoded separately and intentionally omitted from `CodingKeys`
    // (the synthesized Encodable simply skips it; this config is decode-only in
    // practice). Mirrors the `TopKeys`/`rope_parameters` pattern in
    // `Gemma4VisionConfig`.
    enum VideoProcessorTopKeys: String, CodingKey {
        case videoProcessor = "video_processor"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        processorClass =
            try c.decodeIfPresent(String.self, forKey: .processorClass) ?? "Gemma4Processor"
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
        maxSoftTokens = try c.decodeIfPresent(Int.self, forKey: .maxSoftTokens) ?? 280
        // Video frames use the nested `video_processor.max_soft_tokens` budget (~70),
        // not the image `max_soft_tokens` (280). Tolerate the key being absent or a
        // non-dict so text/image-only configs keep loading.
        var decodedVideoSoftTokens: Int? = nil
        if let vc = try? decoder.container(keyedBy: VideoProcessorTopKeys.self),
            let videoSub = try? vc.decodeIfPresent(
                Gemma4VideoProcessorConfiguration.self, forKey: .videoProcessor)
        {
            decodedVideoSoftTokens = videoSub.maxSoftTokens
        }
        videoMaxSoftTokens = decodedVideoSoftTokens ?? 70
        poolingKernelSize = try c.decodeIfPresent(Int.self, forKey: .poolingKernelSize) ?? 3
        imageSeqLength = try c.decodeIfPresent(Int.self, forKey: .imageSeqLength) ?? 280
        audioSeqLength = try c.decodeIfPresent(Int.self, forKey: .audioSeqLength) ?? 750
        audioTokenId = try c.decodeIfPresent(Int.self, forKey: .audioTokenId) ?? 258_881
        boaTokenId = try c.decodeIfPresent(Int.self, forKey: .boaTokenId) ?? 256_000
        eoaTokenId = try c.decodeIfPresent(Int.self, forKey: .eoaTokenId) ?? 258_883
        audioSampleRate = try c.decodeIfPresent(Int.self, forKey: .audioSampleRate) ?? 16_000
        boiTokenId = try c.decodeIfPresent(Int.self, forKey: .boiTokenId) ?? 255_999
        eoiTokenId = try c.decodeIfPresent(Int.self, forKey: .eoiTokenId) ?? 258_882
        let nested = try? decoder.container(keyedBy: ImageProcessorTopKeys.self)
            .decodeIfPresent(ImageProcessorNormalization.self, forKey: .imageProcessor)
        doNormalize =
            try c.decodeIfPresent(Bool.self, forKey: .doNormalize)
            ?? nested?.doNormalize ?? false
    }

    /// Soft tokens the vision tower produces for an image of the given
    /// (already resized) pixel dimensions.
    public func softTokenCount(height: Int, width: Int) -> Int {
        ((height / patchSize) * (width / patchSize)) / (poolingKernelSize * poolingKernelSize)
    }

    /// Resolve a per-image soft-token budget from an OpenAI `detail` hint.
    /// `"high"` / `"original"` raises the ceiling to 560 soft tokens; `"low"`
    /// lowers it to 140; omitted / `"auto"` preserves `maxSoftTokens` (280).
    public func imageSoftTokenBudget(forDetail detail: String?) -> Int {
        switch detail?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "high", "original":
            return max(maxSoftTokens, 560)
        case "low":
            return min(maxSoftTokens, 140)
        default:
            return maxSoftTokens
        }
    }

    /// Aspect-ratio preserving size aligned to the pooling grid and budget.
    public func aspectPreservingTargetSize(for imageSize: CGSize, budget: Int? = nil) -> CGSize {
        Self.aspectPreservingTargetSize(
            for: imageSize, maxSoftTokens: budget ?? maxSoftTokens, patchSize: patchSize,
            poolingKernelSize: poolingKernelSize)
    }

    static func aspectPreservingTargetSize(
        for imageSize: CGSize, maxSoftTokens: Int, patchSize: Int, poolingKernelSize: Int
    ) -> CGSize {
        let kernelArea = poolingKernelSize * poolingKernelSize
        let maxPatches = maxSoftTokens * kernelArea
        let sideMultiple = poolingKernelSize * patchSize
        let height = Double(imageSize.height)
        let width = Double(imageSize.width)

        let targetPixels = Double(maxPatches * patchSize * patchSize)
        let factor = (targetPixels / max(height * width, 1)).squareRoot()
        var targetHeight = Int((factor * height / Double(sideMultiple)).rounded(.down))
        var targetWidth = Int((factor * width / Double(sideMultiple)).rounded(.down))

        let maxSideLength = maxSoftTokens
        if targetHeight == 0 {
            targetHeight = 1
            targetWidth = min(Int((width / max(height, 1)).rounded(.down)), maxSideLength)
            targetWidth = max(targetWidth, 1)
        } else if targetWidth == 0 {
            targetWidth = 1
            targetHeight = min(Int((height / max(width, 1)).rounded(.down)), maxSideLength)
            targetHeight = max(targetHeight, 1)
        }

        return CGSize(
            width: targetWidth * sideMultiple, height: targetHeight * sideMultiple)
    }
}

/// Gemma4-specific chat message generator. Unlike `Qwen2VLMessageGenerator`,
/// Gemma4's chat template expects SYSTEM messages as a plain string `content`
/// (the template folds the system text into the first user turn); only the
/// non-system turns carry typed multimodal content arrays. Reusing Qwen2VL's
/// generator emits a typed array for the system role too, which renders malformed
/// Gemma4 prompts. Modality order is images, then videos, then text — matching the
/// HF Gemma4 chat template / processor. (PR #56's vMLX decode port dropped this;
/// `UserInputTests.testGemma4Conversion*` still pin the plain-string-system
/// contract, so they reference this type.)
public struct Gemma4MessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var dictionary: MLXLMCommon.Message
        if message.role == .system {
            dictionary = [
                "role": message.role.rawValue,
                "content": message.content,
            ]
        } else {
            var parts = contentParts(for: message, layout: .imagesThenVideosThenText)
            let insertion = parts.last?["type"] == "text" ? parts.count - 1 : parts.count
            parts.insert(contentsOf: message.audios.map { _ in ["type": "audio"] }, at: insertion)
            dictionary = ["role": message.role.rawValue, "content": parts]
        }
        addToolMetadata(to: &dictionary, for: message)
        return dictionary
    }
}

public struct Gemma4Processor: UserInputProcessor {
    private let config: Gemma4ProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: Gemma4ProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    /// Resize a single image/frame to Gemma4's soft-token budget and convert it
    /// to the sRGB tone curve the vision tower was trained on (PIL/Python
    /// default). Shared by the image and video paths so frames go through the
    /// exact same pipeline.
    private func resizedSRGB(from ci: CIImage, maxSoftTokens: Int? = nil) throws -> CIImage {
        let (height, width) = try gemma4IntExtent(ci.extent.size)
        let size = config.aspectPreservingTargetSize(
            for: CGSize(width: width, height: height), budget: maxSoftTokens)
        let resized = MediaProcessing.resampleBicubic(ci, to: size)
        return MediaProcessing.inSRGBToneCurveSpace(resized)
    }

    /// Resize + convert one image/frame to a `[1, C, H, W]` (NCHW) pixel tensor
    /// with float values in `[0, 1]`.
    private func resizedPixels(from ci: CIImage, maxSoftTokens: Int? = nil) throws -> MLXArray {
        MediaProcessing.asMLXArray(try resizedSRGB(from: ci, maxSoftTokens: maxSoftTokens))
    }

    /// Pack per-image/per-frame `[1, C, H, W]` tensors into one flat batch and
    /// record each one's real (un-padded) size in `frames`, so the vision tower
    /// processes each at its original size. Shorter tensors are zero-padded up to
    /// the batch max so they can share a single storage tensor.
    private func packFrames(_ arrays: [MLXArray]) -> (pixels: MLXArray, frames: [THW]) {
        let sizes = arrays.map { THW(1, $0.dim(2), $0.dim(3)) }
        if arrays.count == 1 { return (arrays[0], sizes) }
        let maxH = arrays.map { $0.dim(2) }.max()!
        let maxW = arrays.map { $0.dim(3) }.max()!
        let stored = arrays.map { arr -> MLXArray in
            let h = arr.dim(2)
            let w = arr.dim(3)
            if h == maxH && w == maxW { return arr }
            return MLX.padded(arr, widths: [[0, 0], [0, 0], [0, maxH - h], [0, maxW - w]])
        }
        return (concatenated(stored), sizes)
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Gemma4MessageGenerator().generate(from: input)
        var tokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)

        // ── Images ── each image is resized independently (aspect-ratio
        // preserving) and stored as a flat `[N, C, H, W]` batch indexed by
        // `frames`; the vision tower processes each at its real, un-padded size.
        var processedImage: LMInput.ProcessedImage?
        var imageSoftTokenCounts: [Int] = []
        if !input.images.isEmpty {
            let budgets = input.images.map { config.imageSoftTokenBudget(forDetail: $0.detail) }
            let arrays = try zip(input.images, budgets).map { image, budget in
                try resizedPixels(from: image.asCIImage(), maxSoftTokens: budget)
            }
            let packed = packFrames(arrays)
            processedImage = LMInput.ProcessedImage(
                pixels: packed.pixels,
                frames: packed.frames,
                outputLengths: budgets)
            imageSoftTokenCounts = packed.frames.map {
                config.softTokenCount(height: $0.h, width: $0.w)
            }
        }

        // ── Videos ── frames are sampled (~32 spread uniformly across the whole
        // clip, matching the Python Gemma4VideoProcessor) and resized with the
        // lower per-frame VIDEO soft-token budget (`video_processor.max_soft_tokens`,
        // ~70) rather than the image budget (280), then stored the same flat way.
        // Per-frame timestamps (seconds) are captured for the `mm:ss` prompt prefix
        // (HF `Gemma4Processor.replace_video_token`); the per-video soft-token count
        // is data-driven from the resized frame grid so it matches the vision tower's
        // pooled output exactly.
        var processedVideo: LMInput.ProcessedVideo?
        var videoTimestamps: [[Double]] = []
        var videoSoftTokenCounts: [Int] = []
        if !input.videos.isEmpty {
            var frames: [MLXArray] = []
            let poolSq = config.poolingKernelSize * config.poolingKernelSize
            for video in input.videos {
                let sequence = try await MediaProcessing.asProcessedSequence(
                    video, targetFPS: { duration in 32.0 / max(duration.seconds, 1.0) },
                    maxFrames: 32
                ) { frame in
                    VideoFrame(
                        frame: try resizedSRGB(
                            from: frame.frame, maxSoftTokens: config.videoMaxSoftTokens),
                        timeStamp: frame.timeStamp)
                }
                videoTimestamps.append(
                    sequence.timestamps.map { $0.seconds.isFinite ? $0.seconds : 0 })
                // All frames of one video share the same resized size, so the
                // per-frame soft-token count is uniform; derive it from the first
                // frame's grid (`(h/patch)*(w/patch)/pool^2`), matching the model's
                // `videoOutputLength` and the placeholder expansion below.
                if let first = sequence.frames.first {
                    let h = first.dim(2)
                    let w = first.dim(3)
                    videoSoftTokenCounts.append(
                        max(1, ((h / config.patchSize) * (w / config.patchSize)) / max(1, poolSq)))
                } else {
                    videoSoftTokenCounts.append(config.videoMaxSoftTokens)
                }
                frames.append(contentsOf: sequence.frames)
            }
            if !frames.isEmpty {
                let packed = packFrames(frames)
                processedVideo = LMInput.ProcessedVideo(
                    pixels: packed.pixels, frames: packed.frames)
            }
        }

        // ── Expand placeholders into delimited soft-token blocks ──
        // Gemma4 represents each image / video frame as `boi + soft_token*count +
        // eoi`. The resized grid determines the count for each image or frame.
        // Video blocks also carry an ordinary `mm:ss` timestamp prefix.
        //
        // `convertTokenToId` is used rather than `encode("<|image|>").last` so the
        // lookup goes straight through the tokenizer's special-token map and never
        // picks up an appended BOS/EOS — `encode(text:)` defaults to
        // `addSpecialTokens: true`, which on some tokenizers prepends BOS. The
        // numeric fallbacks cover tokenizers that don't expose the placeholders as
        // addable special tokens.
        if processedImage != nil || processedVideo != nil {
            let imgId = tokenizer.convertTokenToId("<|image|>") ?? 258_880
            let vidId = tokenizer.convertTokenToId("<|video|>") ?? 258_884
            if processedImage != nil,
                tokens.filter({ $0 == imgId }).count != imageSoftTokenCounts.count
            {
                throw VLMError.processing(
                    "Gemma4 image placeholder count does not match the supplied images.")
            }
            func appendBlock(_ acc: inout [Int], _ tokenId: Int, _ count: Int) {
                acc.append(config.boiTokenId)
                acc.append(contentsOf: Array(repeating: tokenId, count: count))
                if let eoi = config.eoiTokenId { acc.append(eoi) }
            }
            var expanded = [Int]()
            expanded.reserveCapacity(tokens.count)
            var imageIndex = 0
            var videoIndex = 0
            for t in tokens {
                if t == imgId, processedImage != nil {
                    appendBlock(&expanded, imgId, imageSoftTokenCounts[imageIndex])
                    imageIndex += 1
                } else if t == vidId, processedVideo != nil {
                    // One `mm:ss <boi> <|video|>*count <eoi>` block per sampled frame,
                    // joined by a space — mirrors HF Gemma4Processor.replace_video_token
                    // `" ".join("{ts} {boi}{video*n}{eoi}")`. The leading space on
                    // frames after the first reproduces that join separator. The mm:ss
                    // prefix is encoded as ordinary text tokens (addSpecialTokens:false
                    // so no BOS leaks in). One block per frame keeps the total video
                    // soft-token count equal to the vision features (frames == timestamps
                    // count); `count` is the per-frame video budget.
                    let timestamps =
                        videoIndex < videoTimestamps.count ? videoTimestamps[videoIndex] : []
                    let count =
                        videoIndex < videoSoftTokenCounts.count
                        ? videoSoftTokenCounts[videoIndex] : config.videoMaxSoftTokens
                    for (frameIdx, seconds) in timestamps.enumerated() {
                        let totalSeconds = max(0, Int(seconds.rounded(.towardZero)))
                        let tsString = String(
                            format: "%02d:%02d", totalSeconds / 60, totalSeconds % 60)
                        let prefix = (frameIdx == 0 ? "" : " ") + tsString + " "
                        expanded.append(
                            contentsOf: tokenizer.encode(text: prefix, addSpecialTokens: false))
                        appendBlock(&expanded, vidId, count)
                    }
                    videoIndex += 1
                } else {
                    expanded.append(t)
                }
            }
            tokens = expanded
        }

        var processedAudio: LMInput.ProcessedAudio?
        if !input.audios.isEmpty {
            guard tokens.filter({ $0 == config.audioTokenId }).count == input.audios.count else {
                throw VLMError.processing(
                    "Gemma4 audio placeholder count does not match the supplied audio clips.")
            }
            guard config.audioSampleRate > 0, config.audioSeqLength > 0,
                config.audioSeqLength <= Int.max / 4
            else {
                throw VLMError.processing("Gemma4 audio processor configuration is invalid.")
            }
            let extractor = Gemma4AudioFeatureExtractor(sampleRate: config.audioSampleRate)
            let maximumFrames = config.audioSeqLength * 4
            var processing = UserInput.AudioProcessing()
            processing.sampleRate = Double(config.audioSampleRate)
            var featureRows: [MLXArray] = []
            var maskRows: [MLXArray] = []
            var tokenCounts: [Int] = []
            for audio in input.audios {
                let waveform = try await audio.asMLXArray(processing: processing)
                var (features, mask) = extractor(waveform)
                if features.dim(1) > maximumFrames {
                    features = features[0..., ..<maximumFrames, 0...]
                    mask = mask[0..., ..<maximumFrames]
                }
                featureRows.append(features)
                maskRows.append(mask)
                let valid = mask.asType(.int32).sum().item(Int.self)
                guard valid > 0 else {
                    throw VLMError.processing(
                        "Audio input is too short to produce Gemma4 features.")
                }
                tokenCounts.append(Gemma4AudioFeatureExtractor.audioTokenCount(validFrames: valid))
            }
            let maxFrames = featureRows.map { $0.dim(1) }.max() ?? 0
            for index in featureRows.indices where featureRows[index].dim(1) < maxFrames {
                let padding = maxFrames - featureRows[index].dim(1)
                featureRows[index] = padded(
                    featureRows[index], widths: [0, .init((0, padding)), 0])
                maskRows[index] = padded(
                    maskRows[index].asType(.int32), widths: [0, .init((0, padding))]
                )
                .asType(.bool)
            }
            processedAudio = LMInput.ProcessedAudio(
                features: concatenated(featureRows, axis: 0), mask: concatenated(maskRows, axis: 0))
            var expanded: [Int] = []
            var audioIndex = 0
            for token in tokens {
                if token == config.audioTokenId {
                    let count = tokenCounts[audioIndex]
                    expanded.append(config.boaTokenId)
                    expanded.append(contentsOf: Array(repeating: config.audioTokenId, count: count))
                    expanded.append(config.eoaTokenId)
                    audioIndex += 1
                } else {
                    expanded.append(token)
                }
            }
            tokens = expanded
        }

        let pa = MLXArray(tokens).expandedDimensions(axis: 0)
        if processedImage == nil, processedVideo == nil, processedAudio == nil {
            // No mask: one unpadded sequence needs none, and a mask stops prompt-cache
            // reuse (upstream 77f4e031).
            return LMInput(tokens: pa)
        }
        return LMInput(
            text: .init(tokens: pa, mask: ones(like: pa).asType(.int8)),
            image: processedImage,
            video: processedVideo,
            audio: processedAudio)
    }
}

// MARK: - Upstream Gemma 4 text stack and Gemma 4 Unified (12B)

// The sections below come from upstream ml-explore/mlx-swift-lm. The fork's
// `Gemma4` VLM above keeps the MLXLLM text tower (`Gemma4TextModel`). The
// upstream text stack serves `Gemma4Unified` and the upstream assistant
// drafter (`Gemma4Assistant.swift`).

private enum Gemma4Error: LocalizedError {
    case multimodalTokenCountMismatch(kind: String, featureTokens: Int, promptTokens: Int)
    case imagePlaceholderMismatch(images: Int, placeholders: Int)

    var errorDescription: String? {
        switch self {
        case .multimodalTokenCountMismatch(let kind, let featureTokens, let promptTokens):
            return
                "Gemma4 \(kind) token count mismatch: encoder produced \(featureTokens) soft tokens, but the prompt contains \(promptTokens) \(kind) tokens."
        case .imagePlaceholderMismatch(let images, let placeholders):
            return
                "Gemma4 image placeholder mismatch: the request has \(images) images but the prompt contains at least \(placeholders) image placeholders."
        }
    }
}

private func gemma4BuildLayerTypes(hiddenLayers: Int, slidingWindowPattern: Int) -> [String] {
    let pattern =
        Array(repeating: "sliding_attention", count: max(slidingWindowPattern - 1, 0))
        + ["full_attention"]
    guard !pattern.isEmpty else { return Array(repeating: "full_attention", count: hiddenLayers) }
    var result: [String] = []
    result.reserveCapacity(hiddenLayers)
    while result.count < hiddenLayers {
        result.append(contentsOf: pattern)
    }
    return Array(result.prefix(hiddenLayers))
}

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
func gemma4DefaultTextRopeParameters() -> [String: [String: StringOrNumber]] {
    [
        "full_attention": [
            "partial_rotary_factor": .float(1.0),
            "rope_theta": .float(1_000_000.0),
            "rope_type": .string("proportional"),
        ],
        "sliding_attention": [
            "partial_rotary_factor": .float(1.0),
            "rope_theta": .float(10_000.0),
            "rope_type": .string("default"),
        ],
    ]
}

func gemma4MaskedScatter(
    inputTensor: MLXArray, mask: MLXArray, source: MLXArray
) -> MLXArray {
    let flattenedInput = inputTensor.flattened()
    let flattenedMask = mask.flattened().asArray(Bool.self)
    let flattenedSource = source.flattened()

    let targetIndices = flattenedMask.enumerated().compactMap { idx, value in
        value ? Int32(idx) : nil
    }
    guard !targetIndices.isEmpty else {
        return inputTensor
    }

    guard flattenedSource.dim(0) == targetIndices.count else {
        fatalError(
            "Masked scatter shape mismatch. source=\(flattenedSource.dim(0)) mask=\(targetIndices.count)"
        )
    }

    let result = flattenedInput
    result[MLXArray(targetIndices, [targetIndices.count])] = flattenedSource
    return result.reshaped(inputTensor.shape)
}

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
enum Gemma4SharedKVState {
    case regular(keys: MLXArray, values: MLXArray)
    case quantized(
        keys: (MLXArray, MLXArray, MLXArray?),
        values: (MLXArray, MLXArray, MLXArray?),
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    )

    var sequenceLength: Int {
        switch self {
        case .regular(let keys, _):
            return keys.dim(2)
        case .quantized(let keys, _, _, _, _):
            return keys.0.dim(-2)
        }
    }
}

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
func gemma4AdjustAttentionMask(
    _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
    keyLength: Int
) -> MLXFast.ScaledDotProductAttentionMaskMode {
    switch mask {
    case .array(let maskArray):
        let maskLength = maskArray.dim(-1)
        guard maskLength > keyLength else {
            return mask
        }
        let start = maskLength - keyLength
        return .array(maskArray[.ellipsis, start...])
    case .arrays, .causal, .none:
        return mask
    }
}

private func gemma4TokenTypeIds(
    inputIds: MLXArray,
    imageTokenId: Int?,
    videoTokenId: Int?,
    audioTokenId: Int?
) -> MLXArray {
    var tokenTypeIds = MLXArray.zeros(like: inputIds).asType(.int32)
    if let imageTokenId {
        tokenTypeIds = MLX.where(inputIds .== imageTokenId, MLXArray(1), tokenTypeIds)
    }
    if let videoTokenId {
        tokenTypeIds = MLX.where(inputIds .== videoTokenId, MLXArray(2), tokenTypeIds)
    }
    if let audioTokenId {
        tokenTypeIds = MLX.where(inputIds .== audioTokenId, MLXArray(3), tokenTypeIds)
    }
    return tokenTypeIds
}

private func gemma4TextOnlyPromptTokens(_ input: LMInput) -> MLXArray {
    let tokens = input.text.tokens
    if tokens.ndim == 2, tokens.dim(0) == 1 {
        return tokens[0]
    }
    if tokens.ndim == 1 {
        return tokens
    }
    return tokens.flattened()
}

private func gemma4PrepareTextOnly(
    _ input: LMInput,
    cache: [any KVCache],
    prefill: PrefillParameters,
    languageModel: Gemma4TextLanguageModel
) throws -> PrepareResult {
    let y = gemma4TextOnlyPromptTokens(input).expandedDimensions(axis: 0)
    let convertedCache = cache.map { $0 }
    let totalPositions = y.dim(1)

    let processed = try prefill.forEachChunk(total: totalPositions) { range in
        _ = languageModel(y[0..., range], cache: convertedCache)
        // Evaluate each prefill chunk synchronously before allocating the next:
        // asyncEval queues dozens of overlapping attention/MLP Metal graphs on
        // 30k-60k token prompts, causing >100 GB transient Metal spikes.
        eval(cache)
        if Memory.cacheMemory > Memory.cacheLimit {
            Memory.clearCache()
        }
    }
    let result = languageModel(y[0..., processed...], cache: convertedCache)
    prefill.progress?(totalPositions, totalPositions)
    return .logits(result)
}

private func gemma4BlockSequenceIdsForMask(_ tokenTypeIds: MLXArray) -> MLXArray {
    let isVision = (tokenTypeIds .== 1) | (tokenTypeIds .== 2)
    let sequenceLength = isVision.dim(1)
    guard sequenceLength > 0 else {
        return MLXArray.zeros(like: tokenTypeIds).asType(.int32) - 1
    }

    let previous =
        if sequenceLength == 1 {
            MLXArray.zeros(like: isVision)
        } else {
            concatenated(
                [
                    MLXArray.zeros(like: isVision[0..., ..<1]),
                    isVision[0..., ..<(sequenceLength - 1)],
                ],
                axis: 1
            )
        }
    let starts = isVision & logicalNot(previous)
    let groupIds = cumsum(starts.asType(.int32), axis: 1) - 1
    return MLX.where(isVision, groupIds, MLXArray.zeros(like: groupIds) - 1)
}

/// Let the new tokens of each vision block attend to each other in both directions.
///
/// `tokenTypeIds` covers only the new tokens. Cached keys get no block, so this is
/// right only when the cache does not end inside a vision block: an image's soft
/// tokens must all reach the model in one call.
func gemma4ApplyBlockwiseBidirectionalOverlay(
    _ mask: MLXFast.ScaledDotProductAttentionMaskMode,
    tokenTypeIds: MLXArray,
    sequenceLength: Int,
    cacheOffset: Int,
    windowSize: Int?
) -> MLXFast.ScaledDotProductAttentionMaskMode {
    let baseMask: MLXArray
    switch mask {
    case .array(let array):
        baseMask = array
    case .arrays(let arrays):
        guard let first = arrays.first else {
            return mask
        }
        baseMask = first
    case .causal:
        baseMask = createCausalMask(
            n: sequenceLength, offset: cacheOffset, windowSize: windowSize)
    case .none:
        baseMask = MLXArray.ones([sequenceLength, cacheOffset + sequenceLength], dtype: .bool)
    }

    // The cache sizes the key axis; a rotating cache can present fewer rows than its offset.
    let cachedLength = baseMask.dim(-1) - sequenceLength
    guard tokenTypeIds.dim(1) == sequenceLength, baseMask.dim(-2) == sequenceLength,
        cachedLength >= 0
    else {
        return mask
    }

    let blockSequenceIds = gemma4BlockSequenceIdsForMask(tokenTypeIds)
    let keyBlockIds =
        cachedLength == 0
        ? blockSequenceIds
        : concatenated(
            [
                MLXArray.zeros([blockSequenceIds.dim(0), cachedLength], dtype: .int32) - 1,
                blockSequenceIds,
            ], axis: 1)
    let queryBlocks = expandedDimensions(blockSequenceIds, axis: -1)
    let keyBlocks = expandedDimensions(keyBlockIds, axis: -2)
    let sameBlock = (queryBlocks .!= -1) & (queryBlocks .== keyBlocks)
    return .array(baseMask | expandedDimensions(sameBlock, axis: 1))
}

private func gemma4CompactPrefixRows(features: MLXArray, validMask: MLXArray) -> MLXArray {
    let maskRows = validMask.asArray(Bool.self)
    let batch = validMask.dim(0)
    let length = validMask.dim(1)
    var rows: [MLXArray] = []
    rows.reserveCapacity(batch)

    for batchIdx in 0 ..< batch {
        let start = batchIdx * length
        let count = maskRows[start ..< start + length].reduce(0) { $0 + ($1 ? 1 : 0) }
        if count > 0 {
            rows.append(features[batchIdx, ..<count, 0...])
        }
    }

    guard !rows.isEmpty else {
        return features.reshaped(-1, features.dim(-1))[..<0, 0...]
    }
    return concatenated(rows, axis: 0)
}
// MARK: - Configuration

public struct Gemma4TextConfiguration: Codable, Sendable {
    public let modelType: String
    public let hiddenSize: Int
    public let hiddenLayers: Int
    public let intermediateSize: Int
    public let attentionHeads: Int
    public let kvHeads: Int
    public let globalKVHeads: Int?
    public let headDim: Int
    public let globalHeadDim: Int
    public let vocabularySize: Int
    public let vocabularySizePerLayerInput: Int
    public let numKVSharedLayers: Int
    public let hiddenSizePerLayerInput: Int
    public let slidingWindow: Int
    public let slidingWindowPattern: Int
    public let maxPositionEmbeddings: Int
    public let rmsNormEps: Float
    public let ropeTraditional: Bool
    public let finalLogitSoftcapping: Float?
    public let useDoubleWideMLP: Bool
    public let enableMoEBlock: Bool
    public let numExperts: Int?
    public let topKExperts: Int?
    public let moeIntermediateSize: Int?
    public let attentionKEqV: Bool
    public let useBidirectionalAttention: String?
    public let layerTypes: [String]
    public let ropeParameters: [String: [String: StringOrNumber]]
    public let tieWordEmbeddings: Bool

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case globalKVHeads = "num_global_key_value_heads"
        case headDim = "head_dim"
        case globalHeadDim = "global_head_dim"
        case vocabularySize = "vocab_size"
        case vocabularySizePerLayerInput = "vocab_size_per_layer_input"
        case numKVSharedLayers = "num_kv_shared_layers"
        case hiddenSizePerLayerInput = "hidden_size_per_layer_input"
        case slidingWindow = "sliding_window"
        case slidingWindowPattern = "sliding_window_pattern"
        case maxPositionEmbeddings = "max_position_embeddings"
        case rmsNormEps = "rms_norm_eps"
        case ropeTraditional = "rope_traditional"
        case finalLogitSoftcapping = "final_logit_softcapping"
        case useDoubleWideMLP = "use_double_wide_mlp"
        case enableMoEBlock = "enable_moe_block"
        case numExperts = "num_experts"
        case topKExperts = "top_k_experts"
        case moeIntermediateSize = "moe_intermediate_size"
        case attentionKEqV = "attention_k_eq_v"
        case useBidirectionalAttention = "use_bidirectional_attention"
        case layerTypes = "layer_types"
        case ropeParameters = "rope_parameters"
        case tieWordEmbeddings = "tie_word_embeddings"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try c.decodeIfPresent(String.self, forKey: CodingKeys.modelType) ?? "gemma4_text"
        let isUnified = modelType == "gemma4_unified_text" || modelType == "gemma4_unified"
        hiddenSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.hiddenSize)
            ?? (isUnified ? 3840 : 1536)
        hiddenLayers =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.hiddenLayers)
            ?? (isUnified ? 48 : 35)
        intermediateSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.intermediateSize)
            ?? (isUnified ? 15_360 : 6144)
        attentionHeads =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.attentionHeads)
            ?? (isUnified ? 16 : 8)
        kvHeads =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.kvHeads) ?? (isUnified ? 8 : 1)
        globalKVHeads =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.globalKVHeads)
            ?? (isUnified ? 1 : nil)
        headDim = try c.decodeIfPresent(Int.self, forKey: CodingKeys.headDim) ?? 256
        globalHeadDim = try c.decodeIfPresent(Int.self, forKey: CodingKeys.globalHeadDim) ?? 512
        vocabularySize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.vocabularySize) ?? 262_144
        vocabularySizePerLayerInput =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.vocabularySizePerLayerInput)
            ?? vocabularySize
        numKVSharedLayers =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.numKVSharedLayers)
            ?? (isUnified ? 0 : 20)
        hiddenSizePerLayerInput =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.hiddenSizePerLayerInput)
            ?? (isUnified ? 0 : 256)
        slidingWindow =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.slidingWindow)
            ?? (isUnified ? 1024 : 512)
        slidingWindowPattern =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.slidingWindowPattern)
            ?? (isUnified ? 6 : 5)
        maxPositionEmbeddings =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.maxPositionEmbeddings) ?? 131_072
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: CodingKeys.rmsNormEps) ?? 1e-6
        ropeTraditional =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.ropeTraditional) ?? false
        finalLogitSoftcapping =
            try c.decodeIfPresent(Float.self, forKey: CodingKeys.finalLogitSoftcapping) ?? 30.0
        useDoubleWideMLP =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.useDoubleWideMLP) ?? true
        enableMoEBlock =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.enableMoEBlock) ?? false
        numExperts = try c.decodeIfPresent(Int.self, forKey: CodingKeys.numExperts)
        topKExperts = try c.decodeIfPresent(Int.self, forKey: CodingKeys.topKExperts)
        moeIntermediateSize = try c.decodeIfPresent(
            Int.self, forKey: CodingKeys.moeIntermediateSize)
        attentionKEqV =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.attentionKEqV) ?? isUnified
        useBidirectionalAttention =
            try c.decodeIfPresent(String.self, forKey: CodingKeys.useBidirectionalAttention)
            ?? (isUnified ? "vision" : nil)
        ropeParameters =
            try c.decodeIfPresent(
                [String: [String: StringOrNumber]].self, forKey: CodingKeys.ropeParameters)
            ?? (isUnified
                ? [
                    "full_attention": [
                        "partial_rotary_factor": .float(0.25),
                        "rope_theta": .float(1_000_000.0),
                        "rope_type": .string("proportional"),
                    ],
                    "sliding_attention": [
                        "rope_theta": .float(10_000.0),
                        "rope_type": .string("default"),
                    ],
                ] : gemma4DefaultTextRopeParameters())
        layerTypes =
            try c.decodeIfPresent([String].self, forKey: CodingKeys.layerTypes)
            ?? gemma4BuildLayerTypes(
                hiddenLayers: hiddenLayers, slidingWindowPattern: slidingWindowPattern)
        tieWordEmbeddings =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.tieWordEmbeddings) ?? true
    }
}

// MARK: - Text

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
typealias Gemma4RMSNormNoScale = MLXLMCommon.Gemma4RMSNormNoScale

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
typealias Gemma4RMSNormZeroShift = MLXLMCommon.Gemma4RMSNormZeroShift

final class Gemma4TextMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear

    init(config: Gemma4TextConfiguration, layerIdx: Int) {
        let firstKVSharedLayer = config.hiddenLayers - config.numKVSharedLayers
        let isKVSharedLayer = layerIdx >= firstKVSharedLayer && firstKVSharedLayer > 0
        let useDoubleWide = config.useDoubleWideMLP && isKVSharedLayer
        let hiddenDimensions = config.intermediateSize * (useDoubleWide ? 2 : 1)

        self._gateProj.wrappedValue = Linear(config.hiddenSize, hiddenDimensions, bias: false)
        self._downProj.wrappedValue = Linear(hiddenDimensions, config.hiddenSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, hiddenDimensions, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(geluApproximate(gateProj(x)) * upProj(x))
    }
}

final class Gemma4TextRouter: Module {
    let topKExperts: Int
    let config: Gemma4TextConfiguration
    private let rootSize: Float

    @ModuleInfo(key: "proj") var proj: Linear
    @ParameterInfo(key: "scale") var scale: MLXArray
    @ParameterInfo(key: "per_expert_scale") var perExpertScale: MLXArray

    init(config: Gemma4TextConfiguration) {
        guard let numExperts = config.numExperts, let topKExperts = config.topKExperts else {
            fatalError("Gemma4 MoE router requires numExperts and topKExperts")
        }

        self.topKExperts = topKExperts
        self.config = config
        self.rootSize = pow(Float(config.hiddenSize), -0.5)

        self._proj.wrappedValue = Linear(config.hiddenSize, numExperts, bias: false)
        self._scale.wrappedValue = MLXArray.ones([config.hiddenSize])
        self._perExpertScale.wrappedValue = MLXArray.ones([numExperts])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let normed = MLXFast.rmsNorm(
            x, weight: (scale * rootSize).asType(x.dtype), eps: config.rmsNormEps)

        let scores = proj(normed)

        let topKIndices = MLX.argPartition(scores, kth: -topKExperts, axis: -1)[
            .ellipsis, (-topKExperts)...,
        ]
        var topKWeights = MLX.takeAlong(scores, topKIndices, axis: -1)
        topKWeights = MLX.softmax(topKWeights, axis: -1)
        topKWeights = topKWeights * perExpertScale[topKIndices].asType(topKWeights.dtype)
        return (topKIndices, topKWeights)
    }
}

final class Gemma4TextExperts: Module {
    @ModuleInfo(key: "switch_glu") var switchGLU: SwitchGLU

    init(config: Gemma4TextConfiguration) {
        guard let numExperts = config.numExperts,
            let moeIntermediateSize = config.moeIntermediateSize
        else {
            fatalError("Gemma4 MoE experts require numExperts and moeIntermediateSize")
        }

        self._switchGLU.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: moeIntermediateSize,
            numExperts: numExperts,
            activation: geluApproximate,
            bias: false
        )
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, topKIndices: MLXArray, topKWeights: MLXArray
    ) -> MLXArray {
        let batch = x.dim(0)
        let length = x.dim(1)
        let hidden = x.dim(2)
        let topK = topKIndices.dim(-1)

        let expertOutput = switchGLU(
            x.reshaped(batch * length, hidden),
            topKIndices.reshaped(batch * length, topK)
        )
        let weights = topKWeights.reshaped(batch * length, topK).asType(expertOutput.dtype)
        return weightedExpertSum(expertOutput, weights).reshaped(batch, length, hidden)
    }
}

final class Gemma4ScaledLinear: Module, UnaryLayer {
    @ModuleInfo(key: "weight") var weight: MLXArray
    let scalar: Float

    init(inFeatures: Int, outFeatures: Int, scalar: Float) {
        self.scalar = scalar
        self._weight.wrappedValue = MLXArray.zeros([outFeatures, inFeatures])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        (x.matmul(weight.transposed())) * scalar
    }
}

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
/// Use `kvSharedOnly: true` in the constructor to skip building local K/V
/// projections (the drafter consumes the target's K/V via `sharedKV` instead).
final class Gemma4TextAttention: Module {
    let config: Gemma4TextConfiguration
    let layerIdx: Int
    let layerType: String
    let isSliding: Bool
    let headDim: Int
    let numHeads: Int
    let numKVHeads: Int
    let scale: Float
    let isKVSharedLayer: Bool
    let useKEqV: Bool

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear?
    @ModuleInfo(key: "v_proj") var vProj: Linear?
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Gemma4RMSNormZeroShift
    @ModuleInfo(key: "k_norm") var kNorm: Gemma4RMSNormZeroShift?
    @ModuleInfo(key: "v_norm") var vNorm: Gemma4RMSNormNoScale?
    @ModuleInfo var rope: RoPELayer

    init(config: Gemma4TextConfiguration, layerIdx: Int, kvSharedOnly: Bool = false) {
        self.config = config
        self.layerIdx = layerIdx
        self.layerType = config.layerTypes[layerIdx]
        self.isSliding = layerType == "sliding_attention"
        self.headDim =
            layerType == "full_attention" && config.globalHeadDim > 0
            ? config.globalHeadDim : config.headDim
        self.numHeads = config.attentionHeads
        self.useKEqV = config.attentionKEqV && !isSliding
        self.numKVHeads =
            useKEqV ? (config.globalKVHeads ?? config.kvHeads) : config.kvHeads
        self.scale = 1.0

        let firstKVSharedLayer = config.hiddenLayers - config.numKVSharedLayers
        self.isKVSharedLayer = layerIdx >= firstKVSharedLayer && firstKVSharedLayer > 0

        self._qProj.wrappedValue = Linear(config.hiddenSize, numHeads * headDim, bias: false)
        // KV-shared layers (the last `num_kv_shared_layers`) reuse an earlier layer's
        // K/V and own no k_proj/v_proj/k_norm/v_norm — the checkpoint ships none, so the
        // module tree must not declare them (else loadWeights fails keyNotFound on the
        // shared layers, e.g. E2B layer 15 / E4B layer 24). `kvSharedOnly` is the drafter's
        // always-shared variant; `isKVSharedLayer` covers the target's own shared tail.
        // Mirrors the text backbone (MLXLLM/Models/Gemma4Text.swift).
        if !kvSharedOnly && !isKVSharedLayer {
            self._kProj.wrappedValue = Linear(
                config.hiddenSize, numKVHeads * headDim, bias: false)
            if !useKEqV {
                self._vProj.wrappedValue = Linear(
                    config.hiddenSize, numKVHeads * headDim, bias: false)
            }
            self._kNorm.wrappedValue = Gemma4RMSNormZeroShift(
                dimensions: headDim, eps: config.rmsNormEps)
            self._vNorm.wrappedValue = Gemma4RMSNormNoScale(eps: config.rmsNormEps)
        }
        self._oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: false)
        self._qNorm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: headDim, eps: config.rmsNormEps)

        let ropeKey = isSliding ? "sliding_attention" : "full_attention"
        let ropeConfig = config.ropeParameters[ropeKey]
        let ropeTheta = ropeConfig?["rope_theta"]?.asFloat() ?? (isSliding ? 10_000 : 1_000_000)
        self._rope.wrappedValue = initializeRope(
            dims: headDim,
            base: ropeTheta,
            traditional: config.ropeTraditional,
            scalingConfig: ropeConfig,
            maxPositionEmbeddings: config.maxPositionEmbeddings
        )

        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
        cache: KVCache? = nil,
        sharedKV: Gemma4SharedKVState? = nil,
        offset: RoPEOffset? = nil
    ) -> (MLXArray, Gemma4SharedKVState?, RoPEOffset) {
        let (batch, length, _) = (x.dim(0), x.dim(1), x.dim(2))

        var queries = qProj(x).reshaped(batch, length, numHeads, headDim)
        queries = qNorm(queries)

        let currentOffset: RoPEOffset
        let kvState: Gemma4SharedKVState?

        if let sharedKV {
            currentOffset = offset ?? .scalar(0)
            kvState = sharedKV
        } else {
            // KV-owning path: K/V projections must be present. If they are nil
            // here the layer is KV-shared (drafter `kvSharedOnly`, or the target's
            // shared tail `isKVSharedLayer`) and the caller forgot to pass
            // `sharedKV` — a configuration bug.
            guard let kProj, let kNorm, let vNorm else {
                fatalError(
                    "Gemma4 attention called without sharedKV on a KV-shared layer")
            }
            currentOffset = cache?.ropeOffset ?? .scalar(0)
            var keys = kProj(x).reshaped(batch, length, numKVHeads, headDim)
            var values =
                if useKEqV {
                    keys
                } else {
                    vProj!(x).reshaped(batch, length, numKVHeads, headDim)
                }
            keys = kNorm(keys).transposed(0, 2, 1, 3)
            values = vNorm(values).transposed(0, 2, 1, 3)
            keys = applyRotaryPosition(rope, to: keys, offset: currentOffset)
            if let quantizedCache = cache as? QuantizedKVCacheProtocol {
                let (quantizedKeys, quantizedValues) = quantizedCache.updateQuantized(
                    keys: keys, values: values)
                kvState = .quantized(
                    keys: quantizedKeys,
                    values: quantizedValues,
                    groupSize: quantizedCache.groupSize,
                    bits: quantizedCache.bits,
                    mode: quantizedCache.mode
                )
            } else {
                if let cache {
                    (keys, values) = cache.update(keys: keys, values: values)
                }
                kvState = .regular(keys: keys, values: values)
            }
        }

        queries = queries.transposed(0, 2, 1, 3)
        queries = applyRotaryPosition(rope, to: queries, offset: currentOffset)

        guard let kvState else {
            fatalError("Gemma4 attention expected a KV state")
        }
        let localMask = gemma4AdjustAttentionMask(mask, keyLength: kvState.sequenceLength)

        let output: MLXArray =
            switch kvState {
            case .regular(let keys, let values):
                MLXFast.scaledDotProductAttention(
                    queries: queries,
                    keys: keys,
                    values: values,
                    scale: scale,
                    mask: localMask
                )
            case .quantized(let keys, let values, let groupSize, let bits, let mode):
                quantizedScaledDotProductAttention(
                    queries: queries,
                    quantizedKeys: keys,
                    quantizedValues: values,
                    scale: scale,
                    mask: localMask,
                    groupSize: groupSize,
                    bits: bits,
                    mode: mode
                )
            }

        return (
            oProj(output.transposed(0, 2, 1, 3).reshaped(batch, length, -1)),
            kvState,
            currentOffset
        )
    }
}

/// Module-internal — also consumed by `Gemma4Assistant.swift`.
final class Gemma4TextDecoderLayer: Module {
    let layerType: String
    let enableMoE: Bool

    @ModuleInfo(key: "self_attn") var selfAttention: Gemma4TextAttention
    @ModuleInfo var mlp: Gemma4TextMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: Gemma4RMSNormZeroShift
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: Gemma4RMSNormZeroShift
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayerNorm:
        Gemma4RMSNormZeroShift
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayerNorm:
        Gemma4RMSNormZeroShift
    @ModuleInfo(key: "router") var router: Gemma4TextRouter?
    @ModuleInfo(key: "experts") var experts: Gemma4TextExperts?
    @ModuleInfo(key: "post_feedforward_layernorm_1") var postFeedforwardLayerNorm1:
        Gemma4RMSNormZeroShift?
    @ModuleInfo(key: "post_feedforward_layernorm_2") var postFeedforwardLayerNorm2:
        Gemma4RMSNormZeroShift?
    @ModuleInfo(key: "pre_feedforward_layernorm_2") var preFeedforwardLayerNorm2:
        Gemma4RMSNormZeroShift?
    @ModuleInfo(key: "per_layer_input_gate") var perLayerInputGate: Linear?
    @ModuleInfo(key: "per_layer_projection") var perLayerProjection: Linear?
    @ModuleInfo(key: "post_per_layer_input_norm") var postPerLayerInputNorm: Gemma4RMSNormZeroShift?
    @ModuleInfo(key: "layer_scalar") var layerScalar: MLXArray

    init(config: Gemma4TextConfiguration, layerIdx: Int, kvSharedOnly: Bool = false) {
        self.layerType = config.layerTypes[layerIdx]
        self.enableMoE = config.enableMoEBlock
        self._selfAttention.wrappedValue = Gemma4TextAttention(
            config: config, layerIdx: layerIdx, kvSharedOnly: kvSharedOnly)
        self._mlp.wrappedValue = Gemma4TextMLP(config: config, layerIdx: layerIdx)
        self._inputLayerNorm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._preFeedforwardLayerNorm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._postFeedforwardLayerNorm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if config.enableMoEBlock {
            self._router.wrappedValue = Gemma4TextRouter(config: config)
            self._experts.wrappedValue = Gemma4TextExperts(config: config)
            self._postFeedforwardLayerNorm1.wrappedValue = Gemma4RMSNormZeroShift(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
            self._postFeedforwardLayerNorm2.wrappedValue = Gemma4RMSNormZeroShift(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
            self._preFeedforwardLayerNorm2.wrappedValue = Gemma4RMSNormZeroShift(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
        }
        if config.hiddenSizePerLayerInput > 0 {
            self._perLayerInputGate.wrappedValue = Linear(
                config.hiddenSize, config.hiddenSizePerLayerInput, bias: false)
            self._perLayerProjection.wrappedValue = Linear(
                config.hiddenSizePerLayerInput, config.hiddenSize, bias: false)
            self._postPerLayerInputNorm.wrappedValue = Gemma4RMSNormZeroShift(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
        }
        self._layerScalar.wrappedValue = MLXArray.ones([1])
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .none,
        cache: KVCache? = nil,
        perLayerInput: MLXArray? = nil,
        sharedKV: Gemma4SharedKVState? = nil,
        offset: RoPEOffset? = nil
    ) -> (MLXArray, Gemma4SharedKVState?, RoPEOffset) {
        var residual = x
        var h = inputLayerNorm(x)
        let (attentionOutput, kvState, attentionOffset) = selfAttention(
            h, mask: mask, cache: cache, sharedKV: sharedKV, offset: offset)
        h = attentionOutput
        h = postAttentionLayerNorm(h)
        h = residual + h

        residual = h
        if enableMoE,
            let router,
            let experts,
            let postFeedforwardLayerNorm1,
            let postFeedforwardLayerNorm2,
            let preFeedforwardLayerNorm2
        {
            var dense = preFeedforwardLayerNorm(h)
            dense = mlp(dense)
            dense = postFeedforwardLayerNorm1(dense)

            let (topKIndices, topKWeights) = router(h)
            var sparse = preFeedforwardLayerNorm2(h)
            sparse = experts(sparse, topKIndices: topKIndices, topKWeights: topKWeights)
            sparse = postFeedforwardLayerNorm2(sparse)

            h = dense + sparse
        } else {
            h = preFeedforwardLayerNorm(h)
            h = mlp(h)
        }
        h = postFeedforwardLayerNorm(h)
        h = residual + h

        if let perLayerInputGate, let perLayerProjection, let postPerLayerInputNorm,
            let perLayerInput
        {
            residual = h
            var gated = perLayerInputGate(h)
            gated = geluApproximate(gated)
            gated = gated * perLayerInput
            gated = perLayerProjection(gated)
            gated = postPerLayerInputNorm(gated)
            h = residual + gated
        }

        return (h * layerScalar, kvState, attentionOffset)
    }
}

/// Module-internal — also consumed by `Gemma4Assistant.swift` (for target-side
/// `embed_tokens` / `embed_scale` / `layer_types` access during drafter bind).
final class Gemma4TextBackbone: Module {
    let config: Gemma4TextConfiguration
    let firstKVSharedLayerIdx: Int
    let layerIdxToCacheIdx: [Int]
    let firstFullCacheIdx: Int
    let firstSlidingCacheIdx: Int
    let embedScale: Float
    let embedTokensPerLayerScale: Float
    let perLayerProjectionScale: Float
    private let _perLayerInputScale: MLXArray

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Gemma4TextDecoderLayer]
    @ModuleInfo(key: "norm") var norm: Gemma4RMSNormZeroShift
    @ModuleInfo(key: "embed_tokens_per_layer") var embedTokensPerLayer: Embedding?
    @ModuleInfo(key: "per_layer_model_projection") var perLayerModelProjection: Linear?
    @ModuleInfo(key: "per_layer_projection_norm") var perLayerProjectionNorm:
        Gemma4RMSNormZeroShift?

    init(_ config: Gemma4TextConfiguration) {
        self.config = config
        self.firstKVSharedLayerIdx = config.hiddenLayers - config.numKVSharedLayers
        self.embedScale = pow(Float(config.hiddenSize), 0.5)
        self.embedTokensPerLayerScale = pow(Float(max(config.hiddenSizePerLayerInput, 1)), 0.5)
        self._perLayerInputScale = rsqrt(MLXArray(2.0))

        let concreteLayers = Array(config.layerTypes.prefix(firstKVSharedLayerIdx))
        let sharedFullIdx = concreteLayers.lastIndex(of: "full_attention") ?? 0
        let sharedSlidingIdx = concreteLayers.lastIndex(of: "sliding_attention") ?? 0

        var cacheMap: [Int] = []
        cacheMap.reserveCapacity(config.hiddenLayers)
        for (idx, layerType) in config.layerTypes.enumerated() {
            if idx < firstKVSharedLayerIdx {
                cacheMap.append(idx)
            } else {
                cacheMap.append(layerType == "full_attention" ? sharedFullIdx : sharedSlidingIdx)
            }
        }
        layerIdxToCacheIdx = cacheMap
        firstFullCacheIdx = concreteLayers.firstIndex(of: "full_attention") ?? 0
        firstSlidingCacheIdx = concreteLayers.firstIndex(of: "sliding_attention") ?? 0

        self._embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        // KV-shared tail layers (`layer_idx >= hidden_layers - num_kv_shared_layers`)
        // reuse an earlier same-type layer's K/V and own no local K/V projection or
        // K norm. Build them with `kvSharedOnly: true` so the module tree omits those
        // tensors — matching what `sanitize` drops from the checkpoint, and mirroring
        // both `Gemma4AssistantDraftInner` and upstream mlx-lm (`Attention.has_kv`).
        // Without this, shared layers declare a `v_proj`/`k_proj`/`k_norm` that no
        // weight fills, so loading a Gemma 4 checkpoint fails under the strict loader
        // verify with e.g. `keyNotFound(… layers.24.self_attn.v_proj.weight …)`.
        let firstKVSharedLayer = config.hiddenLayers - config.numKVSharedLayers
        self._layers.wrappedValue = (0 ..< config.hiddenLayers).map { idx in
            Gemma4TextDecoderLayer(
                config: config, layerIdx: idx,
                kvSharedOnly: firstKVSharedLayer > 0 && idx >= firstKVSharedLayer)
        }
        self._norm.wrappedValue = Gemma4RMSNormZeroShift(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        if config.hiddenSizePerLayerInput > 0 {
            self.perLayerProjectionScale = pow(Float(config.hiddenSize), -0.5)
            self._embedTokensPerLayer.wrappedValue = Embedding(
                embeddingCount: config.vocabularySizePerLayerInput,
                dimensions: config.hiddenLayers * config.hiddenSizePerLayerInput
            )
            self._perLayerModelProjection.wrappedValue = Linear(
                config.hiddenSize,
                config.hiddenLayers * config.hiddenSizePerLayerInput,
                bias: false
            )
            self._perLayerProjectionNorm.wrappedValue = Gemma4RMSNormZeroShift(
                dimensions: config.hiddenSizePerLayerInput, eps: config.rmsNormEps)
        } else {
            self.perLayerProjectionScale = 1.0
        }

        super.init()
    }

    func getPerLayerInputs(_ inputIds: MLXArray) -> MLXArray {
        guard let embedTokensPerLayer else {
            fatalError("Per-layer inputs requested for a model without embed_tokens_per_layer")
        }
        let validMask =
            logicalAnd(
                inputIds .>= 0, inputIds .< config.vocabularySizePerLayerInput)
        let tokens = MLX.where(validMask, inputIds, MLXArray.zeros(like: inputIds))
        var result = embedTokensPerLayer(tokens)
        result = (result * MLXArray(embedTokensPerLayerScale, dtype: .float32)).asType(result.dtype)
        return result.reshaped(
            Array(inputIds.shape) + [config.hiddenLayers, config.hiddenSizePerLayerInput]
        )
    }

    func projectPerLayerInputs(
        _ inputsEmbeds: MLXArray, perLayerInputs: MLXArray?
    ) -> MLXArray? {
        guard let perLayerModelProjection, let perLayerProjectionNorm else {
            return nil
        }

        var perLayerProjection = perLayerModelProjection(inputsEmbeds) * perLayerProjectionScale
        perLayerProjection = perLayerProjection.reshaped(
            Array(inputsEmbeds.shape.dropLast()) + [
                config.hiddenLayers, config.hiddenSizePerLayerInput,
            ]
        )
        perLayerProjection = perLayerProjectionNorm(perLayerProjection)

        guard let perLayerInputs else {
            return perLayerProjection
        }

        return (perLayerProjection + perLayerInputs)
            * _perLayerInputScale.asType(inputsEmbeds.dtype)
    }

    func callAsFunction(
        _ inputs: MLXArray? = nil,
        inputsEmbeds: MLXArray? = nil,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        cache: [KVCache?]? = nil,
        perLayerInputs: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        emitDrafterState: Bool = false
    ) -> (
        hidden: MLXArray, sharedKV: [String: (MLXArray, MLXArray)]?,
        sharedKVSources: [String: Int]
    ) {
        // Tolerate callers that hand us a 1D `(L,)` token array instead
        // of the canonical 2D `(B, L)` produced by `Gemma4Processor.prepare`.
        // The downstream `perLayerInputs` indexing path (`finalPerLayerInputs[
        // 0..., 0..., idx, 0...]`) requires 4D shapes; with 1D inputs the
        // model otherwise crashes inside `MLXArray.subscript.getter`
        // → `mlx_array_dim` → `_mlx_error`. This expansion is zero-copy
        // and behaves identically when the caller already passed 2D.
        let inputs = inputs.map { $0.ndim == 1 ? $0.expandedDimensions(axis: 0) : $0 }
        let inputsEmbeds = inputsEmbeds.map {
            $0.ndim == 2 ? $0.expandedDimensions(axis: 0) : $0
        }

        let h0: MLXArray
        if let inputsEmbeds {
            h0 = inputsEmbeds
        } else if let inputs {
            let embeddings = embedTokens(inputs)
            h0 = (embeddings * MLXArray(embedScale, dtype: .float32)).asType(embeddings.dtype)
        } else {
            fatalError("Either inputs or inputsEmbeds must be provided")
        }

        let processedPerLayerInputs: MLXArray?
        if config.hiddenSizePerLayerInput > 0 {
            if let perLayerInputs {
                processedPerLayerInputs = perLayerInputs
            } else if let inputs {
                processedPerLayerInputs = getPerLayerInputs(inputs)
            } else {
                processedPerLayerInputs = nil
            }
        } else {
            processedPerLayerInputs = nil
        }
        let finalPerLayerInputs = projectPerLayerInputs(h0, perLayerInputs: processedPerLayerInputs)

        let localCache =
            cache ?? Array(repeating: nil as KVCache?, count: max(firstKVSharedLayerIdx, 1))
        var fullMask: MLXFast.ScaledDotProductAttentionMaskMode
        var slidingMask: MLXFast.ScaledDotProductAttentionMaskMode
        if let mask {
            fullMask = mask
            slidingMask = mask
        } else {
            let tokenTypeIds = tokenTypeIds.map {
                $0.ndim == 1 ? $0.expandedDimensions(axis: 0) : $0
            }
            let hasAudioTokens =
                if let tokenTypeIds {
                    (tokenTypeIds .== 3).asType(.int32).sum().item(Int.self) > 0
                } else {
                    false
                }
            let hasVisualTokens =
                if let tokenTypeIds {
                    ((tokenTypeIds .== 1) | (tokenTypeIds .== 2))
                        .asType(.int32).sum().item(Int.self) > 0
                } else {
                    false
                }
            let useBidirectionalVision =
                config.useBidirectionalAttention == "vision"
                && tokenTypeIds != nil
                && hasVisualTokens
                && !hasAudioTokens
                && h0.dim(1) > 1

            let fullCache =
                firstFullCacheIdx < localCache.count ? localCache[firstFullCacheIdx] : nil
            let slidingCache =
                firstSlidingCacheIdx < localCache.count ? localCache[firstSlidingCacheIdx] : nil
            fullMask = createAttentionMask(
                h: h0, cache: fullCache, returnArray: useBidirectionalVision)
            slidingMask = createAttentionMask(
                h: h0,
                cache: slidingCache,
                windowSize: config.slidingWindow,
                returnArray: useBidirectionalVision
            )
            if useBidirectionalVision, let tokenTypeIds {
                fullMask = gemma4ApplyBlockwiseBidirectionalOverlay(
                    fullMask,
                    tokenTypeIds: tokenTypeIds,
                    sequenceLength: h0.dim(1),
                    cacheOffset: fullCache?.offset ?? 0,
                    windowSize: nil
                )
                slidingMask = gemma4ApplyBlockwiseBidirectionalOverlay(
                    slidingMask,
                    tokenTypeIds: tokenTypeIds,
                    sequenceLength: h0.dim(1),
                    cacheOffset: slidingCache?.offset ?? 0,
                    windowSize: config.slidingWindow
                )
            }
        }

        var h = h0
        var intermediates = [(kv: Gemma4SharedKVState?, offset: RoPEOffset?)](
            repeating: (nil, nil), count: config.hiddenLayers)
        for (idx, layer) in layers.enumerated() {
            let sourceIdx = layerIdxToCacheIdx[idx]
            let layerCache: KVCache? =
                if idx < firstKVSharedLayerIdx, sourceIdx < localCache.count {
                    localCache[sourceIdx]
                } else {
                    nil
                }
            let layerMask =
                if layer.layerType == "full_attention" {
                    fullMask
                } else {
                    slidingMask
                }
            let layerInput: MLXArray? =
                if let finalPerLayerInputs {
                    finalPerLayerInputs[0..., 0..., idx, 0...]
                } else {
                    nil
                }
            let (output, kvState, attentionOffset) = layer(
                h,
                mask: layerMask,
                cache: layerCache,
                perLayerInput: layerInput,
                sharedKV: idx >= firstKVSharedLayerIdx
                    ? intermediates[sourceIdx].kv : nil,
                offset: idx >= firstKVSharedLayerIdx
                    ? intermediates[sourceIdx].offset : nil
            )
            h = output
            intermediates[idx] = (kvState, attentionOffset)
        }
        let finalHidden = norm(h)

        guard emitDrafterState else {
            return (finalHidden, nil, [:])
        }

        // Walk intermediates from the last layer backward; for each unique
        // `layer_type`, take the first `.regular` K/V encountered. Quantized
        // cases are skipped — the iterator treats absent `sharedKV` as a
        // signal to fall back to single-token generation (R8/R13 limitation,
        // documented).
        var sharedKV: [String: (MLXArray, MLXArray)] = [:]
        // Which cache entry each emitted tuple came from. The consumer reconciles the emitted
        // snapshot against the cache after a speculative commit, and it can only do that exactly
        // if it knows the entry -- a sliding layer's snapshot is bounded by its ring, a global
        // layer's is not, and the two are indistinguishable by length at the crossing.
        var sharedKVSources: [String: Int] = [:]
        var seenTypes = Set<String>()
        let targetTypes: Set<String> = ["full_attention", "sliding_attention"]
        for idx in stride(from: layers.count - 1, through: 0, by: -1) {
            let layerType = layers[idx].layerType
            guard targetTypes.contains(layerType), !seenTypes.contains(layerType) else {
                continue
            }
            if case .regular(let keys, let values) = intermediates[idx].kv {
                sharedKV[layerType] = (keys, values)
                // Recorded here rather than derived from `config.layerTypes`: the walk keeps
                // descending past a quantized entry, so which layer supplies a type is a runtime
                // fact.
                sharedKVSources[layerType] = layerIdxToCacheIdx[idx]
                seenTypes.insert(layerType)
            }
            if seenTypes == targetTypes { break }
        }
        // Treat partial coverage (e.g. only one layer_type populated, or
        // quantized cache for the other) as no-emit — iterator falls back.
        let complete = seenTypes == targetTypes
        return (finalHidden, complete ? sharedKV : nil, complete ? sharedKVSources : [:])
    }
}

/// Module-internal — also consumed by `Gemma4Assistant.swift` (the MTP drafter
/// reaches `embed_tokens` / `embed_scale` / `config.layer_types` through this).
final class Gemma4TextLanguageModel: Module, KVCacheDimensionProvider {
    let config: Gemma4TextConfiguration
    let finalLogitSoftcapping: Float?

    @ModuleInfo(key: "model") var model: Gemma4TextBackbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    var kvHeads: [Int] {
        (0 ..< config.hiddenLayers).map { idx in
            let layerType = config.layerTypes[idx]
            if config.attentionKEqV && layerType == "full_attention" {
                return config.globalKVHeads ?? config.kvHeads
            } else {
                return config.kvHeads
            }
        }
    }
    var kvCacheStart: KVCacheStart { .deferred }

    init(_ config: Gemma4TextConfiguration) {
        self.config = config
        self.finalLogitSoftcapping = config.finalLogitSoftcapping
        self._model.wrappedValue = Gemma4TextBackbone(config)
        if !config.tieWordEmbeddings {
            self._lmHead.wrappedValue = Linear(
                config.hiddenSize, config.vocabularySize, bias: false)
        }
        super.init()
    }

    func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        let slidingWindow = config.slidingWindow > 0 ? config.slidingWindow : 4096
        return try config.layerTypes.prefix(config.hiddenLayers - config.numKVSharedLayers).map {
            layerType in
            try makeHybridAttentionKVCache(
                parameters: parameters,
                slidingWindow: slidingWindow,
                usesSlidingWindow: layerType != "full_attention", start: .deferred)
        }
    }

    func callAsFunction(
        _ inputs: MLXArray? = nil,
        cache: [KVCache]? = nil,
        inputsEmbeds: MLXArray? = nil,
        perLayerInputs: MLXArray? = nil,
        tokenTypeIds: MLXArray? = nil,
        mask: MLXFast.ScaledDotProductAttentionMaskMode? = nil,
        emitDrafterState: Bool = false
    ) -> LMOutput {
        let (hidden, sharedKV, sharedKVSources) = model(
            inputs, inputsEmbeds: inputsEmbeds, mask: mask, cache: cache?.map { $0 as KVCache? },
            perLayerInputs: perLayerInputs,
            tokenTypeIds: tokenTypeIds,
            emitDrafterState: emitDrafterState
        )
        let logits: MLXArray
        if let lmHead {
            logits = lmHead(hidden)
        } else {
            logits = model.embedTokens.asLinear(hidden)
        }
        let softcappedLogits: MLXArray
        if let finalLogitSoftcapping, finalLogitSoftcapping > 0 {
            let scale = MLXArray(finalLogitSoftcapping)
            softcappedLogits = gemma4LogitSoftcap(logits, scale)
        } else {
            softcappedLogits = logits
        }

        guard emitDrafterState, let sharedKV else {
            return LMOutput(logits: softcappedLogits)
        }
        var state = LMOutput.State()
        state[mtpLastHiddenStatesKey] = hidden
        state[mtpSharedKVStatesKey] = sharedKV
        state[mtpSharedKVSourceIndicesKey] = sharedKVSources
        return LMOutput(logits: softcappedLogits, state: state)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let firstKVSharedLayer = config.hiddenLayers - config.numKVSharedLayers
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count + 1)

        for (key, value) in weights {
            if key.contains("rotary_emb") {
                continue
            }
            // Drop redundant k_proj/v_proj/k_norm for KV-shared layers: they reuse an
            // earlier layer's K/V and own no K projection or K norm, so the module tree
            // has none. QAT checkpoints already omit these; some (PTQ) checkpoints still
            // ship them, and keeping them would be an unexpected weight.
            // Scope: text backbone only — the vision/audio towers share the
            // `layers.N.self_attn.{k,v}_proj` naming, so without these guards the drop
            // would amputate tower layers >= firstKVSharedLayer.
            if firstKVSharedLayer > 0,
                !key.contains("vision_tower"),
                !key.contains("audio_tower"),
                key.contains("self_attn.k_proj")
                    || key.contains("self_attn.v_proj")
                    || key.contains("self_attn.k_norm"),
                let layerIdx = Self.decoderLayerIndex(in: key),
                layerIdx >= firstKVSharedLayer
            {
                continue
            }

            var newKey = key
            if newKey.hasPrefix("model.") {
                newKey.removeFirst("model.".count)
            }
            if newKey.hasPrefix("language_model."),
                !newKey.hasPrefix("language_model.model."),
                !newKey.hasPrefix("language_model.lm_head.")
            {
                let rest = String(newKey.dropFirst("language_model.".count))
                newKey = "language_model.model.\(rest)"
            }

            if newKey.hasSuffix(".experts.down_proj") {
                newKey = newKey.replacingOccurrences(
                    of: ".experts.down_proj",
                    with: ".experts.switch_glu.down_proj.weight"
                )
            }

            if newKey.hasSuffix(".experts.gate_up_proj") {
                let mid = value.dim(-2) / 2
                sanitized[
                    newKey.replacingOccurrences(
                        of: ".experts.gate_up_proj",
                        with: ".experts.switch_glu.gate_proj.weight"
                    )
                ] = value[.ellipsis, ..<mid, 0...]
                sanitized[
                    newKey.replacingOccurrences(
                        of: ".experts.gate_up_proj",
                        with: ".experts.switch_glu.up_proj.weight"
                    )
                ] = value[.ellipsis, mid..., 0...]
                continue
            }

            sanitized[newKey] = value
        }

        if config.tieWordEmbeddings {
            sanitized = sanitized.filter { key, _ in
                !key.hasPrefix("language_model.lm_head.")
            }
        } else if sanitized["language_model.lm_head.weight"] == nil,
            let embedWeight = sanitized["language_model.model.embed_tokens.weight"]
        {
            sanitized["language_model.lm_head.weight"] = embedWeight
        }

        return sanitized
    }

    /// Extract `N` from a weight key shaped like `…layers.N.…`, else nil.
    private static func decoderLayerIndex(in key: String) -> Int? {
        guard let range = key.range(of: "layers.") else { return nil }
        let digits = key[range.upperBound...].prefix { $0.isNumber }
        return Int(digits)
    }
}

// Shared encoders keep the existing MLXVLM names available.
public typealias Gemma4VisionConfiguration = MLXLMCommon.Gemma4VisionConfiguration
package typealias Gemma4AudioConfiguration = MLXLMCommon.Gemma4AudioConfiguration
package typealias Gemma4VisionModel = MLXLMCommon.Gemma4VisionModel
package typealias Gemma4AudioModel = MLXLMCommon.Gemma4AudioModel
package typealias Gemma4MultimodalEmbedder = MLXLMCommon.Gemma4MultimodalEmbedder

// MARK: - Gemma 4 Unified

public struct Gemma4UnifiedAudioConfiguration: Codable, Sendable {
    public let modelType: String
    public let audioSamplesPerToken: Int
    public let audioEmbedDim: Int
    public let hiddenSize: Int
    public let outputProjectionDimensions: Int
    public let rmsNormEps: Float

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case audioSamplesPerToken = "audio_samples_per_token"
        case audioEmbedDim = "audio_embed_dim"
        case hiddenSize = "hidden_size"
        case outputProjectionDimensions = "output_proj_dims"
        case rmsNormEps = "rms_norm_eps"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try c.decodeIfPresent(String.self, forKey: CodingKeys.modelType)
            ?? "gemma4_unified_audio"
        audioSamplesPerToken =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioSamplesPerToken) ?? 640
        audioEmbedDim = try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioEmbedDim) ?? 640
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: CodingKeys.hiddenSize) ?? 640
        outputProjectionDimensions =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.outputProjectionDimensions) ?? 640
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: CodingKeys.rmsNormEps) ?? 1e-6
    }
}

public struct Gemma4UnifiedVisionConfiguration: Codable, Sendable {
    public let modelType: String
    public let patchSize: Int
    public let poolingKernelSize: Int
    public let modelPatchSize: Int
    public let mmEmbedDim: Int
    public let mmPositionEmbeddingSize: Int
    public let numSoftTokens: Int
    public let rmsNormEps: Float
    public let outputProjectionDimensions: Int

    public var hiddenSize: Int { outputProjectionDimensions }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case patchSize = "patch_size"
        case poolingKernelSize = "pooling_kernel_size"
        case modelPatchSize = "model_patch_size"
        case mmEmbedDim = "mm_embed_dim"
        case mmPositionEmbeddingSize = "mm_posemb_size"
        case numSoftTokens = "num_soft_tokens"
        case rmsNormEps = "rms_norm_eps"
        case outputProjectionDimensions = "output_proj_dims"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType =
            try c.decodeIfPresent(String.self, forKey: CodingKeys.modelType)
            ?? "gemma4_unified_vision"
        patchSize = try c.decodeIfPresent(Int.self, forKey: CodingKeys.patchSize) ?? 16
        poolingKernelSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.poolingKernelSize) ?? 3
        modelPatchSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.modelPatchSize)
            ?? patchSize * poolingKernelSize
        mmEmbedDim = try c.decodeIfPresent(Int.self, forKey: CodingKeys.mmEmbedDim) ?? 3840
        mmPositionEmbeddingSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.mmPositionEmbeddingSize) ?? 1120
        numSoftTokens =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.numSoftTokens) ?? 280
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: CodingKeys.rmsNormEps) ?? 1e-6
        outputProjectionDimensions =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.outputProjectionDimensions) ?? 3840
    }
}

public struct Gemma4UnifiedConfiguration: Decodable, Sendable {
    public let textConfiguration: Gemma4TextConfiguration
    public let visionConfiguration: Gemma4UnifiedVisionConfiguration?
    public let audioConfiguration: Gemma4UnifiedAudioConfiguration?
    public let modelType: String
    public let quantization: BaseConfiguration.Quantization?
    public let imageTokenId: Int
    public let audioTokenId: Int?
    public let videoTokenId: Int?
    public let boiTokenId: Int
    public let eoiTokenId: Int?
    public let boaTokenId: Int
    public let eoaTokenId: Int?
    public let visionSoftTokensPerImage: Int
    public let visionSoftTokensPerVideoFrame: Int
    public let audioSoftTokensPerImage: Int
    public let audioMsPerToken: Int
    public let tieWordEmbeddings: Bool

    private let _vocabularySize: Int?
    private let _hiddenSize: Int?
    private let _padTokenId: Int?

    public var vocabularySize: Int { _vocabularySize ?? textConfiguration.vocabularySize }
    public var hiddenSize: Int { _hiddenSize ?? textConfiguration.hiddenSize }
    public var padTokenId: Int { _padTokenId ?? 0 }

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case audioConfiguration = "audio_config"
        case modelType = "model_type"
        case quantization
        case imageTokenId = "image_token_id"
        case audioTokenId = "audio_token_id"
        case videoTokenId = "video_token_id"
        case boiTokenId = "boi_token_id"
        case eoiTokenId = "eoi_token_id"
        case boaTokenId = "boa_token_id"
        case eoaTokenId = "eoa_token_id"
        case eoaTokenIndex = "eoa_token_index"
        case visionSoftTokensPerImage = "vision_soft_tokens_per_image"
        case visionSoftTokensPerVideoFrame = "vision_soft_tokens_per_video_frame"
        case audioSoftTokensPerImage = "audio_soft_tokens_per_image"
        case audioMsPerToken = "audio_ms_per_token"
        case tieWordEmbeddings = "tie_word_embeddings"
        case _vocabularySize = "vocab_size"
        case _hiddenSize = "hidden_size"
        case _padTokenId = "pad_token_id"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        textConfiguration =
            try c.decodeIfPresent(
                Gemma4TextConfiguration.self, forKey: CodingKeys.textConfiguration)
            ?? Gemma4TextConfiguration(from: decoder)
        visionConfiguration = try c.decodeIfPresent(
            Gemma4UnifiedVisionConfiguration.self, forKey: CodingKeys.visionConfiguration)
        audioConfiguration = try c.decodeIfPresent(
            Gemma4UnifiedAudioConfiguration.self, forKey: CodingKeys.audioConfiguration)
        modelType =
            try c.decodeIfPresent(String.self, forKey: CodingKeys.modelType) ?? "gemma4_unified"
        quantization = try c.decodeIfPresent(
            BaseConfiguration.Quantization.self, forKey: CodingKeys.quantization)
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.imageTokenId) ?? 258_880
        audioTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioTokenId) ?? 258_881
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.videoTokenId) ?? 258_884
        boiTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.boiTokenId) ?? 255_999
        eoiTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.eoiTokenId) ?? 258_882
        boaTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.boaTokenId) ?? 256_000
        eoaTokenId =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.eoaTokenId)
            ?? c.decodeIfPresent(Int.self, forKey: CodingKeys.eoaTokenIndex)
        visionSoftTokensPerImage =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.visionSoftTokensPerImage) ?? 280
        visionSoftTokensPerVideoFrame =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.visionSoftTokensPerVideoFrame) ?? 70
        audioSoftTokensPerImage =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioSoftTokensPerImage) ?? 750
        audioMsPerToken =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioMsPerToken) ?? 40
        tieWordEmbeddings =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.tieWordEmbeddings) ?? true
        _vocabularySize = try c.decodeIfPresent(Int.self, forKey: CodingKeys._vocabularySize)
        _hiddenSize = try c.decodeIfPresent(Int.self, forKey: CodingKeys._hiddenSize)
        _padTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys._padTokenId)
    }
}

private final class Gemma4UnifiedVisionEmbedder: Module {
    let patchDim: Int

    @ModuleInfo(key: "patch_ln1") var patchLayerNorm1: LayerNorm
    @ModuleInfo(key: "patch_dense") var patchDense: Linear
    @ModuleInfo(key: "patch_ln2") var patchLayerNorm2: LayerNorm
    @ParameterInfo(key: "pos_embedding") var positionEmbedding: MLXArray
    @ModuleInfo(key: "pos_norm") var positionNorm: LayerNorm

    init(config: Gemma4UnifiedVisionConfiguration) {
        self.patchDim = config.modelPatchSize * config.modelPatchSize * 3
        self._patchLayerNorm1.wrappedValue = LayerNorm(dimensions: patchDim)
        self._patchDense.wrappedValue = Linear(patchDim, config.mmEmbedDim)
        self._patchLayerNorm2.wrappedValue = LayerNorm(dimensions: config.mmEmbedDim)
        self._positionEmbedding.wrappedValue = MLXArray.zeros([
            config.mmPositionEmbeddingSize, 2, config.mmEmbedDim,
        ])
        self._positionNorm.wrappedValue = LayerNorm(dimensions: config.mmEmbedDim)
        super.init()
    }

    func callAsFunction(_ pixelValues: MLXArray, imagePositionIds: MLXArray? = nil) -> MLXArray {
        var pixels = pixelValues
        if pixels.ndim == 4 && pixels.dim(-1) == patchDim {
            pixels = pixels.reshaped(pixels.dim(0), -1, patchDim)
        }

        var hiddenStates = patchLayerNorm1(pixels)
        hiddenStates = patchDense(hiddenStates)
        hiddenStates = patchLayerNorm2(hiddenStates)

        if let imagePositionIds {
            let clamped = maximum(imagePositionIds, MLXArray(0)).asType(.int32)
            let batch = clamped.dim(0)
            let sequenceLength = clamped.dim(1)
            let xIndices = clamped[0..., 0..., 0].flattened()
            let yIndices = clamped[0..., 0..., 1].flattened()
            let xEmbeddings = take(positionEmbedding[0..., 0], xIndices, axis: 0)
                .reshaped(batch, sequenceLength, -1)
            let yEmbeddings = take(positionEmbedding[0..., 1], yIndices, axis: 0)
                .reshaped(batch, sequenceLength, -1)
            let valid = (imagePositionIds .!= -1).asType(hiddenStates.dtype)
            hiddenStates =
                hiddenStates
                + xEmbeddings * expandedDimensions(valid[0..., 0..., 0], axis: -1)
                + yEmbeddings * expandedDimensions(valid[0..., 0..., 1], axis: -1)
        }

        return positionNorm(hiddenStates)
    }
}

public final class Gemma4Unified: Module, VLMModel, KVCacheDimensionProvider,
    SuppressedTokensProviding
{
    @ModuleInfo(key: "language_model") private var languageModel: Gemma4TextLanguageModel
    @ModuleInfo(key: "vision_embedder") private var visionEmbedder: Gemma4UnifiedVisionEmbedder?
    @ModuleInfo(key: "embed_vision") private var embedVision: Gemma4MultimodalEmbedder?
    @ModuleInfo(key: "embed_audio") private var embedAudio: Gemma4MultimodalEmbedder?

    public let config: Gemma4UnifiedConfiguration

    public var vocabularySize: Int { config.vocabularySize }
    public var kvHeads: [Int] { languageModel.kvHeads }
    public var kvCacheStart: KVCacheStart { .deferred }
    public var loraLayers: [Module] { languageModel.model.layers }

    /// Final-norm hidden states of the text decoder for `input`, `(B, L, hiddenSize)`: the
    /// tensor the LM head consumes, built as `prepare` builds it, without the head or a cache.
    @_spi(GemmaEncoder) public func hiddenStates(_ input: LMInput) throws -> MLXArray {
        guard input.image != nil || input.video != nil || input.audio != nil else {
            return languageModel.model(input.text.tokens).hidden
        }
        let (inputsEmbeds, perLayerInputs, tokenTypeIds) = try multimodalInputs(input)
        return languageModel.model(
            nil, inputsEmbeds: inputsEmbeds, perLayerInputs: perLayerInputs,
            tokenTypeIds: tokenTypeIds
        ).hidden
    }

    /// Multimodal placeholder token IDs that must never be sampled as text.
    /// Seeded from the model configuration; the model factory merges
    /// `suppress_tokens` from `generation_config.json` on top.
    /// See `SuppressedTokensProviding` in MLXLMCommon.
    public var suppressedTokenIds: Set<Int>

    public init(_ config: Gemma4UnifiedConfiguration) {
        self.config = config
        self.suppressedTokenIds = Set(
            [
                config.imageTokenId, config.audioTokenId, config.videoTokenId,
                config.boiTokenId, config.eoiTokenId, config.boaTokenId, config.eoaTokenId,
            ].compactMap { $0 })
        self._languageModel.wrappedValue = Gemma4TextLanguageModel(config.textConfiguration)
        if let visionConfiguration = config.visionConfiguration {
            self._visionEmbedder.wrappedValue = Gemma4UnifiedVisionEmbedder(
                config: visionConfiguration)
            self._embedVision.wrappedValue = Gemma4MultimodalEmbedder(
                embeddingDim: visionConfiguration.outputProjectionDimensions,
                textHiddenSize: config.textConfiguration.hiddenSize,
                eps: visionConfiguration.rmsNormEps
            )
        }
        if let audioConfiguration = config.audioConfiguration {
            self._embedAudio.wrappedValue = Gemma4MultimodalEmbedder(
                embeddingDim: audioConfiguration.outputProjectionDimensions,
                textHiddenSize: config.textConfiguration.hiddenSize,
                eps: audioConfiguration.rmsNormEps
            )
        }
        super.init()
    }

    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    private func getImageFeatures(
        pixelValues: MLXArray,
        imagePositionIds: MLXArray?
    ) throws -> MLXArray {
        guard let visionEmbedder, let embedVision else {
            throw VLMError.processing("Vision inputs were provided, but vision_config is missing.")
        }
        var projected = embedVision(visionEmbedder(pixelValues, imagePositionIds: imagePositionIds))
        if let imagePositionIds {
            let validMask =
                (imagePositionIds[0..., 0..., 0] .!= -1)
                | (imagePositionIds[0..., 0..., 1] .!= -1)
            projected = gemma4CompactPrefixRows(features: projected, validMask: validMask)
        } else {
            projected = projected.reshaped(-1, projected.dim(-1))
        }
        return projected
    }

    private func getAudioFeatures(features: MLXArray, mask: MLXArray?) throws -> MLXArray {
        guard let embedAudio, let audioConfiguration = config.audioConfiguration else {
            throw VLMError.processing("Audio inputs were provided, but audio_config is missing.")
        }
        let frames = features.ndim == 2 ? features.expandedDimensions(axis: 0) : features
        guard frames.ndim == 3, frames.dim(1) > 0,
            frames.dim(2) == audioConfiguration.outputProjectionDimensions
        else {
            throw VLMError.processing("Gemma4 Unified audio features have an invalid shape.")
        }
        var projected = embedAudio(frames)
        if let mask {
            let validity = mask.ndim == 1 ? mask.expandedDimensions(axis: 0) : mask
            guard validity.shape == [frames.dim(0), frames.dim(1)] else {
                throw VLMError.processing("Gemma4 Unified audio mask has an invalid shape.")
            }
            projected = gemma4CompactPrefixRows(features: projected, validMask: validity)
        } else {
            projected = projected.reshaped(-1, projected.dim(-1))
        }
        return projected
    }

    private func scatterFeatures(
        inputEmbeds: MLXArray,
        inputIds: MLXArray,
        tokenId: Int?,
        features: MLXArray?,
        kind: String
    ) throws -> MLXArray {
        guard let tokenId, let features else {
            return inputEmbeds
        }
        let tokenMask = inputIds .== tokenId
        let expectedTokens = tokenMask.asType(.int32).sum().item(Int.self)
        guard expectedTokens == features.dim(0) else {
            throw Gemma4Error.multimodalTokenCountMismatch(
                kind: kind, featureTokens: features.dim(0), promptTokens: expectedTokens)
        }
        var expandedMask = expandedDimensions(tokenMask, axis: -1)
        expandedMask = broadcast(expandedMask, to: inputEmbeds.shape)
        return gemma4MaskedScatter(
            inputTensor: inputEmbeds,
            mask: expandedMask,
            source: features.asType(inputEmbeds.dtype)
        )
    }

    /// Embeddings, per-layer inputs and token types for a multimodal `input`, shared by
    /// `prepare` and `hiddenStates(_:)`.
    private func multimodalInputs(_ input: LMInput) throws -> (MLXArray, MLXArray?, MLXArray) {
        let (inputsEmbeds, perLayerInputs) = try getInputEmbeddings(
            inputIds: input.text.tokens,
            pixelValues: input.image?.pixels,
            imagePositionIds: input.image?.positionIds,
            videoPixelValues: input.video?.pixels,
            videoPositionIds: input.video?.positionIds,
            audioFeatures: input.audio?.features,
            audioMask: input.audio?.mask
        )
        let tokenTypeIds = gemma4TokenTypeIds(
            inputIds: input.text.tokens,
            imageTokenId: config.imageTokenId,
            videoTokenId: config.videoTokenId,
            audioTokenId: config.audioTokenId
        )
        return (inputsEmbeds, perLayerInputs, tokenTypeIds)
    }

    private func getInputEmbeddings(
        inputIds: MLXArray,
        pixelValues: MLXArray? = nil,
        imagePositionIds: MLXArray? = nil,
        videoPixelValues: MLXArray? = nil,
        videoPositionIds: MLXArray? = nil,
        audioFeatures: MLXArray? = nil,
        audioMask: MLXArray? = nil
    ) throws -> (MLXArray, MLXArray?) {
        var inputsEmbeds = languageModel.model.embedTokens(inputIds)
        inputsEmbeds =
            (inputsEmbeds
            * MLXArray(pow(Float(config.textConfiguration.hiddenSize), 0.5), dtype: .float32))
            .asType(inputsEmbeds.dtype)

        var perLayerInputs: MLXArray? = nil
        if config.textConfiguration.hiddenSizePerLayerInput > 0 {
            var multimodalMask = inputIds .== config.imageTokenId
            if let audioTokenId = config.audioTokenId {
                multimodalMask = multimodalMask | (inputIds .== audioTokenId)
            }
            if let videoTokenId = config.videoTokenId {
                multimodalMask = multimodalMask | (inputIds .== videoTokenId)
            }
            let perLayerTokens = MLX.where(
                logicalNot(multimodalMask), inputIds, MLXArray.zeros(like: inputIds))
            perLayerInputs = languageModel.model.getPerLayerInputs(perLayerTokens)
        }

        let imageFeatures =
            if let pixelValues {
                try getImageFeatures(pixelValues: pixelValues, imagePositionIds: imagePositionIds)
            } else {
                nil as MLXArray?
            }
        inputsEmbeds = try scatterFeatures(
            inputEmbeds: inputsEmbeds,
            inputIds: inputIds,
            tokenId: config.imageTokenId,
            features: imageFeatures,
            kind: "image"
        )

        let videoFeatures =
            if let videoPixelValues {
                try getImageFeatures(
                    pixelValues: videoPixelValues, imagePositionIds: videoPositionIds)
            } else {
                nil as MLXArray?
            }
        inputsEmbeds = try scatterFeatures(
            inputEmbeds: inputsEmbeds,
            inputIds: inputIds,
            tokenId: config.videoTokenId,
            features: videoFeatures,
            kind: "video"
        )

        let audioFeatures =
            if let audioFeatures {
                try getAudioFeatures(features: audioFeatures, mask: audioMask)
            } else {
                nil as MLXArray?
            }
        inputsEmbeds = try scatterFeatures(
            inputEmbeds: inputsEmbeds,
            inputIds: inputIds,
            tokenId: config.audioTokenId,
            features: audioFeatures,
            kind: "audio"
        )

        return (inputsEmbeds, perLayerInputs)
    }

    /// A warm `cache` must not end inside an image's soft tokens: the cached tokens
    /// of that image could not attend to the rest of it.
    public func prepare(
        _ input: LMInput, cache: [any KVCache], state _: LMOutput.State?, prefill: PrefillParameters
    ) throws
        -> PrepareResult
    {
        if input.image == nil, input.video == nil, input.audio == nil {
            return try gemma4PrepareTextOnly(
                input, cache: cache, prefill: prefill, languageModel: languageModel)
        }

        let (inputsEmbeds, perLayerInputs, tokenTypeIds) = try multimodalInputs(input)
        let result = languageModel(
            nil,
            cache: cache.map { $0 },
            inputsEmbeds: inputsEmbeds,
            perLayerInputs: perLayerInputs,
            tokenTypeIds: tokenTypeIds
        )
        let total = inputsEmbeds.dim(1)
        prefill.progress?(total, total)
        return .logits(result)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        let logits = languageModel(inputs, cache: cache?.map { $0 })
        return logits.logits
    }

    /// MTP-aware `LanguageModel` entry point. Reads `mtpEmitFlagKey` from
    /// the incoming `state` and threads it through to `Gemma4TextLanguageModel`;
    /// the returned `LMOutput` carries `mtpLastHiddenStatesKey` and
    /// `mtpSharedKVStatesKey` populated when the flag is set, empty otherwise.
    /// Overrides the protocol-extension default at `LanguageModel` which
    /// would discard `state`. Mirrors `Gemma4.callAsFunction(_:cache:state:)`.
    public func callAsFunction(
        _ input: LMInput.Text, cache: [any KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let emit = state?[mtpEmitFlagKey] ?? false
        return languageModel(
            input.tokens, cache: cache?.map { $0 },
            emitDrafterState: emit
        )
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var filtered: [String: MLXArray] = [:]
        filtered.reserveCapacity(weights.count)
        for (key, value) in weights {
            if key == "lm_head.weight" {
                continue
            }
            if embedAudio == nil && key.contains("embed_audio") {
                continue
            }
            if visionEmbedder == nil
                && (key.contains("vision_embedder") || key.contains("embed_vision"))
            {
                continue
            }
            filtered[key] = value
        }
        return languageModel.sanitize(weights: filtered)
    }
}

// MARK: - Checkpoint components

extension Gemma4: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Gemma4Checkpoint.components
    }
}

extension Gemma4Unified: ModelComponentsProviding {
    public var modelComponents: [ModelComponent: [CheckpointComponent]] {
        Gemma4Checkpoint.components
    }
}

// MARK: - Prepared input splitting

/// The suffix text of an image-only Gemma 4 `input` and the images it keeps, or `nil`
/// when the cut cannot match a cold prefill.
///
/// Each image owns one run of `imageTokenId` placeholders, in order. A cut inside a
/// run is refused: the cached half of the image could not attend to the other half.
/// A cut past the last run keeps no images.
private func gemma4SplitImagePrompt(
    _ input: LMInput,
    droppingFirst prefixTokenCount: Int,
    imageCount: Int,
    imageTokenId: Int,
    otherMediaTokenIds: [Int?]
) -> (text: LMInput.Text, keptImages: Range<Int>)? {
    guard input.video == nil, input.audio == nil, imageCount > 0 else { return nil }

    let tokens = input.text.tokens
    guard tokens.ndim == 2, tokens.dim(0) == 1 else { return nil }
    let ids = tokens.asArray(Int.self)
    guard prefixTokenCount > 0, prefixTokenCount < ids.count else { return nil }

    // A mask that masks nothing can be sliced with the tokens; anything else is real padding.
    guard input.text.masksNothing else { return nil }
    // Placeholders for media this input carries no payload for.
    for tokenId in otherMediaTokenIds.compactMap({ $0 }) where ids.contains(tokenId) {
        return nil
    }

    var runs: [Range<Int>] = []
    var index = 0
    while index < ids.count {
        guard ids[index] == imageTokenId else {
            index += 1
            continue
        }
        let start = index
        while index < ids.count, ids[index] == imageTokenId { index += 1 }
        runs.append(start ..< index)
    }
    guard runs.count == imageCount else { return nil }
    let cutsAnImage = runs.contains {
        $0.lowerBound < prefixTokenCount && prefixTokenCount < $0.upperBound
    }
    guard !cutsAnImage else { return nil }

    let dropped = runs.prefix { $0.upperBound <= prefixTokenCount }.count
    let suffixIds = Array(ids[prefixTokenCount...])
    let suffixTokens = MLXArray(suffixIds).expandedDimensions(axis: 0)
    let suffixMask = input.text.mask.map { ones([1, suffixIds.count]).asType($0.dtype) }
    return (LMInput.Text(tokens: suffixTokens, mask: suffixMask), dropped ..< imageCount)
}

extension Gemma4: PreparedInputSplitting {

    /// Keep the images whose soft tokens fall in the suffix. Each image runs through
    /// the vision tower on its own, so dropping cached images leaves the rest unchanged.
    ///
    /// Returns `nil` for video, for a cut inside an image, and for a payload that does
    /// not hold one image per placeholder run.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        guard let image = input.image, image.positionIds == nil, image.pixels.ndim == 4
        else { return nil }
        let imageCount = image.pixels.dim(0)
        if let frames = image.frames, frames.count != imageCount { return nil }

        guard
            let split = gemma4SplitImagePrompt(
                input, droppingFirst: prefixTokenCount, imageCount: imageCount,
                imageTokenId: config.imageTokenId,
                otherMediaTokenIds: [config.videoTokenId, config.audioTokenId])
        else { return nil }

        let kept = split.keptImages
        return LMInput(
            text: split.text,
            image: kept.isEmpty
                ? nil
                : LMInput.ProcessedImage(
                    pixels: image.pixels[kept.lowerBound ..< kept.upperBound],
                    frames: image.frames.map { Array($0[kept]) }))
    }
}

extension Gemma4Unified: PreparedInputSplitting {

    /// Keep the images whose soft tokens fall in the suffix, with their rows of
    /// position ids. The vision embedder works on each patch alone, so dropping
    /// cached images leaves the rest unchanged.
    ///
    /// Returns `nil` for video or audio, for a cut inside an image, and for a payload
    /// that does not hold one image per placeholder run.
    public func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int)
        -> LMInput?
    {
        guard let image = input.image, let positionIds = image.positionIds,
            image.pixels.ndim == 3, positionIds.ndim == 3
        else { return nil }
        let imageCount = image.pixels.dim(0)
        guard positionIds.dim(0) == imageCount else { return nil }
        if let frames = image.frames, frames.count != imageCount { return nil }

        guard
            let split = gemma4SplitImagePrompt(
                input, droppingFirst: prefixTokenCount, imageCount: imageCount,
                imageTokenId: config.imageTokenId,
                otherMediaTokenIds: [config.videoTokenId, config.audioTokenId])
        else { return nil }

        let kept = split.keptImages
        return LMInput(
            text: split.text,
            image: kept.isEmpty
                ? nil
                : LMInput.ProcessedImage(
                    pixels: image.pixels[kept.lowerBound ..< kept.upperBound],
                    positionIds: positionIds[kept.lowerBound ..< kept.upperBound],
                    frames: image.frames.map { Array($0[kept]) }))
    }
}

// MARK: - MTP drafter target access

/// A Gemma 4 - family VLM whose text stack is the shared
/// `Gemma4TextBackbone`. The MTP drafter
/// (`Gemma4AssistantDraftModel.draftBlock`) casts its `target` to this
/// protocol instead of dispatching on concrete classes, so it stays agnostic
/// of which Gemma 4 variant wraps the backbone.
///
/// The fork's `Gemma4` uses the MLXLLM text tower and does not conform. Gemma 4
/// MTP for that model runs through the MLXLLM drafter path.
protocol Gemma4BackboneProviding {
    /// The text backbone whose `embedTokens` / `embedScale` the drafter
    /// shares with the target.
    var textBackbone: Gemma4TextBackbone { get }
}

extension Gemma4Unified: Gemma4BackboneProviding {
    var textBackbone: Gemma4TextBackbone { languageModel.model }
}

// MARK: - Gemma 4 Unified processor

public struct Gemma4UnifiedProcessorConfiguration: Decodable, Sendable {
    public let processorClass: String
    public let doResize: Bool
    public let doRescale: Bool
    public let rescaleFactor: CGFloat
    public let doNormalize: Bool
    public let imageMean: [CGFloat]
    public let imageStd: [CGFloat]
    public let imageSeqLength: Int
    public let audioSeqLength: Int
    public let audioMsPerToken: Int
    public let patchSize: Int
    public let poolingKernelSize: Int
    public let modelPatchSize: Int
    public let maxSoftTokens: Int
    public let size: Gemma3ProcessorConfiguration.ImageSize?
    public let imageTokenId: Int
    public let audioTokenId: Int
    public let videoTokenId: Int?
    public let boiTokenId: Int
    public let eoiTokenId: Int?
    public let boaTokenId: Int
    public let eoaTokenId: Int
    public let audioSampleRate: Int
    public let audioSamplesPerToken: Int
    public let videoSoftTokensPerFrame: Int
    public let videoMaxFrames: Int

    private struct ImageProcessorConfiguration: Decodable, Sendable {
        let doResize: Bool?
        let doRescale: Bool?
        let rescaleFactor: CGFloat?
        let doNormalize: Bool?
        let imageMean: [CGFloat]?
        let imageStd: [CGFloat]?
        let patchSize: Int?
        let poolingKernelSize: Int?
        let modelPatchSize: Int?
        let maxSoftTokens: Int?
        let numSoftTokens: Int?
        let size: Gemma3ProcessorConfiguration.ImageSize?

        enum CodingKeys: String, CodingKey {
            case doResize = "do_resize"
            case doRescale = "do_rescale"
            case rescaleFactor = "rescale_factor"
            case doNormalize = "do_normalize"
            case imageMean = "image_mean"
            case imageStd = "image_std"
            case patchSize = "patch_size"
            case poolingKernelSize = "pooling_kernel_size"
            case modelPatchSize = "model_patch_size"
            case maxSoftTokens = "max_soft_tokens"
            case numSoftTokens = "num_soft_tokens"
            case size
        }
    }

    private struct FeatureExtractorConfiguration: Decodable, Sendable {
        let samplingRate: Int?
        let audioSamplesPerToken: Int?

        enum CodingKeys: String, CodingKey {
            case samplingRate = "sampling_rate"
            case audioSamplesPerToken = "audio_samples_per_token"
        }
    }

    private struct VideoProcessorConfiguration: Decodable, Sendable {
        let maxSoftTokens: Int?
        let numFrames: Int?

        enum CodingKeys: String, CodingKey {
            case maxSoftTokens = "max_soft_tokens"
            case numFrames = "num_frames"
        }
    }

    enum CodingKeys: String, CodingKey {
        case processorClass = "processor_class"
        case imageProcessor = "image_processor"
        case featureExtractor = "feature_extractor"
        case videoProcessor = "video_processor"
        case doResize = "do_resize"
        case doRescale = "do_rescale"
        case rescaleFactor = "rescale_factor"
        case doNormalize = "do_normalize"
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case imageSeqLength = "image_seq_length"
        case audioSeqLength = "audio_seq_length"
        case audioMsPerToken = "audio_ms_per_token"
        case patchSize = "patch_size"
        case poolingKernelSize = "pooling_kernel_size"
        case modelPatchSize = "model_patch_size"
        case maxSoftTokens = "max_soft_tokens"
        case numSoftTokens = "num_soft_tokens"
        case size
        case imageTokenId = "image_token_id"
        case audioTokenId = "audio_token_id"
        case videoTokenId = "video_token_id"
        case boiTokenId = "boi_token_id"
        case eoiTokenId = "eoi_token_id"
        case boaTokenId = "boa_token_id"
        case eoaTokenId = "eoa_token_id"
        case eoaTokenIndex = "eoa_token_index"
        case audioSampleRate = "audio_sampling_rate"
        case audioSamplesPerToken = "audio_samples_per_token"
        case videoSoftTokensPerFrame = "video_soft_tokens_per_frame"
        case visionSoftTokensPerVideoFrame = "vision_soft_tokens_per_video_frame"
        case videoMaxFrames = "video_max_frames"
    }

    public init(from decoder: any Swift.Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let imageProcessor = try c.decodeIfPresent(
            ImageProcessorConfiguration.self, forKey: CodingKeys.imageProcessor)
        let featureExtractor = try c.decodeIfPresent(
            FeatureExtractorConfiguration.self, forKey: CodingKeys.featureExtractor)
        let videoProcessor = try c.decodeIfPresent(
            VideoProcessorConfiguration.self, forKey: CodingKeys.videoProcessor)

        processorClass =
            try c.decodeIfPresent(String.self, forKey: CodingKeys.processorClass)
            ?? "Gemma4UnifiedProcessor"
        doResize =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.doResize)
            ?? imageProcessor?.doResize
            ?? true
        doRescale =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.doRescale)
            ?? imageProcessor?.doRescale
            ?? true
        rescaleFactor =
            try c.decodeIfPresent(CGFloat.self, forKey: CodingKeys.rescaleFactor)
            ?? imageProcessor?.rescaleFactor
            ?? (1.0 / 255.0)
        doNormalize =
            try c.decodeIfPresent(Bool.self, forKey: CodingKeys.doNormalize)
            ?? imageProcessor?.doNormalize
            ?? false
        imageMean =
            try c.decodeIfPresent([CGFloat].self, forKey: CodingKeys.imageMean)
            ?? imageProcessor?.imageMean
            ?? [0.5, 0.5, 0.5]
        imageStd =
            try c.decodeIfPresent([CGFloat].self, forKey: CodingKeys.imageStd)
            ?? imageProcessor?.imageStd
            ?? [0.5, 0.5, 0.5]
        patchSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.patchSize)
            ?? imageProcessor?.patchSize
            ?? 16
        poolingKernelSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.poolingKernelSize)
            ?? imageProcessor?.poolingKernelSize
            ?? 3
        modelPatchSize =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.modelPatchSize)
            ?? imageProcessor?.modelPatchSize
            ?? patchSize * poolingKernelSize
        maxSoftTokens =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.maxSoftTokens)
            ?? c.decodeIfPresent(Int.self, forKey: CodingKeys.numSoftTokens)
            ?? imageProcessor?.maxSoftTokens
            ?? imageProcessor?.numSoftTokens
            ?? 280
        imageSeqLength =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.imageSeqLength) ?? maxSoftTokens
        audioSeqLength =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioSeqLength) ?? 750
        audioMsPerToken =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioMsPerToken) ?? 40
        size =
            try c.decodeIfPresent(
                Gemma3ProcessorConfiguration.ImageSize.self, forKey: CodingKeys.size)
            ?? imageProcessor?.size
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.imageTokenId) ?? 258_880
        audioTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioTokenId) ?? 258_881
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.videoTokenId) ?? 258_884
        boiTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.boiTokenId) ?? 255_999
        eoiTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.eoiTokenId) ?? 258_882
        boaTokenId = try c.decodeIfPresent(Int.self, forKey: CodingKeys.boaTokenId) ?? 256_000
        eoaTokenId =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.eoaTokenId)
            ?? c.decodeIfPresent(Int.self, forKey: CodingKeys.eoaTokenIndex)
            ?? 258_883
        audioSampleRate =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioSampleRate)
            ?? featureExtractor?.samplingRate
            ?? 16_000
        audioSamplesPerToken =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.audioSamplesPerToken)
            ?? featureExtractor?.audioSamplesPerToken
            ?? 640
        videoSoftTokensPerFrame =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.videoSoftTokensPerFrame)
            ?? c.decodeIfPresent(Int.self, forKey: CodingKeys.visionSoftTokensPerVideoFrame)
            ?? videoProcessor?.maxSoftTokens
            ?? 70
        videoMaxFrames =
            try c.decodeIfPresent(Int.self, forKey: CodingKeys.videoMaxFrames)
            ?? videoProcessor?.numFrames
            ?? 32
    }

    public var imageMeanTuple: (CGFloat, CGFloat, CGFloat) {
        (imageMean[0], imageMean[1], imageMean[2])
    }

    public var imageStdTuple: (CGFloat, CGFloat, CGFloat) {
        (imageStd[0], imageStd[1], imageStd[2])
    }

    public var fixedSize: CGSize {
        let patchesPerSide = max(1, Int(floor(sqrt(Double(maxSoftTokens)))))
        let side = patchesPerSide * patchSize * poolingKernelSize
        return CGSize(width: side, height: side)
    }

    public func imageSoftTokenBudget(forDetail detail: String?) -> Int {
        switch detail?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "high", "original":
            return max(maxSoftTokens, 560)
        case "low":
            return min(maxSoftTokens, 140)
        default:
            return maxSoftTokens
        }
    }

    public func aspectRatioPreservingSize(for imageSize: CGSize) throws -> CGSize {
        try aspectRatioPreservingSize(for: imageSize, maxTokens: maxSoftTokens)
    }

    public func aspectRatioPreservingSize(for imageSize: CGSize, maxTokens budget: Int) throws
        -> CGSize
    {
        let width = max(1, Int(ceil(imageSize.width)))
        let height = max(1, Int(ceil(imageSize.height)))
        let sideMultiple = max(1, patchSize * poolingKernelSize)
        let maxTokens = max(1, budget)

        let targetPixels = Double(maxTokens * sideMultiple * sideMultiple)
        let resizeFactor = sqrt(targetPixels / Double(width * height))

        var targetWidth =
            Int(floor(Double(width) * resizeFactor / Double(sideMultiple))) * sideMultiple
        var targetHeight =
            Int(floor(Double(height) * resizeFactor / Double(sideMultiple))) * sideMultiple

        if targetWidth == 0 && targetHeight == 0 {
            throw VLMError.processing("Image is too small to resize for Gemma4 unified vision.")
        } else if targetHeight == 0 {
            targetHeight = sideMultiple
            targetWidth = max(
                sideMultiple,
                min(
                    maxTokens * sideMultiple,
                    Int(floor(Double(width) / Double(height))) * sideMultiple))
        } else if targetWidth == 0 {
            targetWidth = sideMultiple
            targetHeight = max(
                sideMultiple,
                min(
                    maxTokens * sideMultiple,
                    Int(floor(Double(height) / Double(width))) * sideMultiple))
        }

        return CGSize(width: targetWidth, height: targetHeight)
    }
}

public struct Gemma4UnifiedProcessor: UserInputProcessor {
    private let config: Gemma4UnifiedProcessorConfiguration
    private let tokenizer: any Tokenizer

    public init(_ config: Gemma4UnifiedProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    private func patchify(
        _ pixelValues: MLXArray, budget: Int, padTo: Int? = nil
    ) -> (MLXArray, MLXArray, Int, THW) {
        let paddedBudget = max(budget, padTo ?? budget)
        let channels = pixelValues.dim(1)
        let height = pixelValues.dim(2)
        let width = pixelValues.dim(3)
        let patchHeight = height / config.modelPatchSize
        let patchWidth = width / config.modelPatchSize
        let realCount = min(patchHeight * patchWidth, budget)
        let patchDim = config.modelPatchSize * config.modelPatchSize * channels

        var patches = pixelValues.reshaped(
            1, channels, patchHeight, config.modelPatchSize, patchWidth, config.modelPatchSize)
        patches = patches.transposed(0, 2, 4, 3, 5, 1)
        patches = patches.reshaped(patchHeight * patchWidth, patchDim)
        if realCount < patches.dim(0) {
            patches = patches[..<realCount, 0...]
        }
        if realCount < paddedBudget {
            patches = padded(patches, widths: [.init((0, paddedBudget - realCount)), 0])
        }

        var positionValues: [Int32] = []
        positionValues.reserveCapacity(paddedBudget * 2)
        var emitted = 0
        for y in 0 ..< patchHeight {
            for x in 0 ..< patchWidth where emitted < realCount {
                positionValues.append(Int32(x))
                positionValues.append(Int32(y))
                emitted += 1
            }
        }
        while emitted < paddedBudget {
            positionValues.append(-1)
            positionValues.append(-1)
            emitted += 1
        }
        let positions = MLXArray(positionValues, [paddedBudget, 2])
        return (patches, positions, realCount, THW(1, height, width))
    }

    private func processFrame(
        _ image: CIImage, processing: UserInput.Processing?, budget: Int, padTo: Int? = nil
    ) throws -> (patches: MLXArray, positions: MLXArray, tokenCount: Int, frame: THW) {
        let processedImage = MediaProcessing.apply(image, processing: processing)
        let srgbImage = MediaProcessing.inSRGBToneCurveSpace(processedImage)
        let resizedImage =
            if config.doResize {
                try MediaProcessing.resampleBicubic(
                    srgbImage,
                    to: config.aspectRatioPreservingSize(
                        for: srgbImage.extent.size, maxTokens: budget))
            } else {
                srgbImage
            }
        var pixelValues = MediaProcessing.asMLXArray(resizedImage)
        let rescaleMultiplier = Float(config.doRescale ? config.rescaleFactor * 255 : 255)
        if rescaleMultiplier != 1 {
            pixelValues = pixelValues * MLXArray(rescaleMultiplier, dtype: pixelValues.dtype)
        }
        if config.doNormalize {
            let mean = MLXArray(
                config.imageMean.map { Float($0) }, [1, config.imageMean.count, 1, 1]
            ).asType(pixelValues.dtype)
            let std = MLXArray(
                config.imageStd.map { Float($0) }, [1, config.imageStd.count, 1, 1]
            ).asType(pixelValues.dtype)
            pixelValues = (pixelValues - mean) / std
        }
        return patchify(pixelValues, budget: budget, padTo: padTo)
    }

    public func preprocess(
        images: [CIImage],
        processing: UserInput.Processing?,
        details: [String?]? = nil
    ) throws -> (
        pixels: MLXArray, positionIds: MLXArray, tokenCounts: [Int], frames: [THW]
    ) {
        let budgets = images.indices.map { idx in
            let detail = details.flatMap { idx < $0.count ? $0[idx] : nil }
            return config.imageSoftTokenBudget(forDetail: detail)
        }
        let maxBudget = budgets.max() ?? config.maxSoftTokens
        var patchRows: [MLXArray] = []
        var positionRows: [MLXArray] = []
        var tokenCounts: [Int] = []
        var frames: [THW] = []

        for (image, budget) in zip(images, budgets) {
            let (patches, positions, tokenCount, frame) = try processFrame(
                image, processing: processing, budget: budget, padTo: maxBudget)
            patchRows.append(patches)
            positionRows.append(positions)
            tokenCounts.append(tokenCount)
            frames.append(frame)
        }

        return (
            pixels: stacked(patchRows, axis: 0),
            positionIds: stacked(positionRows, axis: 0),
            tokenCounts: tokenCounts,
            frames: frames
        )
    }

    public func processVideos(_ videos: [UserInput.Video], processing: UserInput.Processing?)
        async throws -> (
            pixels: MLXArray, positionIds: MLXArray,
            tokenCounts: [[Int]], timestamps: [[Double]]
        )
    {
        guard !videos.isEmpty, config.videoMaxFrames > 0, config.videoSoftTokensPerFrame > 0 else {
            throw VLMError.processing(
                "Gemma4 Unified video processing requires a video and a positive frame budget.")
        }
        var patchRows: [MLXArray] = []
        var positionRows: [MLXArray] = []
        var tokenCounts: [[Int]] = []
        var timestamps: [[Double]] = []

        for video in videos {
            let sequence = try await MediaProcessing.asProcessedSequence(
                video, processing: processing?.video ?? .init(), targetFPS: { _ in 1.0 },
                maxFrames: config.videoMaxFrames
            ) { frame in
                let processedImage = MediaProcessing.apply(frame.frame, processing: processing)
                let srgbImage = MediaProcessing.inSRGBToneCurveSpace(processedImage)
                let resizedImage =
                    if config.doResize {
                        try MediaProcessing.resampleBicubic(
                            srgbImage,
                            to: config.aspectRatioPreservingSize(
                                for: srgbImage.extent.size,
                                maxTokens: config.videoSoftTokensPerFrame))
                    } else {
                        srgbImage
                    }
                return VideoFrame(frame: resizedImage, timeStamp: frame.timeStamp)
            }
            guard !sequence.frames.isEmpty, sequence.frames.count == sequence.timestamps.count
            else {
                throw VLMError.processing(
                    "Gemma4 Unified could not extract timestamped video frames.")
            }
            var videoTokenCounts: [Int] = []
            for frame in sequence.frames {
                var pixelValues = frame
                let rescaleMultiplier = Float(config.doRescale ? config.rescaleFactor * 255 : 255)
                if rescaleMultiplier != 1 {
                    pixelValues =
                        pixelValues * MLXArray(rescaleMultiplier, dtype: pixelValues.dtype)
                }
                if config.doNormalize {
                    let mean = MLXArray(
                        config.imageMean.map { Float($0) }, [1, config.imageMean.count, 1, 1]
                    ).asType(pixelValues.dtype)
                    let std = MLXArray(
                        config.imageStd.map { Float($0) }, [1, config.imageStd.count, 1, 1]
                    ).asType(pixelValues.dtype)
                    pixelValues = (pixelValues - mean) / std
                }
                let (patches, positions, tokenCount, _) = patchify(
                    pixelValues, budget: config.videoSoftTokensPerFrame)
                patchRows.append(patches)
                positionRows.append(positions)
                videoTokenCounts.append(tokenCount)
            }
            tokenCounts.append(videoTokenCounts)
            timestamps.append(sequence.timestamps.map { $0.seconds })
        }
        return (
            pixels: stacked(patchRows, axis: 0),
            positionIds: stacked(positionRows, axis: 0),
            tokenCounts: tokenCounts,
            timestamps: timestamps
        )
    }

    private func prepareAudio(_ audios: [UserInput.Audio]) async throws -> (
        audio: LMInput.ProcessedAudio, tokenCounts: [Int]
    ) {
        let samplesPerToken = config.audioSamplesPerToken
        let (maximumSamples, overflow) = config.audioSeqLength.multipliedReportingOverflow(
            by: samplesPerToken)
        guard config.audioSampleRate > 0, samplesPerToken > 0, config.audioSeqLength > 0,
            !overflow
        else {
            throw VLMError.processing("Gemma4 Unified audio processor configuration is invalid.")
        }
        var processing = UserInput.AudioProcessing()
        processing.sampleRate = Double(config.audioSampleRate)
        var featureRows: [MLXArray] = []
        var maskRows: [MLXArray] = []
        var tokenCounts: [Int] = []
        for audio in audios {
            var waveform = try await audio.asMLXArray(processing: processing).flattened()
                .asType(.float32)
            let count = min(waveform.dim(0), maximumSamples)
            guard count > 0 else {
                throw VLMError.processing("Audio input contains no samples.")
            }
            waveform = waveform[..<count]
            // Unified projects waveform frames directly. One frame is one soft token.
            let tokens = (count - 1) / samplesPerToken + 1
            let padding = tokens * samplesPerToken - count
            if padding > 0 {
                waveform = padded(waveform, widths: [.init((0, padding))])
            }
            featureRows.append(waveform.reshaped(1, tokens, samplesPerToken))
            maskRows.append(MLXArray.ones([1, tokens], dtype: .bool))
            tokenCounts.append(tokens)
        }

        let maxFrames = tokenCounts.max() ?? 0
        for index in featureRows.indices {
            let padding = maxFrames - tokenCounts[index]
            if padding > 0 {
                featureRows[index] = padded(
                    featureRows[index], widths: [0, .init((0, padding)), 0])
                maskRows[index] = padded(
                    maskRows[index].asType(.int32), widths: [0, .init((0, padding))]
                ).asType(.bool)
            }
        }
        return (
            LMInput.ProcessedAudio(
                features: concatenated(featureRows, axis: 0), mask: concatenated(maskRows, axis: 0)),
            tokenCounts
        )
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        let messages = Gemma4MessageGenerator().generate(
            from: input.removingSpecialTokenLabels(using: tokenizer))

        var promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools,
            additionalContext: input.additionalContext)

        if input.images.isEmpty && input.videos.isEmpty && input.audios.isEmpty {
            // No mask: one unpadded sequence needs none, and a mask stops prompt-cache reuse.
            return LMInput(tokens: MLXArray(promptTokens).expandedDimensions(axis: 0))
        }

        var processedImage: LMInput.ProcessedImage?
        if !input.images.isEmpty {
            let imageData = try preprocess(
                images: input.images.map { try $0.asCIImage() },
                processing: input.processing,
                details: input.images.map(\.detail)
            )
            processedImage = LMInput.ProcessedImage(
                pixels: imageData.pixels,
                positionIds: imageData.positionIds,
                frames: imageData.frames,
                outputLengths: imageData.tokenCounts
            )

            var imageIndex = 0
            var expandedTokens: [Int] = []
            expandedTokens.reserveCapacity(
                promptTokens.count + imageData.tokenCounts.reduce(0, +))
            for token in promptTokens {
                if token == config.imageTokenId {
                    let count =
                        imageIndex < imageData.tokenCounts.count
                        ? imageData.tokenCounts[imageIndex]
                        : config.imageSeqLength
                    expandedTokens.append(config.boiTokenId)
                    expandedTokens.append(
                        contentsOf: Array(repeating: config.imageTokenId, count: count))
                    if let eoiTokenId = config.eoiTokenId {
                        expandedTokens.append(eoiTokenId)
                    }
                    imageIndex += 1
                } else {
                    expandedTokens.append(token)
                }
            }
            promptTokens = expandedTokens
        }

        var processedVideo: LMInput.ProcessedVideo?
        if !input.videos.isEmpty {
            guard let videoTokenId = config.videoTokenId,
                promptTokens.filter({ $0 == videoTokenId }).count == input.videos.count
            else {
                throw VLMError.processing(
                    "Gemma4 Unified video placeholders do not match the supplied videos.")
            }
            let videoData = try await processVideos(input.videos, processing: input.processing)
            processedVideo = LMInput.ProcessedVideo(
                pixels: videoData.pixels, positionIds: videoData.positionIds)
            var expandedTokens: [Int] = []
            var videoIndex = 0
            for token in promptTokens {
                if token == videoTokenId {
                    let frames = zip(
                        videoData.tokenCounts[videoIndex], videoData.timestamps[videoIndex])
                    for (frameIndex, frame) in frames.enumerated() {
                        let (count, seconds) = frame
                        let prefix =
                            (frameIndex == 0 ? "" : " ")
                            + gemma4VideoTimestampText(seconds: seconds) + " "
                        expandedTokens.append(
                            contentsOf: tokenizer.encode(text: prefix, addSpecialTokens: false))
                        expandedTokens.append(config.boiTokenId)
                        expandedTokens.append(
                            contentsOf: Array(repeating: videoTokenId, count: count))
                        if let eoiTokenId = config.eoiTokenId {
                            expandedTokens.append(eoiTokenId)
                        }
                    }
                    videoIndex += 1
                } else {
                    expandedTokens.append(token)
                }
            }
            promptTokens = expandedTokens
        }

        var processedAudio: LMInput.ProcessedAudio?
        if !input.audios.isEmpty {
            guard promptTokens.filter({ $0 == config.audioTokenId }).count == input.audios.count
            else {
                throw VLMError.processing(
                    "Gemma4 Unified audio placeholders do not match the supplied clips.")
            }
            let (audio, tokenCounts) = try await prepareAudio(input.audios)
            processedAudio = audio

            var expandedTokens: [Int] = []
            var audioIndex = 0
            for token in promptTokens {
                if token == config.audioTokenId {
                    let count = tokenCounts[audioIndex]
                    expandedTokens.append(config.boaTokenId)
                    expandedTokens.append(
                        contentsOf: Array(repeating: config.audioTokenId, count: count))
                    expandedTokens.append(config.eoaTokenId)
                    audioIndex += 1
                } else {
                    expandedTokens.append(token)
                }
            }
            promptTokens = expandedTokens
        }

        let promptArray = MLXArray(promptTokens).expandedDimensions(axis: 0)
        let mask = ones(like: promptArray).asType(.int8)
        return LMInput(
            text: .init(tokens: promptArray, mask: mask),
            image: processedImage, video: processedVideo, audio: processedAudio)
    }
}

// MARK: - Chat conventions

extension Gemma4 {
    public var toolCallFormat: ToolCallFormat? { .gemma4 }

    public var reasoningConfig: ReasoningConfig? { .gemma4 }
}

extension Gemma4Unified {
    public var toolCallFormat: ToolCallFormat? { .gemma4 }

    public var reasoningConfig: ReasoningConfig? { .gemma4 }
}

func gemma4VideoTimestampText(seconds: Double) -> String {
    guard seconds.isFinite, seconds > 0, seconds < Double(Int.max) else { return "00:00" }
    let total = Int(seconds)
    return String(format: "%02lld:%02lld", Int64(total / 60), Int64(total % 60))
}
