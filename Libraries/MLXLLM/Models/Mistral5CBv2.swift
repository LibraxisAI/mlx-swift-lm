import MLX
import MLXLMCommon
import MLXNN

extension Mistral5TextConfiguration {
    /// Compact KV layout: sparse attention layers only, each mapped to its `model.layers` index.
    public var cbv2LayerKinds: [CBv2LayerKind] {
        blocks.enumerated().compactMap { layerIndex, spec -> CBv2LayerKind? in
            guard !spec.isLinear else { return nil }
            // Keys carry the DSA index key beside the attention key.
            return CBv2LayerKind(
                attention: .full,
                headDim: headDim + dsa.headDim,
                valueHeadDim: headDim,
                kvHeads: numKeyValueHeads,
                queryHeads: numAttentionHeads,
                modelLayerIndex: layerIndex)
        }
    }

    /// Per-request convolution history and FP32 state of every GDP layer.
    public func cbv2RecurrentStateSpec(
        activationDType: DType = .bfloat16
    ) -> CBv2RecurrentStateSpec {
        let convChannels =
            gdp.nQKHeads * gdp.qkHeadDim * (1 + gdp.numHouseholder)
            + gdp.nVHeads * gdp.vHeadDim * gdp.numHouseholder
        let layers = blocks.enumerated().compactMap {
            layerIndex, spec -> CBv2RecurrentLayerStateSpec? in
            guard spec.isLinear else { return nil }
            return CBv2RecurrentLayerStateSpec(
                modelLayerIndex: layerIndex,
                convShape: [1, max(0, gdp.convKernelSize - 1), convChannels],
                convDType: activationDType,
                ssmShape: [1, gdp.nVHeads, gdp.vHeadDim, gdp.qkHeadDim],
                ssmDType: .float32)
        }
        return CBv2RecurrentStateSpec(layers: layers)
    }

    public var cbv2Capabilities: CBv2ModelCapabilities {
        var capabilities = CBv2ModelCapabilities.initialRecurrentTarget
        capabilities.supportsPackedPrefill = true
        return capabilities
    }
}

extension Mistral5DecoderLayer {
    func cbv2Forward(
        _ streams: MLXArray,
        modelLayerIndex: Int,
        attentionCache: (any CBv2AttendingLayerCache)?,
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        forward(streams) { mixerInput in
            if let gdp = attention as? Mistral5GatedDeltaProduct {
                return gdp.cbv2Forward(
                    mixerInput, modelLayerIndex: modelLayerIndex, recurrentState: recurrentState)
            } else if let attn = attention as? Mistral5SparseAttention, let attentionCache {
                return attn.cbv2Forward(mixerInput, attentionCache: attentionCache)
            } else {
                preconditionFailure(
                    "Mistral 5 CBv2 layer \(modelLayerIndex) has no cache for its mixer: "
                        + "\(type(of: attention))")
            }
        }
    }
}

extension Mistral5TextInnerModel {
    /// Returns the residual streams `[B, L, residuals, D]` before the readout.
    func cbv2Forward(
        _ inputs: MLXArray,
        caches: [any CBv2AttendingLayerCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        precondition(
            caches.count == layers.filter({ !$0.isLinear }).count,
            "Mistral 5 CBv2 requires one cache per sparse attention layer")
        let b = inputs.dim(0)
        precondition(
            recurrentState.count == b,
            "Mistral 5 CBv2 recurrent row count (\(recurrentState.count)) must match batch (\(b))")
        var streams = embedStreams(inputs)
        var attentionIndex = 0
        for (modelLayerIndex, layer) in layers.enumerated() {
            var attentionCache: (any CBv2AttendingLayerCache)?
            if !layer.isLinear {
                let cache = caches[attentionIndex]
                precondition(
                    cache.kind.modelLayerIndex == nil
                        || cache.kind.modelLayerIndex == modelLayerIndex,
                    "Mistral 5 CBv2 attention cache mapped to the wrong model layer")
                attentionCache = cache
                attentionIndex += 1
            }
            streams = layer.cbv2Forward(
                streams,
                modelLayerIndex: modelLayerIndex,
                attentionCache: attentionCache,
                recurrentState: recurrentState)
        }
        return streams
    }
}

extension Mistral5TextModel: CBv2ModelCapabilityProviding, CBv2RecurrentLanguageModelForwardable {
    public var cbv2LayerKinds: [CBv2LayerKind] { configuration.cbv2LayerKinds }

    public var cbv2RecurrentStateSpec: CBv2RecurrentStateSpec {
        configuration.cbv2RecurrentStateSpec(activationDType: model.embedTokens.weight.dtype)
    }

    public var cbv2Capabilities: CBv2ModelCapabilities { configuration.cbv2Capabilities }

    public func newCacheV2(
        makeLayerCache: (_ layerIndex: Int, _ kind: CBv2LayerKind) throws ->
            any CBv2AttendingLayerCache
    ) rethrows -> [any CBv2AttendingLayerCache] {
        try cbv2LayerKinds.enumerated().map { storageIndex, kind in
            try makeLayerCache(kind.modelLayerIndex ?? storageIndex, kind)
        }
    }

    /// Returns logits `[B, L, vocab]`.
    public func cbv2Forward(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        lmHead(
            model.readout(cbv2Streams(tokens, caches: caches, recurrentState: recurrentState)))
    }

    private func cbv2Streams(
        _ tokens: MLXArray, caches: [KVCache],
        recurrentState: [CBv2RecurrentStateEvaluation]
    ) -> MLXArray {
        let attending = caches.map { cache -> any CBv2AttendingLayerCache in
            guard let attending = cache as? any CBv2AttendingLayerCache else {
                preconditionFailure("Mistral 5 CBv2 target received a legacy KV cache")
            }
            return attending
        }
        return model.cbv2Forward(tokens, caches: attending, recurrentState: recurrentState)
    }
}

extension Mistral5TextModel: CBv2RecurrentLanguageModelPrefillForwardable {
    public var cbv2SupportsPackedPrefill: Bool { true }

    public func cbv2RecurrentPrefill(
        _ inputs: MLXArray, inputEmbedding: MLXArray?, cache: [KVCache]?,
        recurrentState: [CBv2RecurrentStateEvaluation], positionIds: MLXArray?,
        requirement: CBv2PrefillRequirement
    ) -> MLXArray {
        precondition(
            inputEmbedding == nil && positionIds == nil,
            "Mistral 5 CBv2 prefill takes text tokens without positions")
        let streams = cbv2Streams(inputs, caches: cache ?? [], recurrentState: recurrentState)
        switch requirement {
        case .evaluationOnly:
            // A small handle that depends on the whole trunk, without the vocabulary projection.
            return streams[0..., -1, 0, 0 ..< 1]
        case .lastPositionLogits:
            return lmHead(model.readout(streams[0..., -1, 0..., 0...]))
        }
    }
}
