// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// ContinuousBatchingV2 serving for text and hybrid models with native cache geometry.
public final class MLXCBv2ServerEngine: MLXServerEngine, @unchecked Sendable {
    private static let defaultKVCacheBytes = 4 << 30

    private let fallback: MLXModelContainerEngine
    private let engine: EngineV2?
    private let prefixCacheEnabled: Bool
    private let supportsCausalVision: Bool
    private let outputLimitEnvironment: [String: String]
    private let requestIDs = RequestIDs()
    private let qwen4Witness: @Sendable () -> Qwen4WitnessWire
    public let engineCapabilities: ServerEngineCapabilities?

    /// `false` means this loaded model is intentionally served by the generic engine.
    public var usesBatching: Bool { engine != nil }

    /// Test initializer injecting an already-constructed `EngineV2` alongside
    /// its container fallback so server concurrency tests can instrument
    /// forward overlap directly.
    init(
        fallback: MLXModelContainerEngine,
        engine: EngineV2,
        supportsCausalVision: Bool = false,
        prefixCacheEnabled: Bool = false,
        outputLimitEnvironment: [String: String] = [:],
        engineCapabilities: ServerEngineCapabilities? = nil,
        qwen4Witness: @escaping @Sendable () -> Qwen4WitnessWire =
            MLXCBv2ServerEngine.defaultQwen4Witness
    ) {
        self.fallback = fallback
        self.engine = engine
        self.supportsCausalVision = supportsCausalVision
        self.prefixCacheEnabled = prefixCacheEnabled
        self.outputLimitEnvironment = outputLimitEnvironment
        self.engineCapabilities = engineCapabilities
        self.qwen4Witness = qwen4Witness
    }

    public init(
        fallback: MLXModelContainerEngine,
        maxConcurrency: Int? = nil,
        kvCacheMB: Int? = nil,
        enablePrefixCache: Bool = false,
        mtpMode: MLXServerMTPMode? = nil,
        mtpMaxDraft: Int? = nil,
        qwen4BatchedQSA: Bool? = nil,
        metrics: ServerMetrics? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        qwen4Witness: @escaping @Sendable () -> Qwen4WitnessWire =
            MLXCBv2ServerEngine.defaultQwen4Witness
    ) async throws {
        self.fallback = fallback
        self.qwen4Witness = qwen4Witness
        self.prefixCacheEnabled = enablePrefixCache
        self.outputLimitEnvironment = environment.filter {
            $0.key == "MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS"
        }
        if let maxConcurrency, maxConcurrency <= 0 {
            throw MLXServerCLIError.invalidPositiveInteger(
                "--max-concurrency", String(maxConcurrency))
        }
        if let mtpMaxDraft, !MLXServerMTPMode.supportedDepthRange.contains(mtpMaxDraft) {
            throw MLXServerCLIError.invalidMTPMaxDraft("--mtp-max-draft", String(mtpMaxDraft))
        }
        if case .fixed(let depth)? = mtpMode, !MLXServerMTPMode.supportedDepthRange.contains(depth)
        {
            throw MLXServerCLIError.invalidMTPMode("--mtp-mode", "fixed:\(depth)")
        }
        let requestedBatchedQSA: Bool
        if let qwen4BatchedQSA {
            requestedBatchedQSA = qwen4BatchedQSA
        } else {
            requestedBatchedQSA = try MLXServerCLI.parseBoolean(
                environment["MLX_SERVER_QWEN4_BATCHED_QSA"],
                option: "MLX_SERVER_QWEN4_BATCHED_QSA")
        }
        let totalCapacity = try Self.kvCapacity(kvCacheMB)
        let partition = try Self.prefixCachePartition(
            totalCapacity: totalCapacity, enabled: enablePrefixCache, environment: environment)
        let residentCapacity = partition.residentBytes
        let cacheCapacity = partition.prefixCacheBytes
        let prefixCacheSource = partition.source
        let modelDir = fallback.modelDirectory
        let modelID = fallback.modelID
        let (engine, supportsCausalVision, serverCapabilities) = try await fallback.model.perform {
            context -> (EngineV2?, Bool, ServerEngineCapabilities?) in
            guard let hooks = Self.hooks(for: context.model) else {
                return (nil, false, nil)
            }
            // Configure Qwen4 batched QSA before backend probes because the first forward pass seals it.
            let qwen4BatchedQSAActive = Self.configureQwen4BatchedAttentionIfRequested(
                requestedBatchedQSA: requestedBatchedQSA,
                explicitMaxConcurrency: maxConcurrency,
                contextModel: context.model,
                hooksModel: hooks.model)
            let adapter = CBv2SteppableLanguageModelAdapter(hooks.model)
            let capabilities =
                (hooks.model as? any CBv2ModelCapabilityProviding)?.cbv2Capabilities
                ?? .attentionOnly
            let isHybridRecurrent =
                (hooks.model as? any CBv2RecurrentLanguageModelForwardable) != nil
            let causalVisionCapable =
                ((context.model as? any QwenVisionSeamModel) != nil
                    && ((context.model as? Qwen4Exp)?.servesVision ?? true)
                    && (hooks.model as? any CBv2PositionedRecurrentEmbeddingForwardable)?
                        .supportsCausalVisionPrefill == true)
                || ((context.model as? Inkling2VLM)?.servesVision == true)

            let backend: any CBv2KVBackend
            let caches: [any CBv2AttendingLayerCache]
            let isPaged: Bool
            if capabilities.requiresNativePagedKV {
                let layerDTypes: [DType]
                if let inkling = hooks.model as? Inkling2VLM {
                    let dtype =
                        inkling.cbv2RecurrentStateSpec.layers.first?.convDType ?? .bfloat16
                    layerDTypes = Array(repeating: dtype, count: hooks.layerKinds.count)
                } else if let inkling = hooks.model as? Inkling2Model {
                    let dtype =
                        inkling.cbv2RecurrentStateSpec.layers.first?.convDType ?? .bfloat16
                    layerDTypes = Array(repeating: dtype, count: hooks.layerKinds.count)
                } else {
                    let probeCaches: [any CBv2AttendingLayerCache]
                    do {
                        probeCaches = try hooks.makeCaches { layerIndex, kind in
                            CBv2LayerCache(layerIndex: layerIndex, kind: kind)
                        }
                    } catch {
                        return (nil, false, nil)
                    }
                    let observed: CBv2NativeKVTypeProbe.Result
                    do {
                        observed = try CBv2NativeKVTypeProbe.run(
                            model: adapter, layerKinds: hooks.layerKinds, caches: probeCaches)
                    } catch {
                        return (nil, false, nil)
                    }
                    layerDTypes = observed.layerDTypes
                }
                let segmentBytes = max(4 << 20, min(64 << 20, residentCapacity / 32))
                let paged: PagedKVBackend
                do {
                    paged = try PagedKVBackend(
                        layerKinds: hooks.layerKinds,
                        config: .init(
                            capacityBytes: residentCapacity,
                            maxPrefillChunk: 512,
                            nominalMaxSequenceLength: 16_384,
                            segmentSizeBytes: segmentBytes,
                            layerDTypes: layerDTypes))
                } catch {
                    return (nil, false, nil)
                }
                guard
                    EngineV2.backendCapabilityViolation(
                        capabilities: capabilities, backend: paged) == nil
                else { return (nil, false, nil) }
                backend = paged
                caches = paged.makeLayerCaches()
                isPaged = true
            } else {
                let contiguous = CBv2ContiguousKVBackend(
                    config: .init(bytesCapacity: residentCapacity))
                guard
                    EngineV2.backendCapabilityViolation(
                        capabilities: capabilities, backend: contiguous) == nil
                else { return (nil, false, nil) }
                do {
                    caches = try hooks.makeCaches { layerIndex, kind in
                        CBv2LayerCache(layerIndex: layerIndex, kind: kind)
                    }
                } catch Gemma4TextModel.CBv2CompatibilityError
                    .fullyBidirectionalAttentionUnsupported
                {
                    return (nil, false, nil)
                }
                backend = contiguous
                isPaged = false
            }

            let mtpAssistant = Self.loadInlineMTPAssistant(
                for: hooks.model, modelDirectory: modelDir)
            let mtpConfig: CBv2MTPConfig
            if mtpAssistant is Inkling2DSparkDrafter {
                mtpConfig = Inkling2DSparkDrafter.defaultMTPConfig()
                    .requiring(Inkling2DSparkDrafter.servingVerificationMode)
            } else if let mtpAssistant {
                let resolved = Self.resolveInlineMTPConfig(
                    drafterMaximum: mtpAssistant.maximumDraftTokens,
                    environment: environment,
                    mtpMode: mtpMode,
                    mtpMaxDraft: mtpMaxDraft)
                mtpConfig = resolved.config
                if resolved.invalidFixedDraft {
                    let source =
                        mtpMode == nil && environment["MLX_SERVER_MTP_MODE"] != nil
                        ? "MLX_SERVER_MTP_MODE"
                        : "MLX_SERVER_MTP_FIXED_DRAFT"
                    FileHandle.standardError.write(
                        Data(
                            "mlx-server: invalid \(source); using fixed depth 2.\n"
                                .utf8))
                }
            } else {
                mtpConfig = CBv2MTPConfig()
            }

            let attentionPrefixCache: PrefixCacheV2? =
                (enablePrefixCache && !isHybridRecurrent)
                ? PrefixCacheV2(
                    config: .init(
                        scopeID: "mlx-server-loopback", maxBytes: cacheCapacity))
                : nil
            let hybridPrefixCache: CBv2HybridPrefixCacheConfig? =
                (enablePrefixCache && isHybridRecurrent)
                ? CBv2HybridPrefixCacheConfig(
                    maximumBytes: cacheCapacity,
                    modelID: modelID,
                    promptContractID: "mlx-server",
                    buildID: "libraxis-engine-v1",
                    permitsPagedStorage: isPaged)
                : nil

            let requestedConcurrency = maxConcurrency ?? 4
            let effectiveConcurrency = Self.effectiveMaxConcurrency(
                requested: requestedConcurrency,
                contextModel: context.model,
                hooksModel: hooks.model
            )

            let prefixCacheMode =
                hybridPrefixCache != nil
                ? "hybrid" : (attentionPrefixCache != nil ? "attention" : "off")

            let built = EngineV2(
                model: adapter,
                layerKinds: hooks.layerKinds,
                backend: backend,
                cacheProvider: CBv2LayerCacheBank(
                    caches: caches, permitsCausalMedia: causalVisionCapable),
                detokenizerFactory: CBv2TextDetokenizerFactory(tokenizer: context.tokenizer),
                schedulerConfig: .init(
                    maxConcurrentRequests: effectiveConcurrency,
                    enablePrefixCache: enablePrefixCache),
                prefixCache: attentionPrefixCache,
                hybridPrefixCache: hybridPrefixCache,
                mtpDrafter: mtpAssistant,
                mtpConfig: mtpConfig,
                reasoningBudgetsEnabled: true)

            let effectiveMTP = built.mtpEffectiveConfig
            let effectiveMTPMode =
                effectiveMTP.map { $0.fixedDraftTokens.map { "fixed=\($0)" } ?? "adaptive" }
                ?? "off"
            let effectiveMTPMaxDraft = effectiveMTP?.maxDraftTokens ?? 0
            let effectiveMTPConstrainedSpeculation = effectiveMTP?.constrainedSpeculation == true
            let serverCapabilities = ServerEngineCapabilities(
                maxConcurrency: effectiveConcurrency,
                mtpMode: effectiveMTPMode,
                mtpMaxDraft: effectiveMTPMaxDraft,
                prefixCacheMode: prefixCacheMode,
                qwen4BatchedQSA: qwen4BatchedQSAActive,
                prefixCacheBytes: cacheCapacity,
                mtpConstrainedSpeculation: effectiveMTPConstrainedSpeculation)
            let status =
                "mlx-server: CBv2 active (paged=\(isPaged), prefixCache=\(prefixCacheMode), mtp=\(effectiveMTP != nil), mtpMaxDraft=\(effectiveMTPMaxDraft), mtpMode=\(effectiveMTPMode), qwen4BatchedQSA=\(qwen4BatchedQSAActive), vision=\(causalVisionCapable), maxConcurrency=\(effectiveConcurrency), kvMB=\(totalCapacity / (1 << 20)), prefixCacheMB=\(cacheCapacity / (1 << 20)) prefixCacheSource=\(prefixCacheSource) mtpGrammar=\(effectiveMTPConstrainedSpeculation ? 1 : 0)).\n"
            FileHandle.standardError.write(Data(status.utf8))
            return (built, causalVisionCapable, serverCapabilities)
        }
        self.engine = engine
        self.supportsCausalVision = supportsCausalVision
        self.engineCapabilities = serverCapabilities
        if let metrics, engine != nil {
            await attachTelemetry(to: metrics)
        }
    }

    public func runtimeTelemetrySnapshot() -> CBv2RuntimeTelemetrySnapshot? {
        engine?.runtimeTelemetrySnapshot()
    }

    public func attachTelemetry(to metrics: ServerMetrics) async {
        guard engine != nil else { return }
        await metrics.attachRuntimeTelemetry(
            capabilities: engineCapabilities,
            provider: { [weak self] in self?.runtimeTelemetrySnapshot() })
    }

    static func resolveInlineMTPConfig(
        drafterMaximum: Int?,
        environment: [String: String],
        mtpMode: MLXServerMTPMode? = nil,
        mtpMaxDraft: Int? = nil
    ) -> (config: CBv2MTPConfig, invalidFixedDraft: Bool) {
        let supportedDepths = MLXServerMTPMode.supportedDepthRange
        let legacy = CBv2MTPConfig(
            enabled: true, maxDraftTokens: 2, fixedDraftTokens: 2, verificationMode: .rectangular)
        let validExplicitMaxDraft = mtpMaxDraft.flatMap { supportedDepths.contains($0) ? $0 : nil }
        let envMaxDraft =
            environment["MLX_SERVER_MTP_MAX_DRAFT"].flatMap(Int.init)
            .flatMap { supportedDepths.contains($0) ? $0 : nil }
        let maximum = validExplicitMaxDraft ?? envMaxDraft ?? drafterMaximum ?? 2

        let fixed: Int?
        if let mtpMode {
            switch mtpMode {
            case .adaptive:
                fixed = nil
            case .fixed(let depth):
                guard supportedDepths.contains(depth) else { return (legacy, true) }
                fixed = min(depth, maximum)
            }
        } else if let mode = environment["MLX_SERVER_MTP_MODE"] {
            guard let parsed = MLXServerMTPMode(cliValue: mode) else { return (legacy, true) }
            switch parsed {
            case .adaptive:
                fixed = nil
            case .fixed(let depth):
                fixed = min(depth, maximum)
            }
        } else if let mode = environment["MLX_SERVER_MTP_FIXED_DRAFT"] {
            switch mode.lowercased() {
            case "adaptive", "auto", "none", "0":
                fixed = nil
            default:
                guard let depth = Int(mode), supportedDepths.contains(depth) else {
                    return (legacy, true)
                }
                fixed = min(depth, maximum)
            }
        } else if let validExplicitMaxDraft {
            return (
                .init(
                    enabled: true,
                    maxDraftTokens: validExplicitMaxDraft,
                    fixedDraftTokens: min(2, validExplicitMaxDraft),
                    verificationMode: .rectangular),
                false
            )
        } else {
            return (legacy, false)
        }

        return (
            .init(
                enabled: true, maxDraftTokens: maximum, fixedDraftTokens: fixed,
                verificationMode: .rectangular), false
        )
    }

    static func configureQwen4BatchedAttentionIfRequested(
        requestedBatchedQSA: Bool,
        explicitMaxConcurrency: Int?,
        contextModel: any LanguageModel,
        hooksModel: any LanguageModel,
        logError: (String) -> Void = { line in
            FileHandle.standardError.write(Data(line.utf8))
        }
    ) -> Bool {
        guard
            let batchCap = (contextModel as? any CBv2Qwen4BatchCapabilityConfiguring)
                ?? (hooksModel as? any CBv2Qwen4BatchCapabilityConfiguring)
        else {
            return false
        }
        if requestedBatchedQSA || (explicitMaxConcurrency ?? 0) > 1 {
            do {
                try batchCap.cbv2ConfigureQwen4BatchedAttention(enabled: true)
            } catch let error as CBv2Qwen4BatchPolicyError {
                logError(
                    "mlx-server: failed to enable Qwen4 batched QSA (\(error)); falling back to maxConcurrency=\(batchCap.cbv2Qwen4MaximumBatchRows).\n"
                )
            } catch {
                logError(
                    "mlx-server: failed to enable Qwen4 batched QSA (code \((error as NSError).code)); falling back to maxConcurrency=\(batchCap.cbv2Qwen4MaximumBatchRows).\n"
                )
            }
        }
        return batchCap.cbv2Qwen4BatchedAttentionEnabled
    }

    static func effectiveMaxConcurrency(
        requested: Int,
        contextModel: any LanguageModel,
        hooksModel: any LanguageModel
    ) -> Int {
        let clampedRequested = max(1, requested)
        if let batchCap = (contextModel as? any CBv2Qwen4BatchCapabilityConfiguring)
            ?? (hooksModel as? any CBv2Qwen4BatchCapabilityConfiguring)
        {
            return max(1, min(clampedRequested, batchCap.cbv2Qwen4MaximumBatchRows))
        }
        return clampedRequested
    }

    public func availableModels() async throws -> [MLXServerModel] {
        try await fallback.availableModels()
    }

    public func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        try await fallback.tokenize(request)
    }

    public func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        try await fallback.detokenize(request)
    }

    public func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        try await fallback.applyTemplate(request)
    }

    public func shutdown() async {
        await engine?.shutdown()
    }

    /// Memory-pressure purge of the CBv2 prefix caches and the fallback container cache.
    @discardableResult
    public func clearPromptCache(reason: String = "memory_guard_warn") -> Int {
        fallback.clearPromptCache()
        return engine?.purgePrefixCaches(reason: reason) ?? 0
    }

    public func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        guard let engine else {
            return try await fallback.streamChatCompletion(request: request)
        }
        let hasMedia = request.messages.contains(where: { $0.content.hasMedia })
        if hasMedia && !supportsCausalVision {
            // Hold EngineLoopV2 quiesced across the entire fallback lifetime
            // (including generationTask drain + Stream.defaultStream.synchronize)
            // so TokenIterator never shares live weights/compiled caches with CBv2.
            let lease = try await engine.acquireExclusiveModelAccess()
            var leaseTransferred = false
            defer {
                if !leaseTransferred {
                    lease.release()
                }
            }
            try Task.checkCancellation()
            let stream = try await fallback.streamChatCompletion(
                request: request,
                onRelease: { lease.release() })
            leaseTransferred = true
            return stream
        }

        try await fallback.validateToolParserOverride(for: request)
        let userInput = try fallback.prepareUserInput(for: request)
        let effort = try MLXModelContainerEngine.effectiveReasoningEffort(for: request)
        let guided = fallback.guided
        let modelLimits = fallback.modelLimits
        let environment = outputLimitEnvironment
        // A hybrid request reserves its output KV budget up front.
        let slots =
            engineCapabilities?.prefixCacheMode == "hybrid"
            ? engineCapabilities?.maxConcurrency ?? 1 : 1
        // Causal vision preprocessing reads model embedding dtype and calls
        // eval() on the shared default stream; quiesce CBv2 for that brief span.
        let visionLease: CBv2ExclusiveModelAccessLease?
        if hasMedia {
            visionLease = try await engine.acquireExclusiveModelAccess()
        } else {
            visionLease = nil
        }
        defer { visionLease?.release() }
        try Task.checkCancellation()
        let prepared = try await fallback.model.perform(nonSendable: userInput) { context, input in
            let input = try await context.processor.prepare(input: input)
            let promptTokens = input.text.tokens.asArray(Int.self)
            try MLXLMServer.validateContext(
                modelLimits, promptTokens: promptTokens.count, requestedOutput: request.maxTokens)
            let defaultOutputLimit = MLXLMServer.resolvedOutputTokenLimit(
                nil, modelLimits: modelLimits, promptTokenCount: promptTokens.count,
                environment: environment)
            let fits: (Int, Int) -> Bool = { limit, concurrentRequests in
                (try? engine.requireRequestCanEverFit(
                    promptTokenCount: promptTokens.count, maxTokens: limit,
                    concurrentRequests: concurrentRequests)) != nil
            }
            // Let a long prompt use the full pool when it cannot fit one slot.
            let capacitySlots =
                request.maxTokens == nil && slots > 1 && fits(1, slots)
                ? slots : 1
            let sampling = Self.sampling(
                for: request, defaults: context.configuration.generationSampling)
            guard
                let maxTokens = Self.fittingOutputTokenLimit(
                    request.maxTokens, defaultLimit: defaultOutputLimit,
                    fits: { fits($0, capacitySlots) })
            else {
                throw MLXCBv2ServerEngineError.contextLengthExceeded(
                    promptTokens: promptTokens.count, maxTokens: 1,
                    capacityBytes: engine.admissibleKVBytesCapacity)
            }
            if request.maxTokens == nil {
                MLXLMServer.logDefaultOutputLimit(
                    engine: "cbv2", promptTokens: promptTokens.count,
                    contextWindow: modelLimits.contextWindow, maxTokens: maxTokens)
            }
            let multimodal = try Self.prepareCausalMultimodalInput(
                for: input, promptTokens: promptTokens, model: context.model, hasMedia: hasMedia)
            let format = context.configuration.toolCallFormat ?? .json
            let stopTokens = Self.resolvedStopTokens(
                tokenizer: context.tokenizer, configuration: context.configuration)
            if request.responseFormat?.requiresJSONOutput == true {
                guard let primaryEOS = context.tokenizer.eosTokenId else {
                    throw MLXOpenAIServiceError.invalidResponseFormatOutput(
                        "Structured output requires a tokenizer with an end-of-sequence token")
                }
                let constraint = try await guided.tokenConstraint(
                    for: request.responseFormat,
                    tokenizer: context.tokenizer,
                    configuration: context.configuration,
                    maxTokens: maxTokens,
                    fallbackTokenID: primaryEOS)
                return PreparedRequest(
                    promptTokens: promptTokens,
                    maxTokens: maxTokens,
                    sampling: sampling,
                    multimodal: multimodal,
                    stopTokens: stopTokens,
                    stopStrings: [],
                    tokenConstraint: constraint,
                    reasoningBudget: nil,
                    reasoningConfig: nil,
                    reasoningTokenConfig: nil,
                    toolFormat: format,
                    tokenizer: context.tokenizer)
            }
            let stopStrings = context.configuration.effectiveStopStrings
                .union(request.stop ?? []).sorted()
            return PreparedRequest(
                promptTokens: promptTokens,
                maxTokens: maxTokens,
                sampling: sampling,
                multimodal: multimodal,
                stopTokens: stopTokens,
                stopStrings: stopStrings,
                tokenConstraint: nil,
                reasoningBudget: Self.reasoningBudget(
                    effort: effort,
                    configuration: context.configuration,
                    tokenizer: context.tokenizer,
                    promptTokens: promptTokens,
                    maxTokens: maxTokens),
                reasoningConfig: MLXModelContainerEngine.taggedReasoningConfig(
                    for: request.reasoningParser, configuration: context.configuration),
                reasoningTokenConfig: Self.reasoningUsageConfig(
                    for: context.model, configured: context.configuration.reasoningConfig),
                toolFormat: format,
                tokenizer: context.tokenizer)
        }
        visionLease?.release()

        try Task.checkCancellation()
        let id = requestIDs.next()
        var cbv2Request = CBv2Request(
            id: id,
            promptTokens: prepared.promptTokens,
            sampling: prepared.sampling,
            maxTokens: prepared.maxTokens,
            stopTokens: prepared.stopTokens,
            stopStrings: prepared.stopStrings,
            prefixCacheEnabled: prepared.multimodal == nil && prefixCacheEnabled,
            multimodal: prepared.multimodal,
            tokenConstraint: prepared.tokenConstraint)
        cbv2Request.reasoningBudget = prepared.reasoningBudget
        let events: AsyncStream<CBv2Event>
        do {
            events = try engine.submit(cbv2Request)
        } catch CBv2KVError.capacityExhausted(let needed, let available)
            where !MLXCBv2ServerEngineError.isTemporaryCapacityRejection(
                needed: needed, available: available)
        {
            throw MLXCBv2ServerEngineError.contextLengthExceeded(
                promptTokens: prepared.promptTokens.count, maxTokens: prepared.maxTokens,
                capacityBytes: available)
        }
        let toolHandler =
            prepared.tokenConstraint == nil && request.tools?.isEmpty == false
            ? BatchedToolStreamHandler(
                format: prepared.toolFormat,
                tools: request.tools?.map { $0.toolSpec() },
                streaming: request.streamToolCallDeltas
                    ? .init(exposesName: { _ in true })
                    : nil)
            : nil

        return AsyncThrowingStream { continuation in
            let task = Task {
                func reasoningEmitter(for config: ReasoningConfig) -> ReasoningEventEmitter {
                    MLXModelContainerEngine.reasoningEmitter(
                        config: config, tokenizer: prepared.tokenizer,
                        promptTail: Array(prepared.promptTokens.suffix(64)))
                }
                var reasoning = prepared.reasoningConfig.map {
                    reasoningEmitter(for: $0)
                }
                var reasoningTokens = prepared.reasoningTokenConfig.flatMap { config in
                    ReasoningTokenCounter(
                        config: config,
                        emitter: reasoning ?? reasoningEmitter(for: config),
                        tokenizer: prepared.tokenizer, stopTokens: prepared.stopTokens,
                        tracksTools: toolHandler != nil)
                }
                var nextToolCallIndex = 0
                var activeToolCallIndex: Int?

                func emitText(_ text: String) {
                    guard !text.isEmpty else { return }
                    if prepared.tokenConstraint != nil {
                        continuation.yield(.parsed(.init(content: text, reasoningContent: nil)))
                    } else if let segments = reasoning?.process(text) {
                        for segment in segments { continuation.yield(segment.serverEvent) }
                    } else {
                        continuation.yield(.content(text))
                    }
                }

                func flushReasoning() {
                    if let segments = reasoning?.finalize() {
                        for segment in segments { continuation.yield(segment.serverEvent) }
                    }
                }

                func beginToolFrame() {
                    flushReasoning()
                    reasoning = prepared.reasoningConfig.map {
                        .init(config: $0, primedInside: false)
                    }
                }

                func emitToolSegment(_ segment: ToolCallStreamSegment) {
                    switch segment {
                    case .text(let text):
                        emitText(text)
                    case .callStarted(let name):
                        beginToolFrame()
                        let index = nextToolCallIndex
                        activeToolCallIndex = index
                        nextToolCallIndex += 1
                        continuation.yield(.toolCallDelta(.init(index: index, name: name)))
                    case .callArguments(let arguments):
                        if let index = activeToolCallIndex, !arguments.isEmpty {
                            continuation.yield(
                                .toolCallDelta(.init(index: index, arguments: arguments)))
                        }
                    case .callCompleted(let call, let remaining):
                        if let index = activeToolCallIndex {
                            continuation.yield(
                                .toolCallDelta(
                                    .init(
                                        index: index, arguments: remaining, completed: call)))
                        } else {
                            continuation.yield(.toolCall(call))
                        }
                        activeToolCallIndex = nil
                    case .call(let call):
                        beginToolFrame()
                        continuation.yield(.toolCall(call))
                    case .callFailed:
                        activeToolCallIndex = nil
                    }
                }

                for await event in events {
                    guard !Task.isCancelled else {
                        continuation.finish(throwing: CancellationError())
                        return
                    }
                    switch event {
                    case .delta(let text, let tokens, let logprobs):
                        reasoningTokens?.ingest(tokens)
                        if let logprobs {
                            continuation.yield(
                                .logprobs(
                                    Self.logprobs(logprobs, tokenizer: prepared.tokenizer)))
                        }
                        if let toolHandler {
                            if toolHandler.streamsCalls {
                                for segment in toolHandler.processChunkSegments(text) {
                                    emitToolSegment(segment)
                                }
                            } else if let visible = toolHandler.processChunk(text) {
                                emitText(visible)
                            }
                        } else {
                            emitText(text)
                        }
                    case .finished(let reason, let usage):
                        switch reason {
                        case .stop, .length:
                            if let toolHandler {
                                if toolHandler.streamsCalls {
                                    for segment in toolHandler.finishSegments() {
                                        emitToolSegment(segment)
                                    }
                                } else {
                                    let calls = toolHandler.finish()
                                    if let residual = toolHandler.takeResidualText() {
                                        emitText(residual)
                                    }
                                    for call in calls { emitToolSegment(.call(call)) }
                                }
                            }
                            flushReasoning()
                            continuation.yield(
                                .info(
                                    Self.info(
                                        usage, reason: reason,
                                        reasoningTokens: reasoningTokens?.count)))
                            continuation.finish()
                        case .cancelled:
                            continuation.finish(throwing: CancellationError())
                        case .error(let message):
                            continuation.finish(throwing: MLXCBv2ServerEngineError.engine(message))
                        case .terminal(let cause, let message):
                            continuation.finish(
                                throwing: MLXCBv2ServerEngineError.terminal(cause, message))
                        }
                        return
                    }
                }
                if Task.isCancelled {
                    continuation.finish(throwing: CancellationError())
                } else {
                    continuation.finish(throwing: MLXCBv2ServerEngineError.missingTerminalEvent)
                }
            }
            continuation.onTermination = { termination in
                if case .cancelled = termination {
                    engine.cancel(id)
                    task.cancel()
                }
            }
        }
    }

    private static func hooks(for model: any LanguageModel) -> Hooks? {
        if let model = model as? Gemma4TextModel { return Hooks(model) }
        if let model = model as? MLXLLM.Gemma4Model { return Hooks(model.textModel) }
        if let model = model as? MLXVLM.Gemma4 { return Hooks(model.textModel) }
        if let model = model as? Inkling2VLM { return Hooks(model) }
        if let model = model as? Inkling2Model { return Hooks(model) }
        if let model = model as? Qwen35Model { return Hooks(model) }
        if let model = model as? Qwen35TextModel { return Hooks(model) }
        if let model = model as? Qwen4ExpModel { return Hooks(model) }
        if let model = model as? Qwen4ExpTextModel { return Hooks(model) }
        if let model = model as? Qwen4Exp { return Hooks(model.cbv2LanguageModel) }
        if let model = model as? GPTOSSModel { return Hooks(model) }
        return nil
    }

    static func fittingOutputTokenLimit(
        _ requested: Int?, defaultLimit: Int?,
        fits: (Int) -> Bool
    ) -> Int? {
        if let requested { return requested }
        let ceiling = defaultLimit ?? Int.max
        guard ceiling > 0 else { return nil }
        if fits(ceiling) { return ceiling }
        guard ceiling > 1, fits(1) else { return nil }

        // Admission charges are nondecreasing as the output budget grows.
        var lower = 1
        var upper = ceiling
        while upper - lower > 1 {
            let candidate = lower + (upper - lower) / 2
            if fits(candidate) {
                lower = candidate
            } else {
                upper = candidate
            }
        }
        return lower
    }

    private static func prepareCausalMultimodalInput(
        for input: LMInput,
        promptTokens: [Int],
        model: any LanguageModel,
        hasMedia: Bool
    ) throws -> CBv2MultimodalInput? {
        guard hasMedia else { return nil }
        if let inkling = model as? Inkling2VLM {
            guard let imagePixels = input.image?.pixels else {
                throw MLXModelContainerEngineError.mediaUnsupported
            }
            let embeddings = try inkling.perImageVisionFeatures(
                pixels: imagePixels, frames: input.image?.frames)
            let imageToken = inkling.imagePlaceholderTokenId
            var spans: [CBv2ImageSpan] = []
            var cursor = 0
            while cursor < promptTokens.count {
                guard promptTokens[cursor] == imageToken else {
                    cursor += 1
                    continue
                }
                var end = cursor + 1
                while end < promptTokens.count, promptTokens[end] == imageToken {
                    end += 1
                }
                spans.append(CBv2ImageSpan(tokenOffset: cursor, length: end - cursor))
                cursor = end
            }
            guard !spans.isEmpty, spans.count == embeddings.count else {
                throw MLXCBv2ServerEngineError.engine(
                    "Vision placeholder spans (\(spans.count)) did not match vision features (\(embeddings.count))."
                )
            }
            eval(embeddings)
            return CBv2MultimodalInput(
                spans: spans,
                attention: .causal,
                positionState: nil,
                embeddings: { embeddings })
        }
        guard let seam = model as? any QwenVisionSeamModel else {
            throw MLXModelContainerEngineError.mediaUnsupported
        }
        let imagePixels = input.image?.pixels
        let imageGrids = input.image?.frames
        let videoPixels = input.video?.pixels
        let videoGrids = input.video?.frames
        guard imagePixels != nil || videoPixels != nil else {
            throw MLXModelContainerEngineError.mediaUnsupported
        }
        let posResult = try seam.positionResult(
            tokens: input.text.tokens,
            imageGrids: imageGrids,
            videoGrids: videoGrids,
            attentionMask: input.text.mask)
        let vision = try seam.visionFeatures(
            imagePixels: imagePixels,
            imageGrids: imageGrids,
            videoPixels: videoPixels,
            videoGrids: videoGrids)
        let imageToken = seam.imagePlaceholderTokenId
        let videoToken = seam.videoPlaceholderTokenId
        var spans: [CBv2ImageSpan] = []
        var cursor = 0
        while cursor < promptTokens.count {
            let token = promptTokens[cursor]
            guard token == imageToken || token == videoToken else {
                cursor += 1
                continue
            }
            var end = cursor + 1
            while end < promptTokens.count, promptTokens[end] == token {
                end += 1
            }
            spans.append(CBv2ImageSpan(tokenOffset: cursor, length: end - cursor))
            cursor = end
        }
        let embeddings = vision.ordered.map(\.features)
        guard !spans.isEmpty, spans.count == embeddings.count else {
            throw MLXCBv2ServerEngineError.engine(
                "Vision placeholder spans (\(spans.count)) did not match vision features (\(embeddings.count))."
            )
        }
        eval([posResult.promptPositionIds] + embeddings)
        let positions = CBv2PositionState(
            promptPositionIds: posResult.promptPositionIds,
            decodeDeltas: posResult.decodeState.deltas)
        return CBv2MultimodalInput(
            spans: spans,
            attention: .causal,
            positionState: positions,
            embeddings: { embeddings })
    }

    private static func loadInlineMTPAssistant(
        for model: any LanguageModel, modelDirectory: URL?
    ) -> (any CBv2MTPDrafter)? {
        guard let modelDirectory else { return nil }
        let declaresMTP: Bool = {
            let configURL = modelDirectory.appendingPathComponent("config.json")
            guard let data = try? Data(contentsOf: configURL),
                let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { return false }
            if let inline = root["mtplx_mtp"] as? [String: Any], inline["included"] as? Bool == true
            {
                return true
            }
            if let extra = root["mlx_lm_extra_tensors"] as? [String: Any], extra["mtp_file"] != nil
            {
                return true
            }
            if let text = root["text_config"] as? [String: Any],
                let layers = (text["mtp_num_hidden_layers"] as? NSNumber)?.intValue, layers > 0
            {
                return true
            }
            if FileManager.default.fileExists(
                atPath: modelDirectory.appendingPathComponent("mtp.safetensors").path
            ) {
                return true
            }
            return false
        }()
        do {
            if let inkling = model as? Inkling2VLM {
                return try Inkling2DSparkDrafter.load(
                    directory: modelDirectory, target: inkling.languageModel)
            }
            if let inkling = model as? Inkling2Model {
                return try Inkling2DSparkDrafter.load(
                    directory: modelDirectory, target: inkling)
            }
            if model is Qwen35Model || model is Qwen35TextModel {
                return try Qwen35InlineMTPAssistant.load(
                    from: modelDirectory, target: model, verificationMode: .rectangular)
            }
            if model is Qwen4ExpModel || model is Qwen4ExpTextModel {
                return try Qwen4ExpInlineMTPAssistant.load(
                    from: modelDirectory, target: model, verificationMode: .rectangular)
            }
        } catch {
            if declaresMTP {
                let msg = "mlx-server: inline MTP declared but failed to load: \(error)\n"
                FileHandle.standardError.write(Data(msg.utf8))
            }
        }
        return nil
    }

    static func sampling(
        for request: OpenAIChatCompletionRequest, defaults: GenerationConfigFile.SamplingDefaults?
    ) -> CBv2SamplingParams {
        let parameters = request.generationParameters(defaults: defaults)
        let bias = (request.logitBias ?? [:]).reduce(into: [Int: Float]()) { result, pair in
            if let token = Int(pair.key) { result[token] = pair.value }
        }
        return .init(
            temperature: parameters.temperature,
            topP: parameters.topP,
            topK: parameters.topK,
            minP: parameters.minP,
            repetitionPenalty: parameters.repetitionPenalty ?? 1,
            frequencyPenalty: parameters.frequencyPenalty ?? 0,
            presencePenalty: parameters.presencePenalty ?? 0,
            seed: request.seed,
            logitBias: bias)
    }

    private static func reasoningBudget(
        effort: String?,
        configuration: ModelConfiguration,
        tokenizer: any Tokenizer,
        promptTokens: [Int],
        maxTokens: Int
    ) -> CBv2ReasoningBudget? {
        guard let effort, effort != "none", maxTokens > 2,
            let reasoning = configuration.reasoningConfig,
            let open = atomicTokenID(reasoning.startDelimiter, tokenizer: tokenizer),
            let close = atomicTokenID(reasoning.endDelimiter, tokenizer: tokenizer), open != close
        else { return nil }
        let environment = ProcessInfo.processInfo.environment
        let requested: Int
        switch effort {
        case "minimal":
            requested = Self.envBudget(
                "MLX_SERVER_REASONING_BUDGET_MINIMAL", default: 64, environment: environment)
        case "low":
            requested = Self.envBudget(
                "MLX_SERVER_REASONING_BUDGET_LOW", default: 256, environment: environment)
        case "medium":
            requested = Self.envBudget(
                "MLX_SERVER_REASONING_BUDGET_MEDIUM", default: 512, environment: environment)
        case "high":
            requested = Self.envBudget(
                "MLX_SERVER_REASONING_BUDGET_HIGH", default: 1024, environment: environment)
        case "xhigh":
            requested = Self.envBudget(
                "MLX_SERVER_REASONING_BUDGET_XHIGH", default: 2048, environment: environment)
        case "max":
            requested = Self.envBudget(
                "MLX_SERVER_REASONING_BUDGET_MAX", default: 4096, environment: environment)
        default: return nil
        }
        let tail = tokenizer.decode(
            tokenIds: Array(promptTokens.suffix(64)), skipSpecialTokens: false)
        let startsInsideThought = ReasoningEventEmitter.promptEndsInsideReasoning(
            renderedPromptTail: tail, config: reasoning)
        return try? CBv2ReasoningBudget(
            maximumTokens: min(requested, maxTokens - 2),
            openTokenID: open,
            closeTokenID: close,
            startsInsideThought: startsInsideThought)
    }

    static func reasoningUsageConfig(
        for model: any LanguageModel, configured: ReasoningConfig?
    ) -> ReasoningConfig? {
        if let configured { return configured }
        // Qwen4 uses these tags without declaring a hard-budget protocol.
        return model is any Qwen4ExpMTPTargeting ? QwenReasoningProtocol.tagged : nil
    }

    /// Env-overridable reasoning token budgets for CBv2 hard caps.
    static func envBudget(
        _ key: String, default defaultValue: Int, environment: [String: String]
    ) -> Int {
        guard let raw = environment[key], let value = Int(raw), value > 0 else {
            return defaultValue
        }
        return value
    }

    static func resolvedStopTokens(
        tokenizer: any Tokenizer, configuration: ModelConfiguration
    ) -> Set<Int> {
        var stopTokens = configuration.eosTokenIds
        if let primaryEOS = tokenizer.eosTokenId { stopTokens.insert(primaryEOS) }
        for token in configuration.extraEOSTokens {
            if let id = atomicTokenID(token, tokenizer: tokenizer) {
                stopTokens.insert(id)
            }
        }
        return stopTokens
    }

    static func atomicTokenID(_ text: String, tokenizer: any Tokenizer) -> Int? {
        if let token = tokenizer.convertTokenToId(text) { return token }
        let tokens = tokenizer.encode(text: text, addSpecialTokens: false)
        return tokens.count == 1 ? tokens[0] : nil
    }

    private static func logprobs(
        _ logprobs: [CBv2TokenLogprob], tokenizer: any Tokenizer
    ) -> [OpenAITokenLogprob] {
        logprobs.map { metadata in
            .init(
                token: tokenizer.decode(tokenIds: [metadata.token]), logprob: metadata.logprob,
                bytes: nil,
                topLogprobs: metadata.topLogprobs.map {
                    .init(
                        token: tokenizer.decode(tokenIds: [$0.token]), logprob: $0.logprob,
                        bytes: nil)
                })
        }
    }

    static func info(
        _ usage: CBv2Usage, reason: CBv2FinishReason, reasoningTokens: Int?
    ) -> ServerGenerationInfo {
        let promptNanos =
            usage.timing.promptComputedNanos >= usage.timing.prefillFirstLaunchNanos
            ? usage.timing.promptComputedNanos - usage.timing.prefillFirstLaunchNanos
            : 0
        let finished = usage.timing.finishedNanos
        let generationNanos =
            finished >= usage.timing.promptComputedNanos
            ? finished - usage.timing.promptComputedNanos
            : 0
        return .init(
            promptTokens: usage.promptTokens,
            completionTokens: usage.completionTokens,
            promptTime: Double(promptNanos) / 1_000_000_000,
            generationTime: Double(generationNanos) / 1_000_000_000,
            stopReason: reason == .length ? "length" : "stop",
            cachedPromptTokens: usage.prefixCachePrefillTokensSaved,
            reasoningTokens: reasoningTokens)
    }

    struct ReasoningTokenCounter {
        private var emitter: ReasoningEventEmitter
        private let markers: [Int: String]
        private let stopTokens: Set<Int>
        private let toolStart: Int?
        private let toolEnd: Int?
        private var insideTool = false
        private(set) var count = 0

        init?(
            config: ReasoningConfig, emitter: ReasoningEventEmitter, tokenizer: any Tokenizer,
            stopTokens: Set<Int>, tracksTools: Bool
        ) {
            func exactToken(_ marker: String) -> Int? {
                guard let token = MLXCBv2ServerEngine.atomicTokenID(marker, tokenizer: tokenizer),
                    tokenizer.decode(tokenIds: [token], skipSpecialTokens: false) == marker
                else { return nil }
                return token
            }
            var markers: [Int: String] = [:]
            let delimiters = Set(
                [config.startDelimiter, config.endDelimiter] + config.implicitEndDelimiters)
            for delimiter in delimiters {
                guard let token = exactToken(delimiter), markers[token] == nil else { return nil }
                markers[token] = delimiter
            }
            self.emitter = emitter
            self.markers = markers
            self.stopTokens = stopTokens
            self.toolStart = tracksTools ? exactToken("<tool_call>") : nil
            self.toolEnd = tracksTools ? exactToken("</tool_call>") : nil
        }

        mutating func ingest(_ tokens: [Int]) {
            // MTP can deliver both sides of a boundary in one text delta.
            for token in tokens where !stopTokens.contains(token) {
                if insideTool {
                    if token == toolEnd { insideTool = false }
                } else if let marker = markers[token] {
                    _ = emitter.process(marker)
                    if token == toolStart, toolEnd != nil { insideTool = true }
                } else if emitter.isInsideReasoning {
                    count += 1
                }
            }
        }
    }

    static func prefixCachePartition(
        totalCapacity: Int,
        enabled: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> (residentBytes: Int, prefixCacheBytes: Int, source: String) {
        guard enabled else {
            return (totalCapacity, 0, "off")
        }
        let defaultCacheBytes = totalCapacity / 8
        let residentBytes = totalCapacity - defaultCacheBytes
        guard
            let raw = environment["MLX_SERVER_PREFIX_CACHE_MB"]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else {
            return (residentBytes, defaultCacheBytes, "default")
        }
        guard let megabytes = Int(raw), megabytes >= 1 else {
            throw MLXCBv2ServerEngineError.invalidPrefixCacheMB(raw)
        }
        let (bytes, overflow) = megabytes.multipliedReportingOverflow(by: 1 << 20)
        guard !overflow else {
            throw MLXCBv2ServerEngineError.invalidPrefixCacheMB(raw)
        }
        let (maxAllowedBytes, limitOverflow) = totalCapacity.multipliedReportingOverflow(by: 2)
        if !limitOverflow, bytes > maxAllowedBytes {
            throw MLXCBv2ServerEngineError.invalidPrefixCacheMB(raw)
        }
        return (residentBytes, bytes, "env")
    }

    private static func kvCapacity(_ megabytes: Int?) throws -> Int {
        guard let megabytes else { return defaultKVCacheBytes }
        guard megabytes > 0, megabytes <= Int.max / (1 << 20) else {
            throw MLXCBv2ServerEngineError.invalidKVCacheMB(megabytes)
        }
        return megabytes * (1 << 20)
    }
}

extension MLXCBv2ServerEngine {
    fileprivate struct Hooks {
        let model: any LanguageModel
        let layerKinds: [CBv2LayerKind]
        let makeCaches:
            (@escaping (Int, CBv2LayerKind) throws -> any CBv2AttendingLayerCache) throws ->
                [any CBv2AttendingLayerCache]

        init(_ model: Gemma4TextModel) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: Inkling2VLM) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: Inkling2Model) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: Qwen35Model) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: Qwen35TextModel) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: Qwen4ExpModel) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: Qwen4ExpTextModel) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }

        init(_ model: GPTOSSModel) {
            self.model = model
            self.layerKinds = model.cbv2LayerKinds
            self.makeCaches = { try model.newCacheV2(makeLayerCache: $0) }
        }
    }

    fileprivate struct PreparedRequest: Sendable {
        let promptTokens: [Int]
        let maxTokens: Int
        let sampling: CBv2SamplingParams
        let multimodal: CBv2MultimodalInput?
        let stopTokens: Set<Int>
        let stopStrings: [String]
        let tokenConstraint: (any CBv2TokenConstraint)?
        let reasoningBudget: CBv2ReasoningBudget?
        let reasoningConfig: ReasoningConfig?
        let reasoningTokenConfig: ReasoningConfig?
        let toolFormat: ToolCallFormat
        let tokenizer: any Tokenizer
    }

    fileprivate final class RequestIDs: @unchecked Sendable {
        private let lock = NSLock()
        private var value: UInt64 = 0

        func next() -> CBv2RequestID {
            lock.withLock {
                value &+= 1
                return CBv2RequestID(value)
            }
        }
    }
}

enum MLXCBv2ServerEngineError: LocalizedError, Equatable {
    case contextLengthExceeded(promptTokens: Int, maxTokens: Int, capacityBytes: Int)
    case invalidKVCacheMB(Int)
    case invalidPrefixCacheMB(String)
    case missingEOSToken
    case missingTerminalEvent
    case engine(String)
    /// Typed CBv2 platform terminal. Keep the cause; HTTP maps only
    /// `.admissionTimeout` onto the retryable busy contract.
    case terminal(CBv2TerminalCause, String)

    static let retryableBusyCode = "server_busy"
    static let retryableBusyMessage = "The batching engine is busy. Please retry."

    /// Queue/admission timeout: the request never began engine work.
    var isRetryableBusy: Bool {
        if case .terminal(.admissionTimeout, _) = self { return true }
        return false
    }

    static func isTemporaryCapacityRejection(needed: Int, available: Int) -> Bool {
        // EngineV2 uses this sentinel for submit refusals outside the fit check.
        needed == 1 && available == 0
    }

    static func capacityInMiB(_ bytes: Int) -> String {
        String(format: "%.2f MiB", Double(max(0, bytes)) / 1_048_576)
    }

    var errorDescription: String? {
        switch self {
        case .contextLengthExceeded(let promptTokens, let maxTokens, let capacityBytes):
            "The prompt uses \(promptTokens) tokens with an output budget of \(maxTokens) tokens. "
                + "Together they exceed the KV admission capacity of \(Self.capacityInMiB(capacityBytes))."
        case .invalidKVCacheMB(let value):
            "kvCacheMB must be a positive number of MiB, got \(value)."
        case .invalidPrefixCacheMB(let value):
            "MLX_SERVER_PREFIX_CACHE_MB must be a positive integer MiB within 2x KV capacity, got '\(value)'."
        case .missingEOSToken: "The loaded model does not define an EOS token."
        case .missingTerminalEvent: "The batching stream ended without a terminal event."
        case .engine(let message), .terminal(_, let message): message
        }
    }
}

// MARK: - mlx.telemetry.v1

extension MLXCBv2ServerEngine: MLXServerTelemetryProviding {
    /// Reads the process-wide Qwen4Exp witnesses via Band 1's unified `Qwen4ExpWitness`.
    public static let defaultQwen4Witness: @Sendable () -> Qwen4WitnessWire = {
        let witness = Qwen4ExpWitness.snapshot()
        return Qwen4WitnessWire(
            compiledFFHits: witness.compiledFFHits,
            compiledFFBypasses: witness.compiledFFBypasses,
            compiledGDNHits: witness.compiledGDNHits,
            compiledHCHits: witness.compiledHCHits,
            pleDeferredHits: witness.pleDeferredHits,
            pleEagerFallbacks: witness.pleEagerFallbacks,
            layerAsyncSubmits: witness.layerAsyncSubmits)
    }

    public func telemetryHealthProbe() -> MLXServerEngineHealthProbe {
        guard let engine else { return MLXServerEngineHealthProbe() }
        let steps = engine.stepTelemetry()
        // Rows paused on a slow consumer are not a stall.
        return MLXServerEngineHealthProbe(
            isHealthy: engine.isHealthy,
            activeRequests: steps.progressingRequests,
            lastStepProgressUptimeNanos: steps.lastStepProgressUptimeNanos)
    }

    public func engineTelemetry() -> MLXServerEngineTelemetry {
        guard let engine else { return MLXServerEngineTelemetry(qwen4Witness: qwen4Witness()) }
        let steps = engine.stepTelemetry()
        let capacity = engine.capacity()
        let runtime = engine.runtimeTelemetrySnapshot()
        let residency = engine.prefixCacheResidency()
        let mtp = engine.mtpMetricsSnapshot()
        return MLXServerEngineTelemetry(
            stepTimings: .init(
                graphBuildMs: steps.graphBuildMs,
                gpuEvalWaitMs: steps.gpuEvalWaitMs,
                stepWallMs: steps.stepWallMs,
                decodeTokPerS: steps.decodeTokPerS,
                prefillTokPerS: steps.prefillTokPerS,
                ttftMsLast: steps.ttftMsLast,
                ttftMsP50: steps.ttftMsP50,
                ttftMsP95: steps.ttftMsP95,
                stepsExecuted: steps.stepsExecuted,
                chainedDecodeSteps: steps.chainedDecodeSteps),
            mtp: .init(
                enabled: mtp != nil,
                mode: engineCapabilities?.mtpMode ?? "off",
                selectedDepth: mtp?.selectedDepth ?? 0,
                rounds: mtp?.rounds ?? 0,
                draftedTokens: mtp?.draftedTokens ?? 0,
                acceptedTokens: mtp?.acceptedTokens ?? 0,
                acceptRate: (mtp?.draftedTokens ?? 0) > 0
                    ? Double(mtp?.acceptedTokens ?? 0) / Double(mtp?.draftedTokens ?? 1) : 0,
                perDepthAccepted: mtp?.perPositionAccepted ?? [],
                rectangularRounds: mtp?.rectangularVerificationRounds ?? 0,
                serialRounds: mtp?.serialVerificationRounds ?? 0,
                conditionalAcceptance: mtp?.conditionalAcceptance),
            kvCache: .init(
                activeRequests: capacity.activeRequests,
                waitingRequests: capacity.waitingRequests,
                activeTokens: capacity.activeTokens,
                kvBytesInUse: capacity.kvBytesInUse,
                kvBytesReserved: capacity.kvBytesReserved,
                kvBytesCapacity: capacity.kvBytesCapacity,
                kvUtilization: capacity.kvBytesCapacity > 0
                    ? Double(capacity.kvBytesInUse) / Double(capacity.kvBytesCapacity) : 0,
                freePages: capacity.freePages,
                usedPages: capacity.usedPages),
            prefixCache: .init(
                residentBytes: residency.residentBytes,
                budgetBytes: residency.budgetBytes,
                entries: residency.entries,
                checkpoints: residency.checkpoints,
                hits: runtime.prefixCacheHits,
                misses: runtime.prefixCacheMisses,
                savedTokens: runtime.prefixCacheSavedTokens,
                evictions: residency.evictions),
            qwen4Witness: qwen4Witness())
    }
}
