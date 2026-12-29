// Copyright © 2026 Eigen Labs Inc.

import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

/// Thread-safe cross-request LRU prompt cache owned by ``MLXModelContainerEngine``.
private final class ContainerPromptCacheStore: @unchecked Sendable {
    private let lock = NSLock()
    private let cache: LRUPromptCache<String>
    let minCheckpointTokens: Int

    init(maxSize: Int, maxBytes: Int, minCheckpointTokens: Int) {
        self.cache = LRUPromptCache(maxSize: max(1, maxSize), maxBytes: max(1, maxBytes))
        self.minCheckpointTokens = max(1, minCheckpointTokens)
    }

    func fetchNearest(model: String, tokens: [Int]) -> (
        snapshot: PromptCacheSnapshot?, remainder: [Int]
    ) {
        lock.withLock {
            cache.fetchNearestCache(model: model, tokens: tokens)
        }
    }

    func insert(
        model: String,
        tokens: [Int],
        cache kvCache: [KVCache],
        state: LMOutput.State?,
        role: LRUPromptCache<String>.Role
    ) {
        lock.withLock {
            cache.insertCache(
                model: model,
                tokens: tokens,
                cache: kvCache,
                state: state,
                role: role
            )
        }
    }

    func clear() {
        lock.withLock {
            cache.trimTo(sequences: 0, bytes: 0)
        }
    }
}

/// Cancellable FIFO serial gate ensuring at most one generation owns the
/// underlying `ModelContainer` and Metal execution graph at a time.
///
/// `ModelContainer.generate(...)` releases its container lock as soon as it
/// returns an `AsyncStream`, leaving the spawned `generateLoopTask` unguarded.
/// Concurrent decode streams on the same model race inside `compile()` /
/// `Gemma4CompiledFeedforwardCache` (`SIGSEGV` in `mlx_array_dtype` and
/// `[eval] Attempting to eval an array without a primitive`) and multiply
/// peak Metal memory during parallel VLM prefills.
private final class AsyncSerialGate: @unchecked Sendable {
    private struct Waiter {
        let id: UInt64
        let continuation: CheckedContinuation<Void, Error>
    }

    private let lock = NSLock()
    private var isLocked = false
    private var nextID: UInt64 = 1
    private var waiters: [Waiter] = []

    func acquire() async throws {
        try Task.checkCancellation()
        let waiterID: UInt64? = lock.withLock {
            if !isLocked {
                isLocked = true
                return nil
            }
            let id = nextID
            nextID &+= 1
            return id
        }
        guard let waiterID else { return }

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation {
                (continuation: CheckedContinuation<Void, Error>) in
                enum Action {
                    case acquireNow
                    case cancelNow
                    case enqueued
                }
                let action: Action = lock.withLock {
                    if Task.isCancelled {
                        return .cancelNow
                    }
                    if !isLocked {
                        isLocked = true
                        return .acquireNow
                    }
                    waiters.append(Waiter(id: waiterID, continuation: continuation))
                    return .enqueued
                }
                switch action {
                case .acquireNow:
                    continuation.resume()
                case .cancelNow:
                    continuation.resume(throwing: CancellationError())
                case .enqueued:
                    break
                }
            }
        } onCancel: {
            let cancelled: CheckedContinuation<Void, Error>? = lock.withLock {
                guard let idx = waiters.firstIndex(where: { $0.id == waiterID }) else {
                    return nil
                }
                return waiters.remove(at: idx).continuation
            }
            cancelled?.resume(throwing: CancellationError())
        }
    }

    func release() {
        let next: CheckedContinuation<Void, Error>? = lock.withLock {
            if !waiters.isEmpty {
                return waiters.removeFirst().continuation
            }
            isLocked = false
            return nil
        }
        next?.resume()
    }
}

/// Keeps the container gate held while the fallback cooperatively lends its
/// `CBv2ExclusiveModelAccessLease` back to `EngineLoopV2` under the same token.
/// Retaining `lease` across the pause guarantees a concurrent `release()`
/// always cancels the live regrant waiter.
private final class CBv2FallbackModelAccess: @unchecked Sendable {
    private let tokenStride: Int
    // `lock` guards `lease` and `handoffError` and is never held across `await`
    // or while invoking lease callbacks.
    private let lock = NSLock()
    private var lease: CBv2ExclusiveModelAccessLease?
    private var handoffError: (any Error)?

    init(lease: CBv2ExclusiveModelAccessLease, tokenStride: Int) {
        self.lease = lease
        self.tokenStride = max(1, tokenStride)
    }

    var decodeCheckpoint: ModelDecodeCheckpoint {
        ModelDecodeCheckpoint(
            tokenStride: tokenStride,
            hasWaitingWork: { [self] in shouldYield() },
            handoff: { [self] in await handoff() })
    }

    var holdsExclusiveAccess: Bool {
        lock.withLock { lease?.isHeld ?? false }
    }

    var failure: (any Error)? {
        lock.withLock { handoffError }
    }

    private func shouldYield() -> Bool {
        let current = lock.withLock { lease }
        return current?.shouldYieldToEngine ?? false
    }

    private func handoff() async -> Bool {
        guard let current = lock.withLock({ lease }) else {
            lock.withLock {
                if handoffError == nil {
                    handoffError = CBv2ExclusiveModelAccessError.engineUnhealthy
                }
            }
            return false
        }
        do {
            try await current.yieldToEngine()
            return true
        } catch {
            lock.withLock {
                if handoffError == nil {
                    handoffError = error
                }
                if lease === current {
                    lease = nil
                }
            }
            return false
        }
    }

    func release() {
        let current: CBv2ExclusiveModelAccessLease? = lock.withLock {
            let taken = lease
            lease = nil
            return taken
        }
        current?.release()
    }
}

/// Container-backed serving for language and vision-language models.
public struct MLXModelContainerEngine: MLXServerEngine {
    public static let defaultPromptCacheMaxBytes = 4 << 30
    public static let defaultPromptCacheMaxSize = 16
    public static let defaultMinPrefixCacheTokens = 128

    let modelID: String
    let model: ModelContainer
    private let modelType: String?
    let supportsVision: Bool
    let modelDirectory: URL?
    public let modelLimits: MLXModelCardLimits
    let guided = MLXServerGuidedGeneration()
    private let promptCache: ContainerPromptCacheStore?
    private let executionGate = AsyncSerialGate()

    public init(
        modelID: String,
        model: ModelContainer,
        modelType: String? = nil,
        defaultToolCallParser: String? = nil,
        supportsVision: Bool = false,
        modelDirectory: URL? = nil,
        modelLimits: MLXModelCardLimits? = nil,
        enablePrefixCache: Bool = false,
        promptCacheMaxBytes: Int = defaultPromptCacheMaxBytes,
        promptCacheMaxSize: Int = defaultPromptCacheMaxSize,
        minPrefixCacheTokens: Int = defaultMinPrefixCacheTokens
    ) {
        self.modelID = modelID
        self.model = model
        self.modelType = modelType
        self.supportsVision = supportsVision
        self.modelDirectory = modelDirectory
        self.modelLimits = modelLimits ?? MLXModelCardLimits.load(from: modelDirectory)
        self.promptCache =
            enablePrefixCache
            ? ContainerPromptCacheStore(
                maxSize: promptCacheMaxSize,
                maxBytes: promptCacheMaxBytes,
                minCheckpointTokens: minPrefixCacheTokens)
            : nil
    }

    public func availableModels() async throws -> [MLXServerModel] {
        [.init(id: modelID, contextLength: modelLimits.contextWindow)]
    }

    /// Drops all cached KV prefix snapshots to relieve unified-memory pressure.
    public func clearPromptCache() {
        promptCache?.clear()
    }

    public func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        try await streamChatCompletion(request: request, batchingEngine: nil)
    }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest,
        batchingEngine: EngineV2?,
        fallbackYieldTokenStride: Int = 8
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        try Self.validateSamplingControls(request)
        let userInput = try prepareUserInput(for: request)
        var exclusiveAccess: CBv2FallbackModelAccess?
        var gateAcquired = false
        var gateTransferred = false
        defer {
            if !gateTransferred {
                if let exclusiveAccess {
                    if exclusiveAccess.holdsExclusiveAccess {
                        Stream.defaultStream.synchronize()
                        Stream.gpu.synchronize()
                        Stream.cpu.synchronize()
                    }
                    exclusiveAccess.release()
                }
                if gateAcquired { executionGate.release() }
            }
        }
        if let batchingEngine {
            // A second fallback must wait here without a CBv2 lease, so
            // it cannot block the active fallback's reacquisition.
            try await executionGate.acquire()
            gateAcquired = true
            let lease = try await batchingEngine.acquireExclusiveModelAccess()
            exclusiveAccess = CBv2FallbackModelAccess(
                lease: lease, tokenStride: fallbackYieldTokenStride)
            try Task.checkCancellation()
        }
        let access = exclusiveAccess
        do {
            try await model.perform { context in
                try (context.model as? any GenericGenerationValidating)?.validateGenericGeneration()
            }
        } catch let error as GenericGenerationError {
            throw MLXModelContainerEngineError.nativeGenerationRequired(error.localizedDescription)
        }

        try await validateToolParserOverride(for: request)
        let input = try await model.prepare(input: userInput)
        if request.messages.contains(where: { $0.content.hasMedia }), input.image == nil {
            throw MLXModelContainerEngineError.mediaUnsupported
        }
        let promptTokens = input.text.tokens.asArray(Int.self)
        let totalPromptTokens = promptTokens.count
        try MLXLMServer.validateContext(
            modelLimits, promptTokens: totalPromptTokens, requestedOutput: request.maxTokens)
        let configuration = await model.configuration
        let parameters = request.generationParameters(
            defaults: configuration.generationSampling,
            modelLimits: modelLimits,
            promptTokenCount: totalPromptTokens
        )
        if request.maxTokens == nil {
            MLXLMServer.logDefaultOutputLimit(
                engine: "container", promptTokens: totalPromptTokens,
                contextWindow: modelLimits.contextWindow, maxTokens: parameters.maxTokens)
        }
        let tokenizer = await model.tokenizer
        let guidedConstraint = try await guided.constraint(
            for: request.responseFormat, tokenizer: tokenizer, configuration: configuration)
        let carriesMedia =
            request.messages.contains(where: { $0.content.hasMedia })
            || input.image != nil || input.video != nil || input.audio != nil

        // Serialize model/GPU ownership across concurrent HTTP requests so
        // `compile()` / `Gemma4CompiledFeedforwardCache` never race across
        // threads and parallel VLM prefills never stack unified memory.
        if !gateAcquired {
            try await executionGate.acquire()
            gateAcquired = true
        }
        try Task.checkCancellation()

        if let constraint = guidedConstraint {
            // Guided generation owns a separate loop and retains the lease until it drains.
            let (guidedStream, generationTask) = MLXServerGuidedGeneration.serialStream(
                model: model, input: input, parameters: parameters,
                constraint: constraint)
            let gate = executionGate
            gateTransferred = true
            return AsyncThrowingStream { continuation in
                let task = Task {
                    var failure: (any Error)? = nil
                    do {
                        for try await event in guidedStream {
                            try Task.checkCancellation()
                            continuation.yield(event)
                        }
                        try Task.checkCancellation()
                    } catch {
                        failure = error
                    }
                    generationTask.cancel()
                    await generationTask.value
                    if carriesMedia || MLX.Memory.cacheMemory > MLX.Memory.cacheLimit {
                        MLX.Memory.clearCache()
                    }
                    access?.release()
                    gate.release()
                    continuation.finish(throwing: failure)
                }
                continuation.onTermination = { _ in
                    task.cancel()
                    generationTask.cancel()
                }
            }
        }

        let taggedReasoning = Self.taggedReasoningConfig(
            for: request.reasoningParser, configuration: configuration)
        let emitter = taggedReasoning.map {
            Self.reasoningEmitter(
                config: $0, tokenizer: tokenizer,
                promptTail: Array(promptTokens.suffix(64)))
        }

        let tools = request.tools?.map { $0.toolSpec() }

        let stream: AsyncStream<Generation>
        let generationTask: Task<Void, Never>
        let cachedPromptTokenCount: Int
        let prefixPrefillTime: TimeInterval

        if let promptCache,
            !carriesMedia,
            !input.text.carriesPaddingMask,
            totalPromptTokens >= 2
        {
            let cacheKey = Self.promptCacheKey(modelID: modelID, parameters: parameters)
            let (hitSnapshot, hitRemainder) = promptCache.fetchNearest(
                model: cacheKey, tokens: promptTokens)
            let hitCount = totalPromptTokens - hitRemainder.count
            cachedPromptTokenCount = hitCount
            let checkpoints = await computePrefixCheckpoints(
                request: request,
                promptTokens: promptTokens,
                cachedPrefixLength: hitCount,
                minCheckpointTokens: promptCache.minCheckpointTokens
            )
            try Task.checkCancellation()
            let (cachedStream, cachedTask, extraPrefillTime) = try await generateWithPrefixCache(
                input: input,
                promptTokens: promptTokens,
                parameters: parameters,
                tools: tools,
                cacheKey: cacheKey,
                hitSnapshot: hitSnapshot,
                cachedPrefixLength: hitCount,
                checkpoints: checkpoints,
                promptCache: promptCache
            )
            stream = cachedStream
            generationTask = cachedTask
            prefixPrefillTime = extraPrefillTime
        } else {
            // Declared-tool schemas flow into the streaming ToolCallProcessor
            // (the deleted v1 adapter did this via BatchedToolStreamHandler):
            // with schemas present, parsers reject undeclared function names and
            // JSON-looking non-tool output instead of surfacing them as tool
            // calls.
            let (rawStream, rawTask) = try await model.generateTask(
                input: input, parameters: parameters, tools: tools,
                decodeCheckpoint: access?.decodeCheckpoint)
            stream = rawStream
            generationTask = rawTask
            cachedPromptTokenCount = 0
            prefixPrefillTime = 0
        }

        let gate = executionGate
        let tok = tokenizer
        let parserFormat = request.reasoningParser ?? .none
        gateTransferred = true
        return AsyncThrowingStream { continuation in
            let task = Task {
                var reasoning = emitter
                var fallbackReasoningParser =
                    (emitter == nil && parserFormat != .none)
                    ? StreamingReasoningParser(format: parserFormat)
                    : nil
                var accumulatedReasoning = ""
                for await item in stream {
                    if access?.failure != nil {
                        break
                    }
                    switch item {
                    case .chunk(let text):
                        if let segments = reasoning?.process(text) {
                            for segment in segments {
                                if case .reasoning(let r) = segment { accumulatedReasoning += r }
                                continuation.yield(segment.serverEvent)
                            }
                        } else {
                            if var parser = fallbackReasoningParser {
                                for piece in parser.parse(text) {
                                    if let r = piece.reasoningContent { accumulatedReasoning += r }
                                }
                                fallbackReasoningParser = parser
                            }
                            continuation.yield(.content(text))
                        }
                    case .toolCall(let toolCall):
                        if let segments = reasoning?.finalize(), let taggedReasoning {
                            for segment in segments {
                                if case .reasoning(let r) = segment { accumulatedReasoning += r }
                                continuation.yield(segment.serverEvent)
                            }
                            reasoning = .init(config: taggedReasoning, primedInside: false)
                        } else if var parser = fallbackReasoningParser {
                            for piece in parser.finish() {
                                if let r = piece.reasoningContent { accumulatedReasoning += r }
                            }
                            fallbackReasoningParser = StreamingReasoningParser(format: parserFormat)
                        }
                        continuation.yield(.toolCall(toolCall))
                    case .info(let info):
                        // A lost model lease ends the stream with its error,
                        // never as a truncated successful reply.
                        if access?.failure != nil { continue }
                        if let segments = reasoning?.finalize() {
                            for segment in segments {
                                if case .reasoning(let r) = segment { accumulatedReasoning += r }
                                continuation.yield(segment.serverEvent)
                            }
                        } else if var parser = fallbackReasoningParser {
                            for piece in parser.finish() {
                                if let r = piece.reasoningContent { accumulatedReasoning += r }
                            }
                            fallbackReasoningParser = parser
                        }
                        let resolvedReasoningTokens: Int? =
                            info.reasoningTokenCount
                            ?? (accumulatedReasoning.isEmpty
                                ? nil
                                : min(
                                    info.generationTokenCount,
                                    tok.encode(
                                        text: accumulatedReasoning,
                                        addSpecialTokens: false
                                    ).count
                                ))
                        continuation.yield(
                            .info(
                                ServerGenerationInfo(
                                    promptTokens: (cachedPromptTokenCount > 0
                                        || prefixPrefillTime > 0)
                                        ? totalPromptTokens : info.promptTokenCount,
                                    completionTokens: info.generationTokenCount,
                                    promptTime: prefixPrefillTime + info.promptTime,
                                    generationTime: info.generateTime,
                                    stopReason: info.stopReason.openAIFinishReason,
                                    cachedPromptTokens: cachedPromptTokenCount > 0
                                        ? cachedPromptTokenCount : nil,
                                    reasoningTokens: resolvedReasoningTokens
                                )
                            )
                        )
                    case .rejectedToolCall:
                        // The default frame state machine returns failed calls as
                        // `.chunk` text. A rejection comes only from a request that
                        // selects upstream's recovery state machine; the OpenAI wire
                        // has no field for it.
                        continue
                    }
                }
                // Join the generation worker before giving up either gate.
                generationTask.cancel()
                await generationTask.value
                let failure = access?.failure
                let holdsAccess = access?.holdsExclusiveAccess ?? true
                if failure == nil, holdsAccess,
                    carriesMedia || MLX.Memory.cacheMemory > MLX.Memory.cacheLimit
                {
                    MLX.Memory.clearCache()
                }
                access?.release()
                gate.release()
                continuation.finish(throwing: failure)
            }
            continuation.onTermination = { _ in
                task.cancel()
                generationTask.cancel()
            }
        }
    }

    private struct PrefixCheckpoint: Sendable {
        let length: Int
        let role: LRUPromptCache<String>.Role
    }

    private static let prefixBoundarySentinel = "\u{1F}__MLX_PREFIX_BOUNDARY_SENTINEL__\u{1F}"

    private static func promptCacheKey(
        modelID: String,
        parameters: GenerateParameters
    ) -> String {
        let kvBits = parameters.kvBits.map(String.init) ?? "none"
        let kvScheme = parameters.kvScheme ?? "default"
        let maxKV = parameters.maxKVSize.map(String.init) ?? "unbounded"
        return "\(modelID)|kv=\(kvBits):\(parameters.kvGroupSize):\(parameters.quantizedKVStart):\(kvScheme):\(maxKV)"
    }

    private static func commonPrefixLength(_ lhs: [Int], _ rhs: [Int]) -> Int {
        let limit = min(lhs.count, rhs.count)
        var i = 0
        while i < limit && lhs[i] == rhs[i] {
            i += 1
        }
        return i
    }

    /// Derive template-exact prefix boundaries (leading system instructions and
    /// full pre-generation turn prefix) so even sliding-window models with
    /// non-trimmable `RotatingKVCache` reuse shared prefixes across stateless
    /// and multi-turn requests. Only runs when enough uncached tokens remain.
    private func computePrefixCheckpoints(
        request: OpenAIChatCompletionRequest,
        promptTokens: [Int],
        cachedPrefixLength: Int,
        minCheckpointTokens: Int
    ) async -> [PrefixCheckpoint] {
        let totalTokens = promptTokens.count
        let uncachedTokens = totalTokens - cachedPrefixLength
        guard uncachedTokens >= minCheckpointTokens, totalTokens > 1 else {
            return []
        }

        var checkpoints: [PrefixCheckpoint] = []
        var lastBoundary = cachedPrefixLength

        // 1. Leading system prompt boundary (survives across stateless calls
        //    sharing the same system instructions + tool declarations).
        let leadingSystemCount = request.messages.prefix(while: { $0.role == .system }).count
        if leadingSystemCount > 0, leadingSystemCount < request.messages.count,
            cachedPrefixLength < minCheckpointTokens
        {
            var probe = request
            probe.messages =
                Array(request.messages[0 ..< leadingSystemCount])
                + [OpenAIChatMessage(role: .user, content: .text(Self.prefixBoundarySentinel))]
            if let probeInput = try? prepareUserInput(for: probe),
                let probePrepared = try? await model.prepare(input: probeInput)
            {
                let probeTokens = probePrepared.text.tokens.asArray(Int.self)
                let boundary = min(
                    Self.commonPrefixLength(promptTokens, probeTokens), totalTokens - 1)
                if boundary >= minCheckpointTokens, boundary > lastBoundary {
                    checkpoints.append(.init(length: boundary, role: .system))
                    lastBoundary = boundary
                }
            }
        }

        // 2. Full pre-generation conversation boundary (exact prefix of the next
        //    turn in multi-turn conversations, before model-specific thinking/
        //    generation suffix tokens).
        if request.messages.last?.role != .assistant,
            totalTokens - 1 - lastBoundary >= minCheckpointTokens
        {
            var turnProbe = request
            turnProbe.messages =
                request.messages
                + [OpenAIChatMessage(role: .assistant, content: .text(Self.prefixBoundarySentinel))]
            if let probeInput = try? prepareUserInput(for: turnProbe),
                let probePrepared = try? await model.prepare(input: probeInput)
            {
                let probeTokens = probePrepared.text.tokens.asArray(Int.self)
                let boundary = min(
                    Self.commonPrefixLength(promptTokens, probeTokens), totalTokens - 1)
                if boundary >= minCheckpointTokens, boundary - lastBoundary >= minCheckpointTokens {
                    checkpoints.append(.init(length: boundary, role: .user))
                }
            }
        }

        return checkpoints
    }

    private func generateWithPrefixCache(
        input: consuming sending LMInput,
        promptTokens: [Int],
        parameters: GenerateParameters,
        tools: [[String: any Sendable]]?,
        cacheKey: String,
        hitSnapshot: PromptCacheSnapshot?,
        cachedPrefixLength: Int,
        checkpoints: [PrefixCheckpoint],
        promptCache: ContainerPromptCacheStore
    ) async throws -> (AsyncStream<Generation>, Task<Void, Never>, TimeInterval) {
        let initialCache = hitSnapshot?.cache
        let initialState = hitSnapshot?.state
        let payload = (input, initialCache, initialState)
        return try await model.perform(nonSendable: payload) { context, values in
            let (preparedInput, reusedCache, reusedState) = values
            var activeCache = reusedCache
            var activeState = reusedState
            var cursor = cachedPrefixLength
            var extraPrefillTime: TimeInterval = 0

            if !checkpoints.isEmpty {
                let prefillStart = Date()
                let cache = try activeCache ?? context.model.newCache(parameters: parameters)
                if !cache.isEmpty {
                    activeCache = cache
                    for checkpoint in checkpoints where checkpoint.length > cursor {
                        try Task.checkCancellation()
                        let slice = LMInput(
                            tokens: preparedInput.text.tokens[.ellipsis, cursor ..< checkpoint.length]
                        )
                        switch try context.model.prepare(
                            slice, cache: cache, state: activeState, prefill: parameters.prefill)
                        {
                        case .logits(let out):
                            activeState = out.state
                        case .tokens(let remaining):
                            let totalRemaining = remaining.tokens.size
                            let chunked = try parameters.prefill.forEachChunk(
                                total: totalRemaining, reserving: 1
                            ) { range in
                                let out = context.model(
                                    remaining[.newAxis, range], cache: cache, state: activeState)
                                activeState = out.state
                                eval(cache)
                                if MLX.Memory.cacheMemory > MLX.Memory.cacheLimit {
                                    MLX.Memory.clearCache()
                                }
                            }
                            let tail = chunked > 0 ? remaining[chunked...] : remaining
                            let out = context.model(tail, cache: cache, state: activeState)
                            activeState = out.state
                        }
                        for layer in cache {
                            (layer as? RotatingKVCache)?.compactToWindow()
                        }
                        let arrays = cache.flatMap(\.state)
                        if !arrays.isEmpty {
                            eval(arrays)
                        }
                        if MLX.Memory.cacheMemory > MLX.Memory.cacheLimit {
                            MLX.Memory.clearCache()
                        }
                        cursor = checkpoint.length
                        if cache.allSatisfy({ $0.offset == checkpoint.length }) {
                            promptCache.insert(
                                model: cacheKey,
                                tokens: Array(promptTokens[0 ..< checkpoint.length]),
                                cache: cache,
                                state: activeState,
                                role: checkpoint.role
                            )
                        }
                    }
                    extraPrefillTime = Date().timeIntervalSince(prefillStart)
                }
            }

            let generationInput: LMInput =
                cursor > 0
                ? LMInput(tokens: preparedInput.text.tokens[.ellipsis, cursor...])
                : preparedInput
            let (stream, generationTask) = try MLXLMCommon.generateTask(
                input: generationInput,
                cache: activeCache,
                state: activeState,
                parameters: parameters,
                context: context,
                tools: tools
            )
            return (stream, generationTask, extraPrefillTime)
        }
    }

    func prepareUserInput(for request: OpenAIChatCompletionRequest) throws -> sending UserInput {
        let context = try Self.chatTemplateContext(for: request)
        let tools = request.tools?.map { $0.toolSpec() }
        if supportsVision {
            let images = try MLXServerMediaDecoder.imagesByMessage(request.messages)
            let chat = zip(request.messages, images).map { message, images in
                var entry = message.chatMessage()
                entry.images = images
                entry.templateFields = message.templateMessage()
                return entry
            }
            return UserInput(chat: chat, tools: tools, additionalContext: context)
        }
        if request.messages.contains(where: { $0.content.hasMedia }) {
            throw MLXModelContainerEngineError.mediaUnsupported
        }
        if Self.requiresTemplateMessages(request.messages) {
            return UserInput(
                messages: request.messages.map { $0.templateMessage() },
                tools: tools, additionalContext: context)
        }
        return UserInput(
            chat: request.messages.map { $0.chatMessage() },
            tools: tools, additionalContext: context)
    }

    /// True when any message carries a field that `Chat.Message` (role +
    /// text content only) cannot represent — the signal to render through
    /// `templateMessage()` dictionaries instead of the structured chat.
    /// Covers tool-use history (`tool_calls`, `tool_call_id`,
    /// `reasoning_content`) AND the OpenAI `name` field (named participants /
    /// functions): all are dropped on the `chatMessage()` path, so a plain
    /// history that only sets `name` would otherwise be silently collapsed
    /// to role/content before the template renders. Internal (not private)
    /// so the predicate is directly testable.
    static func requiresTemplateMessages(_ messages: [OpenAIChatMessage]) -> Bool {
        messages.contains {
            ($0.toolCalls?.isEmpty == false) || $0.toolCallID != nil
                || $0.reasoningContent != nil || $0.name != nil
        }
    }

    /// This iterator does not own a request-scoped RNG or logit-bias processor.
    /// Reject unsupported controls here, not in the shared wire validator:
    /// native CBv2 engines implement them and must continue to accept them.
    static func validateSamplingControls(_ request: OpenAIChatCompletionRequest) throws {
        if request.seed != nil {
            throw MLXModelContainerEngineError.unsupportedSamplingControl("seed")
        }
        if request.logitBias?.isEmpty == false {
            throw MLXModelContainerEngineError.unsupportedSamplingControl("logit_bias")
        }
    }

    static func validateReasoningControls(_ request: OpenAIChatCompletionRequest) throws {
        _ = try reasoningEffort(for: request)
    }

    /// Chat-template variables derived from the reasoning controls.
    ///
    /// Structured output (`json_object` / `json_schema`) is enforced by a grammar from
    /// the first generated token, so a thinking channel opened by the template would
    /// collide with it. Observed on Gemma-4-26B: with thinking enabled, a strict
    /// `json_schema` request looped inside the first string until the token ceiling
    /// (0/2 valid, 146 s); with thinking disabled it was 2/2 valid in under 2 s.
    /// Guided requests therefore always render the template without thinking.
    static func chatTemplateContext(
        for request: OpenAIChatCompletionRequest
    ) throws -> [String: any Sendable]? {
        try effectiveReasoningEffort(for: request).map {
            ["enable_thinking": $0 != "none", "reasoning_effort": $0]
        }
    }

    /// The single source of truth for whether a request thinks. A validated
    /// explicit `reasoning.effort` applies unless structured output or an
    /// explicit `chat_template_kwargs.enable_thinking == false` suppresses
    /// `<think>`. Throws for an invalid effort or unsupported control.
    static func effectiveReasoningEffort(
        for request: OpenAIChatCompletionRequest
    ) throws -> String? {
        let effort = try reasoningEffort(for: request)
        if request.responseFormat?.requiresJSONOutput == true { return "none" }
        if request.chatTemplateKwargs?.enableThinking == false { return "none" }
        return effort
    }

    static func reasoningEffort(for request: OpenAIChatCompletionRequest) throws -> String? {
        let effort = request.reasoning?.effort?.lowercased()
        if let effort,
            !["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(effort)
        {
            throw MLXModelContainerEngineError.unsupportedReasoningControl(
                "reasoning.effort (expected none, minimal, low, medium, high, xhigh, or max)")
        }
        if request.reasoning?.enabled != nil {
            throw MLXModelContainerEngineError.unsupportedReasoningControl("reasoning.enabled")
        }
        return effort
    }

    static func taggedReasoningConfig(
        for parser: ReasoningParserFormat?, configuration: ModelConfiguration
    ) -> ReasoningConfig? {
        guard parser == .qwen3 || parser == .deepseekR1 else { return nil }
        if let config = configuration.reasoningConfig {
            guard config.startDelimiter == "<think>", config.endDelimiter == "</think>" else {
                return nil
            }
            return config
        }
        // Local-path checkpoints (e.g. Qwen4Exp) keep `configuration.reasoningConfig == nil`
        // so CBv2 does not inject a hard reasoning budget transition, while still needing
        // prompt-tail `<think>` priming so reasoning deltas stream immediately without
        // buffering inside `StreamingThinkReasoningParser` `.undecided`.
        return parser == .qwen3
            ? QwenReasoningProtocol.tagged
            : ReasoningConfig(
                startDelimiter: "<think>",
                endDelimiter: "</think>",
                promptStrategy: .alwaysOn,
                isSpecialToken: true
            )
    }

    static func reasoningEmitter(
        config: ReasoningConfig, tokenizer: any MLXLMCommon.Tokenizer, promptTail: [Int]
    ) -> ReasoningEventEmitter {
        let tail = tokenizer.decode(tokenIds: promptTail, skipSpecialTokens: false)
        return ReasoningEventEmitter(
            config: config, primedInside: ReasoningEventEmitter.promptEndsInsideReasoning(
                renderedPromptTail: tail, config: config))
    }

    public func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        let tokenizer = await model.tokenizer
        return .init(
            tokens: tokenizer.encode(
                text: request.prompt,
                addSpecialTokens: request.addSpecialTokens ?? true
            )
        )
    }

    public func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        let tokenizer = await model.tokenizer
        return .init(
            text: tokenizer.decode(
                tokenIds: request.tokens,
                skipSpecialTokens: request.skipSpecialTokens ?? false
            )
        )
    }

    public func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        // Full wire-type translation (role/content plus name,
        // tool_call_id, tool_calls with decoded arguments, and
        // reasoning_content) so `/apply-template` renders tool-use history
        // exactly like the serving path — not a role+content flattening.
        let messages = request.messages.map { $0.templateMessage() }
        let tools = request.tools?.map { $0.toolSpec() }
        let tokens = try await model.perform { context in
            try context.tokenizer.applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: nil
            )
        }
        return .init(tokens: tokens)
    }

    /// Validate a per-request `tool_call_parser` override WITHOUT mutating
    /// shared model state. The format was pinned once at load time
    /// (`MLXServer.run`); `streamChatCompletion` awaits `prepare` and
    /// `generate` separately, so a `model.update` here would let request B's
    /// parser overwrite the shared `ModelContext.configuration` before
    /// request A's stream snapshots it — parsing A's output with B's grammar.
    /// Accept `nil`/`"auto"` (trust the server) and any override that
    /// RESOLVES to the pinned format; reject a conflicting one, exactly as
    /// the deleted v1 batched adapter did (`validateToolCallParserOverride`).
    func validateToolParserOverride(
        for request: OpenAIChatCompletionRequest
    ) async throws {
        // The pinned format MUST mirror what the generation loop actually
        // parses with: `modelConfiguration.toolCallFormat ?? .json`
        // (`generateTask`). An explicit --tool-call-parser was already
        // resolved into the configuration at load (`MLXServer.run`), and
        // the factory's config-data inference fills it otherwise — so a nil
        // format here means the stream parses `.json`, and the validator
        // must pin `.json` too. Deriving a different fallback (e.g. from
        // --model-type) would wrongly reject a per-request override that
        // MATCHES the stream's real behavior.
        let pinned = await model.configuration.toolCallFormat ?? .json
        try Self.validateToolParserOverride(
            requested: request.toolCallParser, pinned: pinned, modelType: modelType)
    }

    /// Pure validator (mirrors the deleted v1 adapter's static helper, kept
    /// testable without a loaded container): accept `nil`/`"auto"` (trust
    /// the server) and any override that RESOLVES to `pinned`; throw on a
    /// resolved-format mismatch. Internal (not private) so tests can drive it.
    static func validateToolParserOverride(
        requested: String?, pinned: ToolCallFormat, modelType: String?
    ) throws {
        guard let requested else { return }
        if requested.lowercased() == "auto" { return }
        let resolved = try ServerToolParser.resolve(
            requested: requested, modelType: modelType)
        if resolved != pinned {
            throw MLXModelContainerEngineError.unsupportedToolCallParser(
                pinned: pinned, requested: resolved)
        }
    }
}

extension ReasoningEventEmitter.Segment {
    var serverEvent: MLXServerGenerationEvent {
        switch self {
        case .response(let text): .parsed(.init(content: text, reasoningContent: nil))
        case .reasoning(let text): .parsed(.init(content: "", reasoningContent: text))
        }
    }
}

public enum MLXServerModelLoader {
    public static func load(
        configuration: ModelConfiguration
    ) async throws -> ModelContainer {
        try await load(configuration: configuration, toolCallParser: nil, modelType: nil).model
    }

    static func load(
        configuration: ModelConfiguration,
        toolCallParser: String?,
        modelType: String?,
        preferCBv2Text: Bool = false
    ) async throws -> (model: ModelContainer, supportsVision: Bool, modelDirectory: URL) {
        var resolved = try await MLXLMCommon.resolve(
            configuration: configuration, from: #hubDownloader(), useLatest: false,
            progressHandler: { _ in })
        let configURL = resolved.modelDirectory.appendingPathComponent("config.json")
        let kind = try JSONDecoder.json5().decode(
            ModelKind.self, from: Data(contentsOf: configURL))
        let normalizedKind = kind.modelType.lowercased()

        let qwenToolTypes: Set<String> = [
            "qwen3_5", "qwen3_5_moe", "qwen3_5_text",
            "qwen3_8", "qwen3_8_moe", "qwen3_8_text",
            "qwen4_exp", "qwen4_exp_text",
            "qwen4_moe", "qwen4_moe_text",
        ]
        if let toolCallParser, toolCallParser.lowercased() != "auto" {
            resolved.toolCallFormat = try ServerToolParser.resolve(
                requested: toolCallParser, modelType: modelType ?? kind.modelType)
        } else if resolved.toolCallFormat == nil,
            qwenToolTypes.contains(normalizedKind)
                || modelType.map({ qwenToolTypes.contains($0.lowercased()) }) == true
        {
            resolved.toolCallFormat = .xmlFunction
        }

        let vlmRegistered = await VLMTypeRegistry.shared.contains(kind.modelType)
        let llmRegistered = await LLMTypeRegistry.shared.contains(kind.modelType)
        // For --batch-v2 on Qwen 3.5/3.8 checkpoints, LLMModelFactory exposes the native
        // CBv2 paged+MTP model (Qwen35Model). Qwen4Exp VLM already embeds Qwen4ExpTextModel.
        let preferLLMForCBv2 =
            preferCBv2Text && llmRegistered
            && ["qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe"].contains(normalizedKind)
        let useVLM = vlmRegistered && !preferLLMForCBv2 && (kind.hasVisionConfig || !llmRegistered)
        let tokenizerLoader = #huggingFaceTokenizerLoader()
        if useVLM {
            let context = try await VLMModelFactory.shared._load(
                configuration: resolved, tokenizerLoader: tokenizerLoader)
            return (
                ModelContainer(context: context),
                !resolved.excludedComponents.contains(.vision),
                resolved.modelDirectory
            )
        }
        let context = try await LLMModelFactory.shared._load(
            configuration: resolved, tokenizerLoader: tokenizerLoader)
        return (ModelContainer(context: context), false, resolved.modelDirectory)
    }

    /// Load a model and return the raw `MLXLMCommon.ModelContext` for
    /// caller-managed inference without the serial-access `ModelContainer`.
    public static func loadContext(
        configuration: ModelConfiguration
    ) async throws -> sending ModelContext {
        try await #huggingFaceLoadModel(configuration: configuration)
    }

    private struct ModelKind: Decodable {
        let modelType: String
        let hasVisionConfig: Bool

        private enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case visionConfig = "vision_config"
        }

        init(from decoder: any Swift.Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try values.decode(String.self, forKey: .modelType)
            if values.contains(.visionConfig) {
                hasVisionConfig = try !values.decodeNil(forKey: .visionConfig)
            } else {
                hasVisionConfig = false
            }
        }
    }
}
