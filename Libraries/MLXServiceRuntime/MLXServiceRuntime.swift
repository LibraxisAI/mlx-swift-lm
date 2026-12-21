// MLXServiceRuntime: transport-neutral model runners for desktop hosts.
//
// One resident model at a time, loaded on demand and evicted on request, on
// cancellation, or after streaming idle timeout. Hosts own scheduling, transport
// and process lifecycle; the runtime owns model loading, input validation,
// thermal/QoS pacing, inference and MLX memory.

import AVFoundation
import CoreImage
import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import MLXAudioTTS
import MLXAudioVAD
import MLXEmbedders
import MLXGuidedGeneration
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXServiceContract
import MLXVLM
import MLXWhisper
import Tokenizers

#if canImport(Darwin)
import Darwin
#endif

public struct MLXServiceRuntimeConfiguration: Sendable {
    /// Download missing model files from the Hugging Face Hub. Off for hosts
    /// that run offline and ship or pre-stage their weights.
    public var allowsDownloads: Bool
    public var hubCache: HubCache
    /// MLX buffer-cache limit applied when the runtime is created. `nil` keeps
    /// the process-wide value the host already set.
    public var cacheLimitBytes: Int?
    /// Metal library to load MLX kernels from, applied when the runtime is
    /// created. Bundled hosts (an XPC service, a helper tool) pass their
    /// `default.metallib`; `nil` keeps MLX's own lookup.
    public var metalLibrary: URL?
    /// Streaming thermal pacing, buffer-pool retention, idle eviction, and
    /// opportunistic ThermalForge fan policy.
    public var thermalPolicy: MLXThermalPolicyConfiguration
    /// System thermal/hardware probe (overridable in tests).
    public var thermalEnvironment: any MLXThermalEnvironmentProviding
    /// Optional custom fan-daemon socket transport (overridable in tests).
    public var fanTransport: (any MLXFanDaemonTransport)?
    /// Called before every model load. Throw to refuse the load.
    public var memoryGate: @Sendable () throws -> Void

    public init(
        allowsDownloads: Bool = true,
        hubCache: HubCache = .default,
        cacheLimitBytes: Int? = 64 * 1024 * 1024,
        metalLibrary: URL? = nil,
        thermalPolicy: MLXThermalPolicyConfiguration = .init(),
        thermalEnvironment: any MLXThermalEnvironmentProviding = SystemMLXThermalEnvironment(),
        fanTransport: (any MLXFanDaemonTransport)? = nil,
        memoryGate: @escaping @Sendable () throws -> Void = MLXMemoryGate.requireFreeMemory(
            percent: 15)
    ) {
        self.allowsDownloads = allowsDownloads
        self.hubCache = hubCache
        self.cacheLimitBytes = cacheLimitBytes
        self.metalLibrary = metalLibrary
        self.thermalPolicy = thermalPolicy
        self.thermalEnvironment = thermalEnvironment
        self.fanTransport = fanTransport
        self.memoryGate = memoryGate
    }
}

public enum MLXMemoryGate {
    /// Refuses a load when reclaimable system memory is under `percent` of
    /// physical memory. Reads Mach VM statistics in-process, without blocking
    /// on a child process.
    public static func requireFreeMemory(percent minimum: Int) -> @Sendable () throws -> Void {
        {
            guard let percent = availableMemoryPercent(), percent >= minimum else {
                throw MLXServiceError.memoryPressure
            }
        }
    }

    /// Free and inactive pages as a percentage of physical memory, or `nil` when
    /// the statistics are unavailable. XNU already counts speculative pages in
    /// `free_count`, and purgeable pages overlap the active and inactive queues,
    /// so adding either would overstate what is available.
    public static func availableMemoryPercent() -> Int? {
        #if canImport(Darwin)
        var statistics = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &statistics) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        let total = ProcessInfo.processInfo.physicalMemory
        let pageSize = UInt64(max(0, sysconf(_SC_PAGESIZE)))
        guard result == KERN_SUCCESS, total > 0, pageSize > 0 else { return nil }
        let pages = UInt64(statistics.free_count) + UInt64(statistics.inactive_count)
        return Int(min(100, pages * pageSize * 100 / total))
        #else
        return nil
        #endif
    }
}

/// Manages cancellable streaming idle-eviction and OS thermal-pressure watchers
/// without holding locks across suspension points.
private actor StreamingLifecycleWatchdog {
    private var idleTask: Task<Void, Never>?
    private var thermalNotificationTask: Task<Void, Never>?

    func startThermalObserver(onCritical: @escaping @Sendable () async -> Void) {
        guard thermalNotificationTask == nil else { return }
        thermalNotificationTask = Task(priority: .utility) {
            let notifications = NotificationCenter.default.notifications(
                named: ProcessInfo.thermalStateDidChangeNotification)
            for await _ in notifications {
                if Task.isCancelled { break }
                if ProcessInfo.processInfo.thermalState == .critical {
                    await onCritical()
                }
            }
        }
    }

    func cancelIdleTimer() {
        idleTask?.cancel()
        idleTask = nil
    }

    func scheduleIdleTimers(
        bufferReleaseSeconds: Double,
        modelEvictionSeconds: Double,
        onReleaseBuffers: @escaping @Sendable () async -> Void,
        onEvictModel: @escaping @Sendable () async -> Void
    ) {
        idleTask?.cancel()
        guard bufferReleaseSeconds > 0 || modelEvictionSeconds > 0 else {
            idleTask = nil
            return
        }
        idleTask = Task(priority: .utility) {
            let firstSleep = max(0, bufferReleaseSeconds)
            if firstSleep > 0 {
                try? await Task.sleep(for: .milliseconds(Int((firstSleep * 1000.0).rounded())))
                if Task.isCancelled { return }
                await onReleaseBuffers()
            }
            if modelEvictionSeconds > 0 {
                let remaining = max(0, modelEvictionSeconds - firstSleep)
                if remaining > 0 {
                    try? await Task.sleep(for: .milliseconds(Int((remaining * 1000.0).rounded())))
                }
                if Task.isCancelled { return }
                await onEvictModel()
            }
        }
    }

    func shutdown() {
        idleTask?.cancel()
        idleTask = nil
        thermalNotificationTask?.cancel()
        thermalNotificationTask = nil
    }
}

/// Runs service requests one at a time. Concurrent callers queue: a request
/// never starts, loads or evicts while another one is still on the GPU.
public final class MLXServiceRuntime: Sendable {
    /// Operations this runtime serves, reported by `.capabilities`.
    public static let operations = [
        "transcribe", "detectLanguage", "warmup", "generate", "embed", "detectSpeech", "diarize",
        "synthesize", "thermalStatus", "capabilities", "ping",
    ]

    private let configuration: MLXServiceRuntimeConfiguration
    private let engine: SerialAccessContainer<Engine>
    private let thermalController: MLXSmartThermalController
    private let watchdog: StreamingLifecycleWatchdog

    public init(configuration: MLXServiceRuntimeConfiguration = .init()) {
        self.configuration = configuration
        if let library = configuration.metalLibrary { GPU.metallib = library }
        if let limit = configuration.cacheLimitBytes { Memory.cacheLimit = limit }
        let controller = MLXSmartThermalController(
            policy: configuration.thermalPolicy,
            environment: configuration.thermalEnvironment,
            fanTransport: configuration.fanTransport
        )
        self.thermalController = controller
        let serialEngine = SerialAccessContainer(
            Engine(configuration: configuration, thermalController: controller))
        self.engine = serialEngine
        let lifecycleWatchdog = StreamingLifecycleWatchdog()
        self.watchdog = lifecycleWatchdog
        let onCriticalThermal: @Sendable () async -> Void = { [weak serialEngine] in
            await serialEngine?.read { engine in
                engine.handleCriticalThermalNotification()
            }
        }
        Task(priority: .utility) {
            await lifecycleWatchdog.startThermalObserver(onCritical: onCriticalThermal)
        }
    }

    deinit {
        let lifecycleWatchdog = watchdog
        let controller = thermalController
        Task(priority: .utility) {
            await lifecycleWatchdog.shutdown()
            _ = await controller.restoreAuto()
        }
    }

    /// Drops the resident model and the MLX buffer cache once the GPU is idle.
    public func evict() async {
        await watchdog.cancelIdleTimer()
        await engine.read { $0.evict() }
    }

    /// Frees the MLX buffer cache once the GPU is idle, keeping the resident
    /// model. For a memory-pressure warning; use `evict()` when critical.
    public func clearCache() async {
        await engine.read { $0.clearStreamingBuffers() }
    }

    /// Ends an active `.streamingSession`, immediately releasing temporary Metal
    /// buffers (and optionally resident model weights).
    public func endStreamingSession(evictWeights: Bool = false) async {
        await watchdog.cancelIdleTimer()
        await engine.read { engine in
            if evictWeights {
                engine.evict()
            } else {
                engine.endStreamingSessionKeepWeights()
            }
        }
    }

    /// Current thermal cadence budget and opportunistic fan state. Does not wait
    /// behind running GPU inference.
    public func thermalSnapshot() async -> MLXThermalSnapshot {
        await thermalController.snapshot()
    }

    /// Notifies the thermal controller that microphone capture is starting.
    ///
    /// On `.builtInMicrophone`, immediately cancels any post-Stop fan drain back
    /// to Apple `auto` before noise-floor calibration and enforces Mic-Lock.
    @discardableResult
    public func beginAudioCapture(profile: MLXAudioCaptureProfile) async -> MLXThermalSnapshot {
        await thermalController.beginCapture(profile: profile)
    }

    /// Notifies the thermal controller that microphone capture stopped (`Stop`).
    ///
    /// Flushes temporary streaming Metal buffers once (if requested) and triggers
    /// a bounded soft post-Stop heat-soak drain when `/tmp/thermalforge.sock` is
    /// reachable and the SoC die is hot.
    @discardableResult
    public func endAudioCapture(flushStreamingBuffers: Bool = true) async -> MLXThermalSnapshot {
        if flushStreamingBuffers {
            await engine.read { $0.endStreamingSessionKeepWeights() }
        }
        return await thermalController.endCapture()
    }

    /// True when a model is currently resident in memory (for diagnostics and tests).
    public var hasResidentModel: Bool {
        get async {
            await engine.read { $0.hasResidentModel }
        }
    }

    /// Runs one request, emitting its events in order. Throws `MLXServiceError`
    /// or `CancellationError`; the host turns either into its terminal event.
    public func run(_ request: MLXRequest, emit: @Sendable (MLXEvent) -> Void) async throws {
        if request.operation == .thermalStatus {
            guard request.contractVersion == MLXServiceContractVersion.current else {
                throw MLXServiceError.unsupportedContract
            }
            emit(.thermalStatus(await thermalController.snapshot()))
            return
        }

        await watchdog.cancelIdleTimer()

        let outcome: StreamingIdleSchedule?
        if request.isSustainedStreaming {
            // Execute sustained streaming inference inside a detached .utility task
            // so Metal command encoding and per-token CPU-GPU barriers never inherit
            // a caller's .userInteractive / .userInitiated priority and over-volt DVFS,
            // while forwarding events to the non-escaping `emit` callback in order.
            outcome = try await Self.runStreamingAtUtilityPriority(
                engine: engine, request: request, emit: emit)
        } else {
            outcome = try await engine.read { engine in
                try await engine.run(request, emit: emit)
            }
        }

        if let schedule = outcome {
            let expectedEpoch = schedule.epoch
            await watchdog.scheduleIdleTimers(
                bufferReleaseSeconds: schedule.bufferReleaseSeconds,
                modelEvictionSeconds: schedule.modelEvictionSeconds,
                onReleaseBuffers: { [weak engine] in
                    await engine?.read { $0.releaseIdleBuffersIfCurrent(epoch: expectedEpoch) }
                },
                onEvictModel: { [weak engine] in
                    await engine?.read { $0.evictIdleModelIfCurrent(epoch: expectedEpoch) }
                }
            )
        }
    }

    private static func runStreamingAtUtilityPriority(
        engine: SerialAccessContainer<Engine>,
        request: MLXRequest,
        emit: @Sendable (MLXEvent) -> Void
    ) async throws -> StreamingIdleSchedule? {
        try Task.checkCancellation()
        let (events, continuation) = AsyncStream<MLXEvent>.makeStream()
        let detached = Task.detached(priority: .utility) {
            defer { continuation.finish() }
            return try await engine.read { engine in
                try await engine.run(request) { event in
                    continuation.yield(event)
                }
            }
        }
        return try await withTaskCancellationHandler {
            for await event in events {
                emit(event)
            }
            return try await detached.value
        } onCancel: {
            detached.cancel()
            continuation.finish()
        }
    }
}

struct MLXGrammarGenerationOptions: Sendable, Equatable {
    let fastForward: Bool
    let maxFastForwardTokens: Int?
}

extension MLXServiceRuntime {
    static func makeWhisperTranscriptionOptions(
        language: MLXLanguage,
        hotwords: [String],
        extraOptions: MLXTranscribeOptions?,
        isSustainedStreaming: Bool
    ) throws -> WhisperTranscriptionOptions {
        guard hotwords.count <= MLXServiceLimits.maxHotwords,
            hotwords.allSatisfy({ $0.utf8.count <= MLXServiceLimits.maxHotwordBytes }),
            language.rawValue.utf8.count <= MLXServiceLimits.maxLanguageBytes
        else { throw MLXServiceError.invalidRequest }
        if let prompt = extraOptions?.initialPrompt {
            guard prompt.utf8.count <= MLXServiceLimits.maxInitialPromptBytes,
                !prompt.contains("\0")
            else { throw MLXServiceError.invalidRequest }
        }
        if let threshold = extraOptions?.noSpeechThreshold {
            guard threshold.isFinite, (0.0 ... 1.0).contains(threshold) else {
                throw MLXServiceError.invalidRequest
            }
        }
        let resolvedHotwords: [WhisperHotword]
        if let weighted = extraOptions?.hotwordBoosts {
            guard weighted.count <= MLXServiceLimits.maxHotwords,
                weighted.allSatisfy({
                    !$0.term.isEmpty
                        && $0.term.utf8.count <= MLXServiceLimits.maxHotwordBytes
                        && $0.boost.isFinite
                })
            else { throw MLXServiceError.invalidRequest }
            resolvedHotwords = weighted.map { WhisperHotword(term: $0.term, boost: $0.boost) }
        } else {
            resolvedHotwords = hotwords.map { WhisperHotword(term: $0, boost: 2.0) }
        }

        let singlePassGreedy = extraOptions?.singlePassGreedy ?? isSustainedStreaming
        let alignWords =
            (extraOptions?.alignWords ?? true) || (extraOptions?.includeAlignment ?? false)
        let disableNoSpeechSuppression = extraOptions?.disableNoSpeechSuppression ?? false
        let noSpeechThreshold: Float? =
            disableNoSpeechSuppression
            ? nil
            : (extraOptions?.noSpeechThreshold.map(Float.init) ?? 0.6)

        return WhisperTranscriptionOptions(
            language: language.whisperCode,
            withTimestamps: extraOptions?.withTimestamps ?? true,
            temperature: 0.0,
            initialPrompt: extraOptions?.initialPrompt,
            noSpeechThreshold: noSpeechThreshold,
            disableNoSpeechSuppression: disableNoSpeechSuppression,
            temperatureSchedule: singlePassGreedy ? [0.0] : [0.0, 0.2, 0.4, 0.6],
            alignWords: alignWords,
            hotwords: resolvedHotwords,
            useDedicatedGPUStream: isSustainedStreaming
        )
    }

    static func makeGenerateUserInput(
        prompt: String,
        imageData: [Data],
        options: MLXGenerateOptions?
    ) throws -> sending UserInput {
        guard !prompt.isEmpty, prompt.utf8.count <= MLXServiceLimits.maxPromptBytes,
            imageData.count <= MLXServiceLimits.maxImages
        else { throw MLXServiceError.invalidRequest }
        if let systemPrompt = options?.systemPrompt {
            guard systemPrompt.utf8.count <= MLXServiceLimits.maxPromptBytes,
                !systemPrompt.contains("\0")
            else { throw MLXServiceError.invalidRequest }
        }
        if let imageLabels = options?.imageLabels {
            guard imageLabels.count <= imageData.count,
                imageLabels.allSatisfy({
                    $0.utf8.count <= MLXServiceLimits.maxImageLabelBytes && !$0.contains("\0")
                })
            else { throw MLXServiceError.invalidRequest }
        }

        let labels = options?.imageLabels
        let images = try imageData.enumerated().map { index, data in
            guard let image = CIImage(data: data),
                Double(image.extent.width) <= MLXServiceLimits.maxImageSide,
                Double(image.extent.height) <= MLXServiceLimits.maxImageSide
            else { throw MLXServiceError.invalidRequest }
            let rawLabel = labels.flatMap { index < $0.count ? $0[index] : nil }
            let label = rawLabel.flatMap { $0.isEmpty ? nil : $0 }
            return UserInput.Image.ciImage(image, label: label)
        }

        var messages: [Chat.Message] = []
        if let systemPrompt = options?.systemPrompt, !systemPrompt.isEmpty {
            messages.append(.system(systemPrompt))
        }
        messages.append(.user(prompt, images: images))
        let additionalContext = options?.additionalContext?.mapValues(\.sendableValue)
        return UserInput(chat: messages, additionalContext: additionalContext)
    }

    static func makeGenerateParameters(
        maxTokens: Int,
        options: MLXGenerateOptions?
    ) throws -> MLXLMCommon.GenerateParameters {
        guard (1 ... MLXServiceLimits.maxGenerationTokens).contains(maxTokens) else {
            throw MLXServiceError.invalidRequest
        }
        if let repetitionPenalty = options?.repetitionPenalty {
            guard repetitionPenalty.isFinite, repetitionPenalty > 0 else {
                throw MLXServiceError.invalidRequest
            }
        }
        if let repetitionContextSize = options?.repetitionContextSize {
            guard repetitionContextSize >= 0 else {
                throw MLXServiceError.invalidRequest
            }
        }

        var parameters = MLXLMCommon.GenerateParameters(maxTokens: maxTokens, temperature: 0)
        parameters.kvBits = 8
        parameters.repetitionPenalty = options?.repetitionPenalty
        if let repetitionContextSize = options?.repetitionContextSize {
            parameters.repetitionContextSize = repetitionContextSize
        }
        return parameters
    }

    static func makeGrammarGenerationOptions(
        jsonSchema: String?,
        options: MLXGenerateOptions?
    ) throws -> MLXGrammarGenerationOptions? {
        if let maxFastForwardTokens = options?.maxFastForwardTokens {
            guard maxFastForwardTokens >= 0 else {
                throw MLXServiceError.invalidRequest
            }
        }
        guard let jsonSchema else { return nil }
        guard jsonSchema.utf8.count <= MLXServiceLimits.maxJSONSchemaBytes else {
            throw MLXServiceError.invalidRequest
        }
        return MLXGrammarGenerationOptions(
            fastForward: options?.fastForward ?? false,
            maxFastForwardTokens: options?.maxFastForwardTokens
        )
    }
}

private struct StreamingIdleSchedule: Sendable {
    let epoch: UInt64
    let bufferReleaseSeconds: Double
    let modelEvictionSeconds: Double
}

extension MLXOperation {
    fileprivate static func == (lhs: MLXOperation, rhs: MLXOperation) -> Bool {
        switch (lhs, rhs) {
        case (.thermalStatus, .thermalStatus): true
        default: false
        }
    }
}

/// Mutable runtime state. Only ever touched inside the runtime's serial container.
private final class Engine {
    private enum Kind: Equatable { case whisper, language, vision, embedding, vad, diarizer, tts }

    private struct ResidentKey: Equatable {
        let id: String
        let weightsFile: String?
        let kind: Kind
    }

    private enum Model {
        case whisper(WhisperEngine)
        case language(ModelContainer)
        case embedding(EmbedderModelContainer)
        case vad(SileroVAD)
        case diarizer(SerialAccessContainer<SortformerModel>)
        case tts(SerialAccessContainer<any SpeechGenerationModel>)
    }

    /// Weight files a cached model directory may hold, matching what a download fetches.
    private static let weightExtensions: Set<String> = ["safetensors", "npz", "pt"]
    /// Keep raw alignment QK frames safely below a 16 MiB host wire ceiling.
    private static let maxAlignmentMatrixFloats = 2 * 1024 * 1024

    private let configuration: MLXServiceRuntimeConfiguration
    private let thermalController: MLXSmartThermalController
    private var resident: (key: ResidentKey, model: Model)?
    private var streamingEpoch: UInt64 = 0
    private var lastSustainedGPUCompletion: ContinuousClock.Instant?
    private var inStreamingPoolRegime = false

    init(
        configuration: MLXServiceRuntimeConfiguration,
        thermalController: MLXSmartThermalController
    ) {
        self.configuration = configuration
        self.thermalController = thermalController
    }

    var hasResidentModel: Bool {
        resident != nil
    }

    func evict() {
        streamingEpoch &+= 1
        Stream.defaultStream.synchronize()
        resident = nil
        restoreDefaultCacheLimitIfNeeded()
        Memory.clearCache()
    }

    func clearStreamingBuffers() {
        streamingEpoch &+= 1
        Self.releaseBuffers()
    }

    func endStreamingSessionKeepWeights() {
        streamingEpoch &+= 1
        restoreDefaultCacheLimitIfNeeded()
        Self.releaseBuffers()
    }

    func releaseIdleBuffersIfCurrent(epoch: UInt64) {
        guard epoch == streamingEpoch else { return }
        restoreDefaultCacheLimitIfNeeded()
        Self.releaseBuffers()
    }

    func evictIdleModelIfCurrent(epoch: UInt64) {
        guard epoch == streamingEpoch, resident != nil else { return }
        evict()
    }

    func handleCriticalThermalNotification() {
        Memory.cacheLimit = configuration.thermalPolicy.pressuredCacheLimitBytes
        Self.releaseBuffers()
    }

    /// Waits for queued GPU work, then frees the MLX buffer cache.
    static func releaseBuffers() {
        Stream.defaultStream.synchronize()
        Memory.clearCache()
    }

    func run(
        _ request: MLXRequest,
        emit: @Sendable (MLXEvent) -> Void
    ) async throws -> StreamingIdleSchedule? {
        try Task.checkCancellation()
        guard request.contractVersion == MLXServiceContractVersion.current else {
            throw MLXServiceError.unsupportedContract
        }
        guard
            request.operation.isModelFree
                || (!request.model.isEmpty
                    && request.model.utf8.count <= MLXServiceLimits.maxModelBytes)
        else { throw MLXServiceError.invalidRequest }

        if request.operation.isModelFree {
            try await perform(request.operation, emit: emit)
            return nil
        }

        streamingEpoch &+= 1
        let activeEpoch = streamingEpoch
        let policy = configuration.thermalPolicy
        var activeBudget: MLXStreamingThermalBudget?

        if request.isSustainedStreaming {
            let budget = await thermalController.recordStreamingActivity()
            activeBudget = budget
            applyStreamingCacheLimit(for: budget.thermalLevel)
            try await paceSustainedWindowIfNeeded(cooldownMs: budget.minimumInterWindowCooldownMs)
        } else if inStreamingPoolRegime {
            restoreDefaultCacheLimitIfNeeded()
        }

        var succeeded = false
        defer {
            if request.isSustainedStreaming {
                lastSustainedGPUCompletion = ContinuousClock.now
            }
            if request.residencyHint == .evictAfter || Task.isCancelled {
                evict()
            } else if request.residencyHint == .streamingSession && succeeded {
                // Keep the bounded Metal buffer pool warm across streaming windows to
                // eliminate per-window MTLBuffer/IOMMU churn; only shed under critical heat.
                if let budget = activeBudget, budget.thermalLevel == .critical {
                    Self.releaseBuffers()
                }
            } else {
                // Discrete keepWarm turn: keep weights warm, drop per-request temporaries.
                restoreDefaultCacheLimitIfNeeded()
                Self.releaseBuffers()
            }
        }

        do {
            try await infer(request, activeBudget: activeBudget, emit: emit)
            succeeded = true
        } catch let error as MLXServiceError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if Task.isCancelled { throw CancellationError() }
            throw MLXServiceError.inferenceFailed
        }

        guard request.residencyHint == .streamingSession else {
            return nil
        }
        let pressured = (activeBudget?.thermalLevel ?? .nominal) >= .serious
        let evictionSeconds =
            pressured
            ? policy.pressuredIdleModelEvictionSeconds
            : policy.idleModelEvictionSeconds
        return StreamingIdleSchedule(
            epoch: activeEpoch,
            bufferReleaseSeconds: policy.idleBufferReleaseSeconds,
            modelEvictionSeconds: evictionSeconds
        )
    }

    private func applyStreamingCacheLimit(for level: MLXThermalLevel) {
        let policy = configuration.thermalPolicy
        let target =
            level >= .serious
            ? policy.pressuredCacheLimitBytes
            : policy.streamingCacheLimitBytes
        Memory.cacheLimit = target
        inStreamingPoolRegime = true
        if level >= .serious {
            Memory.clearCache()
        }
    }

    private func restoreDefaultCacheLimitIfNeeded() {
        guard inStreamingPoolRegime else { return }
        inStreamingPoolRegime = false
        if let baseline = configuration.cacheLimitBytes {
            Memory.cacheLimit = baseline
        }
    }

    private func paceSustainedWindowIfNeeded(cooldownMs: Int) async throws {
        guard cooldownMs > 0, let last = lastSustainedGPUCompletion else { return }
        let elapsed = ContinuousClock.now - last
        let required = Duration.milliseconds(cooldownMs)
        if elapsed < required {
            try await Task.sleep(for: required - elapsed)
        }
        try Task.checkCancellation()
    }

    private func perform(
        _ operation: MLXOperation,
        emit: @Sendable (MLXEvent) -> Void
    ) async throws {
        switch operation {
        case .capabilities:
            emit(
                .capabilities(
                    MLXCapabilities(
                        contractVersion: MLXServiceContractVersion.current,
                        operations: MLXServiceRuntime.operations)))
        case .thermalStatus:
            emit(.thermalStatus(await thermalController.snapshot()))
        case .ping:
            return
        default:
            throw MLXServiceError.invalidRequest
        }
    }

    private func infer(
        _ request: MLXRequest,
        activeBudget: MLXStreamingThermalBudget?,
        emit: @Sendable (MLXEvent) -> Void
    ) async throws {
        switch request.operation {
        case .ping, .capabilities, .thermalStatus:
            throw MLXServiceError.invalidRequest
        case .warmup(let weightsFile):
            let validatedWeights = try Self.validateWeightsFile(weightsFile)
            let started = ContinuousClock.now
            let directory = try await modelDirectory(request.model, requiresTokenizer: false)
            if Self.isWhisperModelDirectory(directory) || validatedWeights != nil {
                guard
                    case .whisper(let engine) = try await load(
                        request.model, weightsFile: validatedWeights, kind: .whisper)
                else { throw MLXServiceError.modelUnavailable }
                let elapsed = Self.seconds(since: started)
                emit(
                    .modelReady(
                        MLXModelReadyInfo(
                            vocabSize: engine.config.vocabSize,
                            numMelBins: engine.config.numMelBins,
                            decoderLayers: engine.config.decoderLayers,
                            loadSeconds: elapsed
                        )))
            } else {
                guard validatedWeights == nil else { throw MLXServiceError.invalidRequest }
                guard
                    case .language(let container) = try await load(
                        request.model, weightsFile: nil, kind: .language)
                else { throw MLXServiceError.modelUnavailable }
                _ = await container.configuration
                let elapsed = Self.seconds(since: started)
                emit(.modelReady(MLXModelReadyInfo(loadSeconds: elapsed)))
            }
        case .detectLanguage(let pcm, let weightsFile):
            try validate(pcm)
            let validatedWeights = try Self.validateWeightsFile(weightsFile)
            guard
                case .whisper(let model) = try await load(
                    request.model, weightsFile: validatedWeights, kind: .whisper)
            else { throw MLXServiceError.modelUnavailable }
            let detected = try await model.detectLanguageTimed(
                pcm16kMono: pcm,
                useDedicatedGPUStream: request.isSustainedStreaming
            )
            try Task.checkCancellation()
            emit(
                .detectedLanguage(
                    language: MLXLanguage.auto.tag(detected: detected.language),
                    elapsedSeconds: detected.elapsedSeconds
                ))
        case .transcribe(let pcm, let language, let hotwords, let extraOptions):
            try validate(pcm)
            let validatedWeights = try Self.validateWeightsFile(extraOptions?.weightsFile)
            let options = try MLXServiceRuntime.makeWhisperTranscriptionOptions(
                language: language,
                hotwords: hotwords,
                extraOptions: extraOptions,
                isSustainedStreaming: request.isSustainedStreaming
            )

            guard
                case .whisper(let model) = try await load(
                    request.model, weightsFile: validatedWeights, kind: .whisper)
            else {
                throw MLXServiceError.modelUnavailable
            }

            let result = try await model.transcribe(pcm16kMono: pcm, options: options)
            try Task.checkCancellation()

            let budget: MLXStreamingThermalBudget
            if let activeBudget {
                budget = activeBudget
            } else {
                budget = await thermalController.currentBudget()
            }

            let segments: [MLXTranscriptionSegment]? =
                (extraOptions?.includeSegments ?? false)
                ? result.segments.map {
                    MLXTranscriptionSegment(start: $0.start, end: $0.end, text: $0.text)
                }
                : nil

            let alignment: MLXTranscriptionAlignment?
            if extraOptions?.includeAlignment ?? false,
                let raw = result.alignment,
                raw.qkValues.count <= Self.maxAlignmentMatrixFloats
            {
                let logprobs: [Float]? =
                    raw.tokenLogprobs.count == raw.textTokens.count ? raw.tokenLogprobs : nil
                alignment = MLXTranscriptionAlignment(
                    heads: raw.headCount,
                    rows: raw.rowCount,
                    frames: raw.frameCount,
                    sotPrefixLength: raw.sotPrefixLen,
                    contentFrames: raw.contentFrames,
                    textTokens: raw.textTokens,
                    tokenLogprobs: logprobs,
                    qkValues: raw.qkValues
                )
            } else {
                alignment = nil
            }

            emit(
                .transcription(
                    text: result.text,
                    language: language.tag(detected: result.detectedLanguage),
                    words: (extraOptions?.alignWords ?? true)
                        ? result.segments.flatMap { segment in
                            (segment.words ?? []).map {
                                MLXWord(
                                    text: $0.word, start: $0.start, end: $0.end,
                                    probability: $0.probability)
                            }
                        }
                        : [],
                    metrics: MLXTranscriptionMetrics(
                        audioSeconds: result.durationSeconds,
                        elapsedSeconds: result.elapsedSeconds,
                        generatedTokens: result.generationTokens,
                        noSpeechProbability: result.noSpeechProb,
                        averageLogProbability: result.avgLogprob,
                        compressionRatio: result.compressionRatio,
                        discardedHallucinationSegments: result.discardedHallucinationSegments,
                        peakMemoryBytes: max(0, result.peakMemoryBytes),
                        thermalBudget: budget
                    ),
                    segments: segments,
                    alignment: alignment
                ))
        case .generate(let prompt, let imageData, let maxTokens, let jsonSchema, let options):
            let userInput = try MLXServiceRuntime.makeGenerateUserInput(
                prompt: prompt, imageData: imageData, options: options)
            let parameters = try MLXServiceRuntime.makeGenerateParameters(
                maxTokens: maxTokens, options: options)
            let grammarOptions = try MLXServiceRuntime.makeGrammarGenerationOptions(
                jsonSchema: jsonSchema, options: options)
            guard
                case .language(let model) = try await load(
                    request.model, weightsFile: nil, kind: imageData.isEmpty ? .language : .vision)
            else { throw MLXServiceError.modelUnavailable }
            try await generate(
                model, userInput: userInput, parameters: parameters, maxTokens: maxTokens,
                jsonSchema: jsonSchema, grammarOptions: grammarOptions, emit: emit)
        case .embed(let text):
            guard !text.isEmpty, text.utf8.count <= MLXServiceLimits.maxEmbedBytes else {
                throw MLXServiceError.invalidRequest
            }
            guard
                case .embedding(let model) = try await load(
                    request.model, weightsFile: nil, kind: .embedding)
            else { throw MLXServiceError.modelUnavailable }
            let vector = await model.perform { context in
                let tokens = Array(
                    context.tokenizer.encode(text: text, addSpecialTokens: true)
                        .prefix(MLXServiceLimits.maxEmbedTokens))
                let input = MLXArray(tokens).expandedDimensions(axis: 0)
                let mask = MLXArray.ones(like: input)
                let output = context.model(
                    input, positionIds: nil, tokenTypeIds: nil, attentionMask: mask)
                return context.pooling(output, mask: mask, normalize: true, applyLayerNorm: true)
                    .asArray(Float.self)
            }
            try Task.checkCancellation()
            emit(.embedding(vector))
        case .detectSpeech(let audio):
            let pcm = try Self.analysisSamples(audio)
            guard
                case .vad(let model) = try await load(request.model, weightsFile: nil, kind: .vad)
            else {
                throw MLXServiceError.modelUnavailable
            }
            let rate = Double(MLXServiceLimits.sampleRate)
            let ranges = try model.getSpeechTimestamps(
                MLXArray(pcm), sampleRate: MLXServiceLimits.sampleRate)
            try Task.checkCancellation()
            emit(.speechRanges(ranges.map { Double($0.start) / rate ..< Double($0.end) / rate }))
        case .diarize(let audio, let options):
            guard options.chunkSeconds.map({ $0.isFinite && (0.5 ... 60).contains($0) }) ?? true,
                options.threshold.map({ $0.isFinite && (0 ... 1).contains($0) }) ?? true
            else { throw MLXServiceError.invalidRequest }
            let pcm = try Self.analysisSamples(audio)
            guard
                case .diarizer(let model) = try await load(
                    request.model, weightsFile: nil, kind: .diarizer)
            else {
                throw MLXServiceError.modelUnavailable
            }
            let turns = try await Self.diarize(pcm, options: options, with: model)
            try Task.checkCancellation()
            emit(.speakerTurns(turns))
        case .synthesize(let text, let voice, let language):
            guard !text.isEmpty, text.utf8.count <= MLXServiceLimits.maxSpeechTextBytes,
                voice.map(Self.isPlainField(maxBytes: MLXServiceLimits.maxVoiceBytes)) ?? true,
                language.map(Self.isPlainField(maxBytes: MLXServiceLimits.maxLanguageBytes)) ?? true
            else { throw MLXServiceError.invalidRequest }
            guard
                case .tts(let model) = try await load(request.model, weightsFile: nil, kind: .tts)
            else {
                throw MLXServiceError.modelUnavailable
            }
            // Await the synthesis itself so cancellation never overlaps another
            // model with still-running audio kernels from a detached stream producer.
            let (samples, rate) = try await model.read { model in
                let audio = try await model.generate(
                    text: text, voice: voice, refAudio: nil, refText: nil, language: language,
                    generationParameters: model.defaultGenerationParameters)
                return (audio.asArray(Float.self), model.sampleRate)
            }
            try Task.checkCancellation()
            // Non-finite samples would break every host's encoder; an overlong
            // render is a runaway decode, not speech.
            guard rate > 0, !samples.isEmpty,
                samples.count <= rate * MLXServiceLimits.maxSpeechOutputSeconds,
                samples.allSatisfy(\.isFinite)
            else { throw MLXServiceError.inferenceFailed }
            for start in stride(from: 0, to: samples.count, by: rate) {
                try Task.checkCancellation()
                emit(
                    .pcm(
                        samples: Array(samples[start ..< min(start + rate, samples.count)]),
                        sampleRate: rate))
            }
        }
    }

    private static func seconds(since started: ContinuousClock.Instant) -> Double {
        let components = (ContinuousClock.now - started).components
        return Double(components.seconds) + Double(components.attoseconds) * 1e-18
    }

    private static func validateWeightsFile(_ raw: String?) throws -> String? {
        guard let raw else { return nil }
        guard !raw.isEmpty,
            raw.utf8.count <= MLXServiceLimits.maxWeightsFileBytes,
            raw != ".",
            raw != "..",
            !raw.contains("/"),
            !raw.contains("\\"),
            !raw.contains("\0"),
            raw.hasSuffix(".safetensors")
        else {
            throw MLXServiceError.invalidRequest
        }
        return raw
    }

    private static func isWhisperModelDirectory(_ directory: URL) -> Bool {
        if let type = modelType(in: directory), type == "whisper" {
            return true
        }
        guard
            let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return false }
        return object["num_mel_bins"] != nil || object["n_mels"] != nil
    }

    private static func isPlainField(maxBytes: Int) -> (String) -> Bool {
        { value in
            !value.isEmpty && value.utf8.count <= maxBytes
                && value.unicodeScalars.allSatisfy { !CharacterSet.controlCharacters.contains($0) }
        }
    }

    /// Resolves analysis audio to 16 kHz mono samples within the analysis limits.
    private static func analysisSamples(_ source: MLXAudioSource) throws -> [Float] {
        let rate = MLXServiceLimits.sampleRate
        let samples: [Float]
        switch source {
        case .pcm16kMono(let pcm):
            guard pcm.count <= MLXServiceLimits.maxAnalysisPCMSeconds * rate else {
                throw MLXServiceError.invalidRequest
            }
            samples = pcm
        case .file(let path):
            let url = try localURL(path, maxBytes: MLXServiceLimits.maxAudioPathBytes)
            let file: AVAudioFile
            do { file = try AVAudioFile(forReading: url) } catch {
                throw MLXServiceError.invalidRequest
            }
            let sourceRate = file.processingFormat.sampleRate
            guard sourceRate > 0,
                Double(file.length) / sourceRate <= Double(MLXServiceLimits.maxAnalysisFileSeconds)
            else { throw MLXServiceError.invalidRequest }
            do {
                samples = try loadAudioArray(from: url, sampleRate: rate).1.asArray(Float.self)
            } catch {
                throw MLXServiceError.invalidRequest
            }
        }
        guard !samples.isEmpty, samples.allSatisfy(\.isFinite) else {
            throw MLXServiceError.invalidRequest
        }
        return samples
    }

    /// An absolute path without parent references or NUL, with symlinks resolved
    /// (Hub snapshots link into the blob store).
    private static func localURL(_ path: String, maxBytes: Int) throws -> URL {
        guard path.hasPrefix("/"), path.utf8.count <= maxBytes, !path.contains("\0"),
            !path.split(separator: "/").contains("..")
        else { throw MLXServiceError.invalidRequest }
        return URL(fileURLWithPath: path).resolvingSymlinksInPath()
    }

    private func validate(_ pcm: [Float]) throws {
        guard !pcm.isEmpty,
            pcm.count <= MLXServiceLimits.maxAudioSeconds * MLXServiceLimits.sampleRate,
            pcm.allSatisfy(\.isFinite)
        else { throw MLXServiceError.invalidRequest }
    }

    private static func diarize(
        _ pcm: [Float], options: MLXDiarizationOptions,
        with model: SerialAccessContainer<SortformerModel>
    ) async throws -> [MLXSpeakerTurn] {
        let rate = MLXServiceLimits.sampleRate
        let duration = Double(pcm.count) / Double(rate)
        let raw: [(speaker: Int, start: Double, end: Double)] = try await model.read { model in
            try Task.checkCancellation()
            // Centered STFT needs a full window of input, even for a short clip.
            let padding = max(0, model.config.processorConfig.nFft - pcm.count)
            let samples = padding > 0 ? pcm + [Float](repeating: 0, count: padding) : pcm
            var turns: [(speaker: Int, start: Double, end: Double)] = []
            let stream = model.generateStream(
                audio: MLXArray(samples), sampleRate: rate,
                chunkDuration: options.chunkSeconds ?? 5, threshold: options.threshold ?? 0.5)
            for try await chunk in stream {
                try Task.checkCancellation()
                turns.append(
                    contentsOf: chunk.segments.map {
                        (speaker: $0.speaker, start: Double($0.start), end: Double($0.end))
                    })
            }
            return turns
        }
        return MLXSpeakerTimeline.normalize(raw, duration: duration)
    }

    private func load(_ id: String, weightsFile: String?, kind: Kind) async throws -> Model {
        let requestedKey = ResidentKey(id: id, weightsFile: weightsFile, kind: kind)
        if let resident, resident.key == requestedKey { return resident.model }
        evict()
        let directory = try await modelDirectory(id, requiresTokenizer: kind == .whisper)
        if let weightsFile {
            try Self.probe(directory.appendingPathComponent(weightsFile))
        }
        try Task.checkCancellation()
        try configuration.memoryGate()
        let model: Model
        do {
            switch kind {
            case .whisper:
                model = .whisper(
                    try WhisperEngine(weightsDirectory: directory, weightsFile: weightsFile))
            case .language:
                model = .language(
                    try await LLMModelFactory.shared.loadContainer(
                        from: directory, using: #huggingFaceTokenizerLoader()))
            case .vision:
                model = .language(
                    try await VLMModelFactory.shared.loadContainer(
                        from: directory, using: #huggingFaceTokenizerLoader()))
            case .embedding:
                model = .embedding(
                    try await EmbedderModelFactory.shared.loadContainer(
                        from: directory, using: #huggingFaceTokenizerLoader()))
            case .vad:
                model = .vad(try SileroVAD.fromModelDirectory(directory))
            case .diarizer:
                let sortformer = try SortformerModel.fromModelDirectory(directory)
                guard sortformer.config.processorConfig.samplingRate == MLXServiceLimits.sampleRate
                else { throw MLXServiceError.modelUnavailable }
                model = .diarizer(SerialAccessContainer(sortformer))
            case .tts:
                model = .tts(SerialAccessContainer(try await loadSpeechModel(id, from: directory)))
            }
        } catch let error as MLXServiceError {
            throw error
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXServiceError.modelUnavailable
        }
        try Task.checkCancellation()
        resident = (requestedKey, model)
        return model
    }

    /// OmniVoice has no local-directory loader in `TTS.loadModel`, and its
    /// checkpoint name selects BF16 or row-wise INT8 storage, so it loads here
    /// with the requested id as that name. Every other family goes through
    /// `TTS.loadModel`, which reads the model type from the directory.
    private func loadSpeechModel(_ id: String, from directory: URL) async throws
        -> any SpeechGenerationModel
    {
        if Self.modelType(in: directory) == "omnivoice" {
            return try await OmniVoiceModel.fromModelDirectory(directory, checkpointName: id)
        }
        return try await TTS.loadModel(
            modelRepo: directory.path, modelType: nil, cache: configuration.hubCache)
    }

    private static func modelType(in directory: URL) -> String? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let type = object["model_type"] as? String
        else { return nil }
        return type.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private func generate(
        _ model: ModelContainer,
        userInput: sending UserInput,
        parameters: MLXLMCommon.GenerateParameters,
        maxTokens: Int,
        jsonSchema: String?,
        grammarOptions: MLXGrammarGenerationOptions?,
        emit: @Sendable (MLXEvent) -> Void
    ) async throws {
        let input = try await model.prepare(input: userInput)
        try Task.checkCancellation()
        if let jsonSchema {
            let tokenizer = await model.tokenizer
            let configuration = await model.configuration
            guard let eos = tokenizer.eosTokenId, let grammarEOS = Int32(exactly: eos) else {
                throw MLXServiceError.modelUnavailable
            }
            var stops = Set([eos])
            stops.formUnion(configuration.eosTokenIds)
            for token in configuration.extraEOSTokens {
                if let stop = tokenizer.convertTokenToId(token) { stops.insert(stop) }
            }
            let vocabulary = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
            let grammarTokenizer = try GrammarTokenizer(
                vocab: vocabulary.vocab, vocabType: vocabulary.vocabType,
                eosTokenId: grammarEOS, stopTokenIds: stops.sorted())
            let fastForward = grammarOptions?.fastForward ?? false
            let constraint = try GrammarConstraint(
                tokenizer: grammarTokenizer,
                jsonSchema: jsonSchema,
                anyWhitespace: false,
                fastForward: fastForward,
                hostTokenizer: fastForward ? tokenizer : nil,
                maxFastForwardTokens: grammarOptions?.maxFastForwardTokens)
            try await model.perform(nonSendable: input) { context, prepared in
                try Task.checkCancellation()
                defer { Stream.defaultStream.synchronize() }
                _ = try GuidedGenerationLoop.run(
                    input: prepared,
                    context: context,
                    constraint: constraint,
                    maxTokens: maxTokens,
                    vocabSize: grammarTokenizer.vocabSize,
                    kvBits: parameters.kvBits,
                    repetitionPenalty: parameters.repetitionPenalty,
                    repetitionContextSize: parameters.repetitionContextSize
                ) { chunk in
                    guard !Task.isCancelled else { return false }
                    emit(.text(chunk))
                    return true
                }
            }
            try Task.checkCancellation()
            return
        }
        let (stream, producer) = try await model.generateTask(input: input, parameters: parameters)
        try await withTaskCancellationHandler {
            for await event in stream {
                if Task.isCancelled { break }
                if case .chunk(let text) = event { emit(.text(text)) }
            }
            await producer.value
            try Task.checkCancellation()
        } onCancel: {
            producer.cancel()
        }
    }

    /// Resolves `id` to a model directory: an absolute local path as is, or a
    /// Hub repository from the cache, downloading only when allowed.
    private func modelDirectory(_ id: String, requiresTokenizer: Bool) async throws -> URL {
        if id.hasPrefix("/") {
            let directory = try Self.localURL(id, maxBytes: MLXServiceLimits.maxModelBytes)
            try Self.probe(directory.appendingPathComponent("config.json"))
            if requiresTokenizer {
                try Self.probe(directory.appendingPathComponent("tokenizer.json"))
            }
            let weights = try Self.weightFiles(in: directory)
            guard !weights.isEmpty else { throw MLXServiceError.modelUnavailable }
            for file in weights { try Self.probe(file) }
            return directory
        }
        guard let repo = Repo.ID(rawValue: id) else { throw MLXServiceError.invalidRequest }
        let cache = configuration.hubCache
        let cached = cache.cachedFilePath(
            repo: repo, kind: .model, revision: "main", filename: "config.json")
        if let cached {
            try Self.probe(cached)
            let directory = cached.deletingLastPathComponent()
            let weights = try Self.weightFiles(in: directory)
            let hasTokenizer = FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("tokenizer.json").path)
            if !weights.isEmpty, !requiresTokenizer || hasTokenizer {
                for file in weights { try Self.probe(file) }
                return directory
            }
        }
        guard configuration.allowsDownloads else { throw MLXServiceError.modelUnavailable }
        let hub = HubClient(cache: cache)
        let snapshot: URL
        do {
            snapshot = try await hub.downloadSnapshot(
                of: repo,
                matching: ["*.json", "*.txt", "*.model"]
                    + Self.weightExtensions.sorted().map { "*.\($0)" })
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw MLXServiceError.modelUnavailable
        }
        try Self.probe(snapshot.appendingPathComponent("config.json"))
        if requiresTokenizer { try Self.probe(snapshot.appendingPathComponent("tokenizer.json")) }
        return snapshot
    }

    private static func weightFiles(in directory: URL) throws -> [URL] {
        guard
            let files = try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)
        else { throw MLXServiceError.modelUnavailable }
        return files.filter { weightExtensions.contains($0.pathExtension) }
    }

    /// Reads one byte, so an evicted iCloud or not-yet-materialized file fails here
    /// instead of deep inside a model loader.
    private static func probe(_ file: URL) throws {
        guard let handle = try? FileHandle(forReadingFrom: file) else {
            throw MLXServiceError.modelUnavailable
        }
        defer { try? handle.close() }
        guard (try? handle.read(upToCount: 1))??.count == 1 else {
            throw MLXServiceError.modelUnavailable
        }
    }
}
