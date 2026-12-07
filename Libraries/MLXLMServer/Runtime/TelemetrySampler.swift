// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX

/// Result of one health evaluation. `reason` is a fixed code, never request content.
public struct MLXServerHealthReport: Sendable, Equatable {
    public var status: MLXServerHealthStatus
    public var reason: String?

    public init(status: MLXServerHealthStatus, reason: String? = nil) {
        self.status = status
        self.reason = reason
    }
}

/// Builds `mlx.telemetry.v1` snapshots and health verdicts on HTTP tasks.
/// It reads engine and guard state under their own locks and never syncs the GPU.
public final class MLXServerTelemetrySampler: Sendable {
    public static let defaultStallThresholdSeconds: Double = 120
    public static let intervalRangeMs = 250 ... 5000
    public static let defaultIntervalMs = 500

    public let servedModel: String
    public let modelAliases: [String]
    /// 0 disables the stalled-step check.
    public let stallThresholdNanos: UInt64
    private let provider: (any MLXServerTelemetryProviding)?
    private let memoryGuard: MLXServerMemoryGuard?
    private let uptimeNanos: @Sendable () -> UInt64
    private let unixMillis: @Sendable () -> Int64
    private let mlxMemory: @Sendable () -> (active: Int, cache: Int, peak: Int)
    private let kernelSample: @Sendable () -> MLXServerMemoryGuard.Snapshot

    public init(
        servedModel: String,
        modelAliases: [String] = [],
        provider: (any MLXServerTelemetryProviding)?,
        memoryGuard: MLXServerMemoryGuard?,
        stallThresholdSeconds: Double = MLXServerTelemetrySampler.defaultStallThresholdSeconds,
        uptimeNanos: @escaping @Sendable () -> UInt64 = { DispatchTime.now().uptimeNanoseconds },
        unixMillis: @escaping @Sendable () -> Int64 = {
            Int64((Date().timeIntervalSince1970 * 1000).rounded())
        },
        mlxMemory: @escaping @Sendable () -> (active: Int, cache: Int, peak: Int) = {
            (MLX.Memory.activeMemory, MLX.Memory.cacheMemory, MLX.Memory.peakMemory)
        },
        kernelSample: @escaping @Sendable () -> MLXServerMemoryGuard.Snapshot = {
            MLXServerMemoryGuard.sampleKernelSnapshot()
        }
    ) {
        self.servedModel = servedModel
        self.modelAliases = modelAliases
        self.provider = provider
        self.memoryGuard = memoryGuard
        let seconds = stallThresholdSeconds.isFinite ? max(0, stallThresholdSeconds) : 0
        self.stallThresholdNanos = UInt64(seconds * 1e9)
        self.uptimeNanos = uptimeNanos
        self.unixMillis = unixMillis
        self.mlxMemory = mlxMemory
        self.kernelSample = kernelSample
    }

    /// `MLX_SERVER_STALL_WATCHDOG_SECONDS` (or `MLX_SERVER_STEP_WATCHDOG_SECONDS`);
    /// 0 disables, invalid values keep the default.
    public static func stallThresholdSeconds(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        let rawValue =
            environment["MLX_SERVER_STALL_WATCHDOG_SECONDS"]
            ?? environment["MLX_SERVER_STEP_WATCHDOG_SECONDS"]
        guard let raw = rawValue?.trimmingCharacters(in: .whitespacesAndNewlines),
            let value = Double(raw), value.isFinite, value >= 0
        else { return defaultStallThresholdSeconds }
        return value
    }

    /// Clamps `interval_ms` to 250...5000; missing or non-numeric uses 500.
    public static func intervalMs(fromQuery raw: String?) -> Int {
        guard let raw, let value = Int(raw.trimmingCharacters(in: .whitespaces)) else {
            return defaultIntervalMs
        }
        return min(max(value, intervalRangeMs.lowerBound), intervalRangeMs.upperBound)
    }

    /// Lock reads only. Safe while a step is wedged on the GPU.
    public func health() -> MLXServerHealthReport {
        let probe = provider?.telemetryHealthProbe() ?? MLXServerEngineHealthProbe()
        let verdict = memoryGuard?.lastObservation.verdict ?? .ok
        if !probe.isHealthy {
            return .init(status: .unhealthy, reason: "engine_step_timeout")
        }
        if case .critical = verdict {
            return .init(status: .unhealthy, reason: "memory_critical")
        }
        if isStalled(probe) {
            return .init(status: .unhealthy, reason: "step_progress_stalled")
        }
        if case .warn = verdict {
            return .init(status: .degraded, reason: "memory_warn")
        }
        return .init(status: .ok)
    }

    func isStalled(_ probe: MLXServerEngineHealthProbe) -> Bool {
        guard stallThresholdNanos > 0, probe.activeRequests > 0,
            probe.lastStepProgressUptimeNanos > 0
        else { return false }
        let now = uptimeNanos()
        return now > probe.lastStepProgressUptimeNanos
            && now - probe.lastStepProgressUptimeNanos > stallThresholdNanos
    }

    public func snapshot() -> MLXTelemetryV1 {
        let report = health()
        let engine = provider?.engineTelemetry() ?? MLXServerEngineTelemetry()
        let kernel = kernelSample()
        let observation = memoryGuard?.lastObservation
        let config = memoryGuard?.configuration
        let memory = mlxMemory()
        return MLXTelemetryV1(
            timestampUnixMs: unixMillis(),
            servedModel: servedModel,
            modelAliases: modelAliases,
            status: report.status,
            stepTimings: engine.stepTimings,
            mtp: engine.mtp,
            kvCache: engine.kvCache,
            prefixCache: engine.prefixCache,
            memoryGuard: .init(
                verdict: observation?.verdict.wireName ?? "ok",
                activeBytes: memory.active,
                cacheBytes: memory.cache,
                peakBytes: memory.peak,
                physFootprintBytes: kernel.physFootprintBytes ?? 0,
                limitBytes: config?.memoryLimitBytes ?? 0,
                wiredLimitBytes: config?.wiredLimitBytes ?? 0,
                vmPressureLevel: kernel.vmPressureLevel ?? 0,
                compressorRatio: kernel.compressorSegmentRatio ?? 0,
                warnCount: observation?.warnCount ?? 0,
                criticalCount: observation?.criticalCount ?? 0),
            qwen4Witness: engine.qwen4Witness)
    }

    /// SSE frames every `intervalMs` until the consumer goes away.
    public func frames(intervalMs: Int) -> AsyncThrowingStream<String, Error> {
        let interval = UInt64(
            min(max(intervalMs, Self.intervalRangeMs.lowerBound), Self.intervalRangeMs.upperBound))
        return AsyncThrowingStream { continuation in
            let task = Task { [self] in
                while !Task.isCancelled {
                    do {
                        continuation.yield(try snapshot().sseFrame())
                    } catch {
                        continuation.finish(throwing: error)
                        return
                    }
                    do {
                        try await Task.sleep(nanoseconds: interval * 1_000_000)
                    } catch {
                        break
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
