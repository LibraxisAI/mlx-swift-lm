// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Dispatch
import Foundation
import MLX

#if canImport(Darwin)
    import Darwin
#endif

/// Host-survival memory guard for `mlx-server`.
///
/// Enforces bounded MLX allocator limits at startup and continuously monitors
/// Darwin kernel VM pressure (`kern.memorystatus_vm_pressure_level`),
/// VM compressor segment saturation (`vm.compressor.segment.total / limit`),
/// and own Metal footprint (`Memory.activeMemory + Memory.cacheMemory`) on a
/// dedicated background GCD queue independent of Swift's cooperative pool.
///
/// Under `warn`, prefix and Metal buffer caches are purged immediately.
/// Under `critical`, the process purges caches and self-exits with `EX_TEMPFAIL`
/// (75) BEFORE macOS exhausts VM compressor segments or freezes WindowServer.
public final class MLXServerMemoryGuard: @unchecked Sendable {
    public static let exitTempFail: Int32 = 75
    private static let gib: Int = 1 << 30

    public struct Config: Sendable, Equatable {
        public let hostBytes: Int
        public let cacheLimitBytes: Int
        public let memoryLimitBytes: Int
        public let footprintCeilingBytes: Int
        public let warnCompressorRatio: Double
        public let criticalCompressorRatio: Double
        public let checkIntervalSeconds: TimeInterval

        public init(
            hostBytes: Int,
            cacheLimitBytes: Int,
            memoryLimitBytes: Int,
            footprintCeilingBytes: Int,
            warnCompressorRatio: Double = 0.50,
            criticalCompressorRatio: Double = 0.75,
            checkIntervalSeconds: TimeInterval = 2.0
        ) {
            self.hostBytes = hostBytes
            self.cacheLimitBytes = cacheLimitBytes
            self.memoryLimitBytes = memoryLimitBytes
            self.footprintCeilingBytes = footprintCeilingBytes
            self.warnCompressorRatio = warnCompressorRatio
            self.criticalCompressorRatio = criticalCompressorRatio
            self.checkIntervalSeconds = checkIntervalSeconds
        }
    }

    public struct Snapshot: Sendable, Equatable {
        public let metalBytes: Int
        public let vmPressureLevel: Int?
        public let compressorSegmentTotal: Int?
        public let compressorSegmentLimit: Int?

        public init(
            metalBytes: Int,
            vmPressureLevel: Int?,
            compressorSegmentTotal: Int?,
            compressorSegmentLimit: Int?
        ) {
            self.metalBytes = metalBytes
            self.vmPressureLevel = vmPressureLevel
            self.compressorSegmentTotal = compressorSegmentTotal
            self.compressorSegmentLimit = compressorSegmentLimit
        }

        public var compressorSegmentRatio: Double? {
            guard let total = compressorSegmentTotal, let limit = compressorSegmentLimit, limit > 0
            else { return nil }
            return Double(total) / Double(limit)
        }
    }

    public enum Verdict: Sendable, Equatable {
        case ok
        case warn(String)
        case critical(String)
    }

    private let queue = DispatchQueue(
        label: "ai.libraxis.mlx-server.memory-guard", qos: .userInitiated)
    private let config: Config
    private let onWarn: @Sendable (String) -> Void
    private let onCritical: @Sendable (String) -> Void
    private var timer: DispatchSourceTimer?
    #if canImport(Darwin)
        private var pressureSource: DispatchSourceMemoryPressure?
    #endif
    private var stopped = false

    public static func hostPhysicalMemoryBytes() -> Int {
        Int(ProcessInfo.processInfo.physicalMemory)
    }

    public static func resolveConfig(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hostBytes: Int = hostPhysicalMemoryBytes()
    ) -> Config {
        let defaultCache = min(2 * gib, max(512 << 20, hostBytes / 64))
        let defaultMemory = min(64 * gib, max(8 * gib, hostBytes / 5))
        let defaultCeiling = min(64 * gib, max(8 * gib, hostBytes / 5))

        func envBytes(_ key: String, defaultValue: Int) -> Int {
            guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty,
                let gb = Double(raw),
                gb >= 0
            else {
                return defaultValue
            }
            return Int(gb * Double(gib))
        }

        return Config(
            hostBytes: hostBytes,
            cacheLimitBytes: envBytes("MLX_SERVER_CACHE_LIMIT_GB", defaultValue: defaultCache),
            memoryLimitBytes: envBytes("MLX_SERVER_MEMORY_LIMIT_GB", defaultValue: defaultMemory),
            footprintCeilingBytes: envBytes(
                "MLX_SERVER_MAX_FOOTPRINT_GB", defaultValue: defaultCeiling)
        )
    }

    @discardableResult
    public static func applyAllocatorLimits(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hostBytes: Int = hostPhysicalMemoryBytes()
    ) -> Config {
        let config = resolveConfig(environment: environment, hostBytes: hostBytes)
        if config.cacheLimitBytes > 0 {
            MLX.Memory.cacheLimit = config.cacheLimitBytes
        }
        if config.memoryLimitBytes > 0 {
            MLX.Memory.memoryLimit = config.memoryLimitBytes
        }
        let msg =
            "mlx-server: memory_guard limits cacheLimitMB=\(config.cacheLimitBytes / (1 << 20)) "
            + "memoryLimitMB=\(config.memoryLimitBytes / (1 << 20)) "
            + "footprintCeilingMB=\(config.footprintCeilingBytes / (1 << 20)).\n"
        FileHandle.standardError.write(Data(msg.utf8))
        return config
    }

    public static func classify(snapshot: Snapshot, config: Config) -> Verdict {
        if let pressure = snapshot.vmPressureLevel, pressure >= 4 {
            return .critical("kern.memorystatus_vm_pressure_level=\(pressure)")
        }
        if let ratio = snapshot.compressorSegmentRatio, ratio >= config.criticalCompressorRatio {
            let pct = Int((ratio * 100).rounded())
            return .critical("vm.compressor.segment ratio=\(pct)%")
        }
        if config.footprintCeilingBytes > 0, snapshot.metalBytes > config.footprintCeilingBytes {
            let usedMB = snapshot.metalBytes / (1 << 20)
            let capMB = config.footprintCeilingBytes / (1 << 20)
            return .critical("metal_footprint=\(usedMB)MB > ceiling=\(capMB)MB")
        }
        if let pressure = snapshot.vmPressureLevel, pressure >= 2 {
            return .warn("kern.memorystatus_vm_pressure_level=\(pressure)")
        }
        if let ratio = snapshot.compressorSegmentRatio, ratio >= config.warnCompressorRatio {
            let pct = Int((ratio * 100).rounded())
            return .warn("vm.compressor.segment ratio=\(pct)%")
        }
        return .ok
    }

    public static func readSysctlInt(_ name: String) -> Int? {
        #if canImport(Darwin)
            var value64: Int64 = 0
            var size = MemoryLayout<Int64>.size
            let status = name.withCString { cName in
                sysctlbyname(cName, &value64, &size, nil, 0)
            }
            guard status == 0 else { return nil }
            if size == MemoryLayout<Int32>.size {
                let value32 = Int32(truncatingIfNeeded: value64)
                return Int(value32)
            }
            return Int(value64)
        #else
            return nil
        #endif
    }

    public static func sampleSnapshot() -> Snapshot {
        Snapshot(
            metalBytes: MLX.Memory.activeMemory + MLX.Memory.cacheMemory,
            vmPressureLevel: readSysctlInt("kern.memorystatus_vm_pressure_level"),
            compressorSegmentTotal: readSysctlInt("vm.compressor.segment.total"),
            compressorSegmentLimit: readSysctlInt("vm.compressor.segment.limit")
        )
    }

    public init(
        config: Config,
        onWarn: @escaping @Sendable (String) -> Void,
        onCritical: @escaping @Sendable (String) -> Void = MLXServerMemoryGuard.defaultCriticalExit
    ) {
        self.config = config
        self.onWarn = onWarn
        self.onCritical = onCritical
    }

    public static let defaultCriticalExit: @Sendable (String) -> Void = { reason in
        let msg =
            "mlx-server: memory_guard CRITICAL (\(reason)) — purging Metal cache and exiting \(exitTempFail) to protect host.\n"
        FileHandle.standardError.write(Data(msg.utf8))
        MLX.Memory.clearCache()
        #if canImport(Darwin)
            Darwin._exit(exitTempFail)
        #else
            Foundation.exit(exitTempFail)
        #endif
    }

    public func start() {
        queue.sync {
            guard !stopped else { return }
            #if canImport(Darwin)
                let source = DispatchSource.makeMemoryPressureSource(
                    eventMask: [.warning, .critical], queue: queue)
                source.setEventHandler { [weak self] in
                    guard let self, !self.stopped else { return }
                    let event = source.data
                    if event.contains(.critical) {
                        self.onWarn("dispatch_memory_pressure=critical")
                        self.onCritical("dispatch_memory_pressure=critical")
                    } else if event.contains(.warning) {
                        self.onWarn("dispatch_memory_pressure=warning")
                    }
                }
                source.resume()
                self.pressureSource = source
            #endif

            let timer = DispatchSource.makeTimerSource(queue: queue)
            let intervalMs = max(500, Int(config.checkIntervalSeconds * 1000))
            timer.schedule(
                deadline: .now() + .milliseconds(intervalMs),
                repeating: .milliseconds(intervalMs)
            )
            timer.setEventHandler { [weak self] in
                guard let self, !self.stopped else { return }
                let snap = Self.sampleSnapshot()
                switch Self.classify(snapshot: snap, config: self.config) {
                case .ok:
                    break
                case .warn(let reason):
                    self.onWarn(reason)
                case .critical(let reason):
                    self.onWarn(reason)
                    self.onCritical(reason)
                }
            }
            timer.resume()
            self.timer = timer
        }
    }

    public func stop() {
        queue.sync {
            stopped = true
            timer?.cancel()
            timer = nil
            #if canImport(Darwin)
                pressureSource?.cancel()
                pressureSource = nil
            #endif
        }
    }
}
