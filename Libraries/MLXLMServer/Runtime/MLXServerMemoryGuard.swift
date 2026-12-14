// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Dispatch
import Foundation
import MLX
import MLXLMCommon

#if canImport(Darwin)
    import Darwin
#endif

/// Host-survival memory guard for `mlx-server`.
///
/// Enforces bounded MLX allocator limits at startup and continuously monitors
/// Darwin kernel VM pressure (`kern.memorystatus_vm_pressure_level`),
/// VM compressor segment saturation (`vm.compressor.segment.total / limit`),
/// and process physical footprint (`proc_pid_rusage` `ri_phys_footprint`, plus
/// MLX Metal memory as a secondary signal) on a dedicated background GCD queue
/// independent of Swift's cooperative thread pool.
///
/// **Lock-free critical path invariant:**
/// During an active Metal eval, MLX's internal allocator mutex may be held by
/// the inference thread. Sampling `proc_pid_rusage` and `sysctlbyname` uses
/// pure Darwin kernel syscalls (zero MLX or Swift actor locks), and under
/// `.critical` the guard writes directly to `STDERR_FILENO` via POSIX `write`
/// and invokes `Darwin._exit(75)` (`EX_TEMPFAIL`) immediately WITHOUT calling
/// `MLX.Memory.clearCache()` or acquiring any engine lock. The kernel reclaims
/// all GPU/wired buffers immediately upon process termination.
public final class MLXServerMemoryGuard: @unchecked Sendable {
    public static let exitTempFail: Int32 = 75
    private static let gib: Int = 1 << 30

    public struct Config: Sendable, Equatable {
        public let hostBytes: Int
        public let cacheLimitBytes: Int
        public let memoryLimitBytes: Int
        public let wiredLimitBytes: Int
        public let footprintCeilingBytes: Int
        public let warnFootprintRatio: Double
        public let warnCompressorRatio: Double
        public let criticalCompressorRatio: Double
        public let checkIntervalSeconds: TimeInterval
        public let warnCooldownSeconds: TimeInterval

        public init(
            hostBytes: Int,
            cacheLimitBytes: Int,
            memoryLimitBytes: Int,
            footprintCeilingBytes: Int,
            wiredLimitBytes: Int = 0,
            warnFootprintRatio: Double = 0.75,
            warnCompressorRatio: Double = 0.50,
            criticalCompressorRatio: Double = 0.75,
            checkIntervalSeconds: TimeInterval = 2.0,
            warnCooldownSeconds: TimeInterval = 60.0
        ) {
            self.hostBytes = hostBytes
            self.cacheLimitBytes = cacheLimitBytes
            self.memoryLimitBytes = memoryLimitBytes
            self.wiredLimitBytes = max(0, wiredLimitBytes)
            self.footprintCeilingBytes = footprintCeilingBytes
            self.warnFootprintRatio = warnFootprintRatio
            self.warnCompressorRatio = warnCompressorRatio
            self.criticalCompressorRatio = criticalCompressorRatio
            self.checkIntervalSeconds = checkIntervalSeconds
            self.warnCooldownSeconds = max(0, warnCooldownSeconds)
        }
    }

    public struct Snapshot: Sendable, Equatable {
        public let metalBytes: Int
        public let physFootprintBytes: Int?
        public let vmPressureLevel: Int?
        public let compressorSegmentTotal: Int?
        public let compressorSegmentLimit: Int?
        public let hostAvailableBytes: Int?
        public let hostTotalBytes: Int?

        public init(
            metalBytes: Int,
            physFootprintBytes: Int? = nil,
            vmPressureLevel: Int?,
            compressorSegmentTotal: Int?,
            compressorSegmentLimit: Int?,
            hostAvailableBytes: Int? = nil,
            hostTotalBytes: Int? = nil
        ) {
            self.metalBytes = metalBytes
            self.physFootprintBytes = physFootprintBytes
            self.vmPressureLevel = vmPressureLevel
            self.compressorSegmentTotal = compressorSegmentTotal
            self.compressorSegmentLimit = compressorSegmentLimit
            self.hostAvailableBytes = hostAvailableBytes
            self.hostTotalBytes = hostTotalBytes
        }

        public var effectiveFootprintBytes: Int {
            max(metalBytes, physFootprintBytes ?? 0)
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

        /// `mlx.telemetry.v1` spelling.
        public var wireName: String {
            switch self {
            case .ok: return "ok"
            case .warn: return "warn"
            case .critical: return "critical"
            }
        }
    }

    /// Latest guard verdict for `/health` and telemetry. `warnCount` counts
    /// fired (not throttled) warn purges; `criticalCount` counts critical verdicts.
    public struct Observation: Sendable, Equatable {
        public var verdict: Verdict
        public var snapshot: Snapshot?
        public var warnCount: Int
        public var criticalCount: Int
        public var observedUptimeNanos: UInt64

        public init(
            verdict: Verdict = .ok, snapshot: Snapshot? = nil, warnCount: Int = 0,
            criticalCount: Int = 0, observedUptimeNanos: UInt64 = 0
        ) {
            self.verdict = verdict
            self.snapshot = snapshot
            self.warnCount = warnCount
            self.criticalCount = criticalCount
            self.observedUptimeNanos = observedUptimeNanos
        }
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
    private var lastWarnUptime: TimeInterval = -.infinity
    // Guard-owned lock; never an engine or MLX lock.
    private let observationLock = NSLock()
    private var observation = Observation()

    public var configuration: Config { config }

    public var lastObservation: Observation {
        observationLock.withLock { observation }
    }

    public static func hostPhysicalMemoryBytes() -> Int {
        Int(ProcessInfo.processInfo.physicalMemory)
    }

    public static func resolveConfig(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hostBytes: Int = hostPhysicalMemoryBytes()
    ) -> Config {
        let defaultCache = min(2 * gib, max(512 << 20, hostBytes / 64))
        let defaultMemory = min(48 * gib, max(8 * gib, hostBytes / 8))
        let defaultCeiling = min(48 * gib, max(8 * gib, hostBytes / 8))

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

        func envRatio(_ key: String, defaultValue: Double) -> Double {
            guard let raw = environment[key]?.trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty,
                let ratio = Double(raw),
                ratio > 0, ratio <= 1.0
            else {
                return defaultValue
            }
            return ratio
        }

        // On 512 GiB Apple Silicon workstations, macOS routinely parks 48-55% of
        // inactive compressed segments even with >300 GiB free RAM and vm_pressure=1.
        // Default runtime warn/critical thresholds to 70% / 85% so steady-state 50%
        // compressor occupancy never thrashes Metal buffer & prefix caches.
        return Config(
            hostBytes: hostBytes,
            cacheLimitBytes: envBytes("MLX_SERVER_CACHE_LIMIT_GB", defaultValue: defaultCache),
            memoryLimitBytes: envBytes("MLX_SERVER_MEMORY_LIMIT_GB", defaultValue: defaultMemory),
            footprintCeilingBytes: envBytes(
                "MLX_SERVER_MAX_FOOTPRINT_GB", defaultValue: defaultCeiling),
            wiredLimitBytes: envBytes("MLX_SERVER_WIRED_LIMIT_GB", defaultValue: 0),
            warnCompressorRatio: envRatio("MLX_SERVER_WARN_COMPRESSOR_RATIO", defaultValue: 0.70),
            criticalCompressorRatio: envRatio(
                "MLX_SERVER_CRITICAL_COMPRESSOR_RATIO", defaultValue: 0.85)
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
            + "wiredLimitMB=\(config.wiredLimitBytes / (1 << 20)) "
            + "footprintCeilingMB=\(config.footprintCeilingBytes / (1 << 20)).\n"
        writeStderrLockFree(msg)
        return config
    }

    /// Acquires a process-scoped `WiredMemoryTicket` when `MLX_SERVER_WIRED_LIMIT_GB`
    /// is configured (> 0). Without an active wired limit, MLX defaults `wired_limit`
    /// to 0 and macOS Metal wires/unwires large model buffers on every command buffer
    /// submission, collapsing decode throughput on >32 GiB checkpoints.
    public static func startWiredMemoryTicket(config: Config) async -> WiredMemoryTicket? {
        guard config.wiredLimitBytes > 0 else { return nil }
        let clamped: Int
        if let maxRecommended = GPU.maxRecommendedWorkingSetBytes(), maxRecommended > 0 {
            clamped = min(config.wiredLimitBytes, maxRecommended)
        } else {
            clamped = config.wiredLimitBytes
        }
        let policy = WiredFixedPolicy(limit: clamped)
        let ticket = WiredMemoryTicket(
            size: clamped,
            policy: policy,
            manager: .shared,
            kind: .active
        )
        let applied = await ticket.start()
        let msg =
            "mlx-server: memory_guard wired_limit active requestedMB=\(config.wiredLimitBytes / (1 << 20)) "
            + "appliedMB=\(applied / (1 << 20)).\n"
        writeStderrLockFree(msg)
        return ticket
    }

    /// Low-headroom floor for host available RAM (`min(32 GiB, hostBytes / 8)`).
    /// When `hostBytes <= 0` (unknown), falls back to `32 GiB`.
    public static func lowAvailableMemoryFloorBytes(hostBytes: Int) -> Int {
        guard hostBytes > 0 else { return 32 * gib }
        return min(32 * gib, hostBytes / 8)
    }

    /// Gates `vm.compressor.segment` `.warn`/`.critical` escalation on real
    /// memory pressure. On large Apple Silicon hosts (e.g. 512 GiB), macOS
    /// routinely parks 70%+ of compressor segment slots with >300 GiB free RAM
    /// and `kern.memorystatus_vm_pressure_level == 1` (NORMAL).
    ///
    /// Escalate on compressor segment ratio ONLY when:
    /// - `vmPressureLevel >= 2` (kernel warning/urgent/critical pressure), OR
    /// - `hostAvailableBytes <= lowAvailableMemoryFloorBytes` (genuine low host RAM), OR
    /// - `vmPressureLevel == nil && hostAvailableBytes == nil` (conservative fallback
    ///   when neither signal could be sampled).
    public static func allowsCompressorEscalation(snapshot: Snapshot, config: Config) -> Bool {
        if let pressure = snapshot.vmPressureLevel, pressure >= 2 {
            return true
        }
        let totalHostBytes = snapshot.hostTotalBytes ?? config.hostBytes
        let lowFloor = lowAvailableMemoryFloorBytes(hostBytes: totalHostBytes)
        if let available = snapshot.hostAvailableBytes, available <= lowFloor {
            return true
        }
        return snapshot.vmPressureLevel == nil && snapshot.hostAvailableBytes == nil
    }

    public static func classify(snapshot: Snapshot, config: Config) -> Verdict {
        let compressorConfirmed = allowsCompressorEscalation(snapshot: snapshot, config: config)
        if let pressure = snapshot.vmPressureLevel, pressure >= 4 {
            return .critical("kern.memorystatus_vm_pressure_level=\(pressure)")
        }
        if compressorConfirmed, let ratio = snapshot.compressorSegmentRatio,
            ratio >= config.criticalCompressorRatio
        {
            let pct = Int((ratio * 100).rounded())
            return .critical("vm.compressor.segment ratio=\(pct)%")
        }
        let footprint = snapshot.effectiveFootprintBytes
        if config.footprintCeilingBytes > 0, footprint > config.footprintCeilingBytes {
            let usedMB = footprint / (1 << 20)
            let capMB = config.footprintCeilingBytes / (1 << 20)
            let source =
                (snapshot.physFootprintBytes ?? 0) >= snapshot.metalBytes
                ? "phys_footprint" : "metal_footprint"
            return .critical("\(source)=\(usedMB)MB > ceiling=\(capMB)MB")
        }
        if let pressure = snapshot.vmPressureLevel, pressure >= 2 {
            return .warn("kern.memorystatus_vm_pressure_level=\(pressure)")
        }
        if compressorConfirmed, let ratio = snapshot.compressorSegmentRatio,
            ratio >= config.warnCompressorRatio
        {
            let pct = Int((ratio * 100).rounded())
            return .warn("vm.compressor.segment ratio=\(pct)%")
        }
        if config.footprintCeilingBytes > 0, config.warnFootprintRatio > 0 {
            let warnBytes = Int(Double(config.footprintCeilingBytes) * config.warnFootprintRatio)
            if warnBytes > 0, footprint >= warnBytes {
                let usedMB = footprint / (1 << 20)
                let warnMB = warnBytes / (1 << 20)
                let source =
                    (snapshot.physFootprintBytes ?? 0) >= snapshot.metalBytes
                    ? "phys_footprint" : "metal_footprint"
                return .warn("\(source)=\(usedMB)MB >= warn=\(warnMB)MB")
            }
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

    /// True Darwin process physical footprint (`ri_phys_footprint`), including
    /// wired Metal buffers and compressed pages. Pure kernel syscall — never
    /// touches MLX allocator locks.
    public static func readProcessFootprintBytes() -> Int? {
        #if canImport(Darwin)
            var info = rusage_info_v4()
            let status: Int32 = withUnsafeMutablePointer(to: &info) { ptr in
                ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rusagePtr in
                    proc_pid_rusage(getpid(), RUSAGE_INFO_V4, rusagePtr)
                }
            }
            guard status == 0 else { return nil }
            return Int(info.ri_phys_footprint)
        #else
            return nil
        #endif
    }

    /// Host available memory in bytes via Darwin `host_statistics64`
    /// (`(free_count + inactive_count + purgeable_count) * page_size`).
    /// Pure Mach kernel syscall — never touches MLX allocator locks.
    public static func readHostAvailableBytes() -> Int? {
        #if canImport(Darwin)
            var stats = vm_statistics64_data_t()
            var count = mach_msg_type_number_t(
                MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
            let host = mach_host_self()
            defer { mach_port_deallocate(mach_task_self_, host) }
            let status = withUnsafeMutablePointer(to: &stats) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                    host_statistics64(host, HOST_VM_INFO64, intPtr, &count)
                }
            }
            guard status == KERN_SUCCESS else { return nil }
            var pageSize: vm_size_t = 0
            let pageStatus = host_page_size(host, &pageSize)
            let bytesPerPage = pageStatus == KERN_SUCCESS ? Int(pageSize) : Int(getpagesize())
            guard bytesPerPage > 0 else { return nil }
            let availablePages =
                UInt64(stats.free_count)
                + UInt64(stats.inactive_count)
                + UInt64(stats.purgeable_count)
            let (bytes, overflow) = availablePages.multipliedReportingOverflow(
                by: UInt64(bytesPerPage))
            guard !overflow, bytes <= UInt64(Int.max) else { return nil }
            return Int(bytes)
        #else
            return nil
        #endif
    }

    /// Lock-free kernel-only sample (no MLX mutexes, safe even if a Metal eval
    /// is wedged inside the allocator).
    public static func sampleKernelSnapshot() -> Snapshot {
        Snapshot(
            metalBytes: 0,
            physFootprintBytes: readProcessFootprintBytes(),
            vmPressureLevel: readSysctlInt("kern.memorystatus_vm_pressure_level"),
            compressorSegmentTotal: readSysctlInt("vm.compressor.segment.total"),
            compressorSegmentLimit: readSysctlInt("vm.compressor.segment.limit"),
            hostAvailableBytes: readHostAvailableBytes(),
            hostTotalBytes: readSysctlInt("hw.memsize")
        )
    }

    public static func sampleSnapshot() -> Snapshot {
        Snapshot(
            metalBytes: MLX.Memory.activeMemory + MLX.Memory.cacheMemory,
            physFootprintBytes: readProcessFootprintBytes(),
            vmPressureLevel: readSysctlInt("kern.memorystatus_vm_pressure_level"),
            compressorSegmentTotal: readSysctlInt("vm.compressor.segment.total"),
            compressorSegmentLimit: readSysctlInt("vm.compressor.segment.limit"),
            hostAvailableBytes: readHostAvailableBytes(),
            hostTotalBytes: readSysctlInt("hw.memsize")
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

    private static func writeStderrLockFree(_ message: String) {
        #if canImport(Darwin)
            message.withCString { cStr in
                let length = strlen(cStr)
                _ = Darwin.write(STDERR_FILENO, cStr, length)
            }
        #else
            FileHandle.standardError.write(Data(message.utf8))
        #endif
    }

    /// Lock-free immediate process termination. Never calls MLX.Memory.clearCache()
    /// or acquires Swift/engine locks — MLX may hold its global allocator mutex
    /// during an active Metal forward pass, which would deadlock a cache purge.
    public static let defaultCriticalExit: @Sendable (String) -> Void = { reason in
        let msg =
            "mlx-server: memory_guard CRITICAL (\(reason)) — immediate _exit(\(exitTempFail)) to protect host.\n"
        writeStderrLockFree(msg)
        #if canImport(Darwin)
            Darwin._exit(exitTempFail)
        #else
            Foundation.exit(exitTempFail)
        #endif
    }

    private func emitThrottledWarn(_ reason: String) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastWarnUptime >= config.warnCooldownSeconds else { return }
        lastWarnUptime = now
        observationLock.withLock { observation.warnCount += 1 }
        onWarn(reason)
    }

    private func record(_ verdict: Verdict, snapshot: Snapshot?) {
        observationLock.withLock { store(verdict, snapshot: snapshot) }
    }

    /// Critical path: never waits. A busy lock skips the record; the process exits anyway.
    private func recordCritical(_ reason: String, snapshot: Snapshot?) {
        guard observationLock.try() else { return }
        store(.critical(reason), snapshot: snapshot)
        observationLock.unlock()
    }

    private func store(_ verdict: Verdict, snapshot: Snapshot?) {
        observation.verdict = verdict
        if let snapshot { observation.snapshot = snapshot }
        if case .critical = verdict { observation.criticalCount += 1 }
        observation.observedUptimeNanos = DispatchTime.now().uptimeNanoseconds
    }

    /// Evaluates one poll step: checks pure kernel syscalls FIRST so `.critical`
    /// fires immediately without ever waiting on an MLX mutex or calling `onWarn`.
    internal func evaluatePollStep(
        kernelSample: () -> Snapshot = MLXServerMemoryGuard.sampleKernelSnapshot,
        metalBytesSample: () -> Int = { MLX.Memory.activeMemory + MLX.Memory.cacheMemory }
    ) -> Verdict {
        let kernelSnap = kernelSample()
        let kernelVerdict = Self.classify(snapshot: kernelSnap, config: config)
        switch kernelVerdict {
        case .critical(let reason):
            recordCritical(reason, snapshot: kernelSnap)
            onCritical(reason)
            return kernelVerdict
        case .warn(let reason):
            emitThrottledWarn(reason)
            record(kernelVerdict, snapshot: kernelSnap)
            return kernelVerdict
        case .ok:
            break
        }

        if config.footprintCeilingBytes > 0 {
            let metalBytes = metalBytesSample()
            let snap = Snapshot(
                metalBytes: metalBytes, physFootprintBytes: kernelSnap.physFootprintBytes,
                vmPressureLevel: kernelSnap.vmPressureLevel,
                compressorSegmentTotal: kernelSnap.compressorSegmentTotal,
                compressorSegmentLimit: kernelSnap.compressorSegmentLimit,
                hostAvailableBytes: kernelSnap.hostAvailableBytes,
                hostTotalBytes: kernelSnap.hostTotalBytes)
            if metalBytes > config.footprintCeilingBytes {
                let usedMB = metalBytes / (1 << 20)
                let capMB = config.footprintCeilingBytes / (1 << 20)
                let reason = "metal_footprint=\(usedMB)MB > ceiling=\(capMB)MB"
                recordCritical(reason, snapshot: snap)
                onCritical(reason)
                return .critical(reason)
            }
            if config.warnFootprintRatio > 0 {
                let warnBytes = Int(Double(config.footprintCeilingBytes) * config.warnFootprintRatio)
                if warnBytes > 0, metalBytes >= warnBytes {
                    let usedMB = metalBytes / (1 << 20)
                    let warnMB = warnBytes / (1 << 20)
                    let reason = "metal_footprint=\(usedMB)MB >= warn=\(warnMB)MB"
                    emitThrottledWarn(reason)
                    record(.warn(reason), snapshot: snap)
                    return .warn(reason)
                }
            }
            record(.ok, snapshot: snap)
            return .ok
        }
        record(.ok, snapshot: kernelSnap)
        return .ok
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
                        // Lock-free: never call onWarn (which touches MLX/prefix cache locks)
                        // before onCritical on a kernel critical memory pressure event.
                        self.recordCritical("dispatch_memory_pressure=critical", snapshot: nil)
                        self.onCritical("dispatch_memory_pressure=critical")
                    } else if event.contains(.warning) {
                        self.emitThrottledWarn("dispatch_memory_pressure=warning")
                        self.record(.warn("dispatch_memory_pressure=warning"), snapshot: nil)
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
                _ = self.evaluatePollStep()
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
