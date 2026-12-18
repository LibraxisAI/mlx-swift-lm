// MLXSmartThermalController: acoustic-aware thermal and opportunistic fan
// governor for macOS desktop hosts (ported and hardened for open-microphone
// dictation from mtplx-engine/mtplx/thermal.py).
//
// Zero sudo, zero subprocesses: communicates exclusively over an existing
// ThermalForge UNIX domain socket (/tmp/thermalforge.sock) when present, and
// falls back cleanly to passive OS thermal-state telemetry otherwise.

import Foundation
import MLXServiceContract

#if canImport(Darwin)
import Darwin
#endif

/// Configuration for streaming thermal pacing, buffer-pool residency, and
/// opportunistic ThermalForge fan coordination.
public struct MLXThermalPolicyConfiguration: Sendable, Equatable {
    /// Base live capture window length used to compute `MLXStreamingThermalBudget` steps.
    public var baseWindowSeconds: Double
    /// MLX Metal buffer-cache limit while a `.streamingSession` is active under `.nominal` / `.fair`.
    public var streamingCacheLimitBytes: Int
    /// Reduced MLX Metal buffer-cache limit under `.serious` / `.critical` thermal pressure.
    public var pressuredCacheLimitBytes: Int
    /// Idle seconds after the last `.streamingSession` request before `Memory.clearCache()` runs.
    public var idleBufferReleaseSeconds: Double
    /// Idle seconds after the last `.streamingSession` request before resident weights are evicted
    /// under `.nominal` / `.fair` thermal states.
    public var idleModelEvictionSeconds: Double
    /// Shortened idle weight-eviction TTL when thermal state is `.serious` or `.critical`.
    public var pressuredIdleModelEvictionSeconds: Double
    /// Enable opportunistic UNIX-socket fan coordination when `/tmp/thermalforge.sock` is present.
    public var enableOpportunisticFanControl: Bool
    /// Path to the privileged ThermalForge UNIX domain socket.
    public var thermalForgeSocketPath: String
    /// Quiet-turn delay before active external-mic / desktop stepped cooling engages.
    public var quietTurnDelaySeconds: Double
    /// Downward hysteresis in Celsius before stepping down an active fan tier.
    public var stepHysteresisCelsius: Double
    /// Post-Stop die temperature above which soft heat-soak drain engages.
    public var soakTriggerCelsius: Double
    /// Die temperature at or below which post-Stop heat-soak drain releases back to Apple `auto`.
    public var soakReleaseCelsius: Double
    /// Hard wall-clock cap on post-Stop heat-soak drain before unconditionally restoring `auto`.
    public var soakHoldCapSeconds: Double
    /// Fraction of hardware `max_rpm` used during post-Stop heat-soak drain (`0.50` = quiet drain).
    public var soakTargetFraction: Double
    /// Poll interval during post-Stop heat-soak drain.
    public var soakProbeIntervalSeconds: Double

    public init(
        baseWindowSeconds: Double = 9.0,
        streamingCacheLimitBytes: Int = 96 * 1024 * 1024,
        pressuredCacheLimitBytes: Int = 32 * 1024 * 1024,
        idleBufferReleaseSeconds: Double = 15.0,
        idleModelEvictionSeconds: Double = 90.0,
        pressuredIdleModelEvictionSeconds: Double = 30.0,
        enableOpportunisticFanControl: Bool = true,
        thermalForgeSocketPath: String = "/tmp/thermalforge.sock",
        quietTurnDelaySeconds: Double = 8.0,
        stepHysteresisCelsius: Double = 5.0,
        soakTriggerCelsius: Double = 68.0,
        soakReleaseCelsius: Double = 58.0,
        soakHoldCapSeconds: Double = 25.0,
        soakTargetFraction: Double = 0.50,
        soakProbeIntervalSeconds: Double = 2.5
    ) {
        self.baseWindowSeconds = max(1.0, baseWindowSeconds)
        self.streamingCacheLimitBytes = max(0, streamingCacheLimitBytes)
        self.pressuredCacheLimitBytes = max(0, pressuredCacheLimitBytes)
        self.idleBufferReleaseSeconds = max(0, idleBufferReleaseSeconds)
        self.idleModelEvictionSeconds = max(0, idleModelEvictionSeconds)
        self.pressuredIdleModelEvictionSeconds = max(0, pressuredIdleModelEvictionSeconds)
        self.enableOpportunisticFanControl = enableOpportunisticFanControl
        self.thermalForgeSocketPath = thermalForgeSocketPath
        self.quietTurnDelaySeconds = max(0, quietTurnDelaySeconds)
        self.stepHysteresisCelsius = max(0.5, stepHysteresisCelsius)
        self.soakTriggerCelsius = soakTriggerCelsius
        self.soakReleaseCelsius = min(soakReleaseCelsius, soakTriggerCelsius)
        self.soakHoldCapSeconds = max(0, soakHoldCapSeconds)
        self.soakTargetFraction = min(0.85, max(0.25, soakTargetFraction))
        self.soakProbeIntervalSeconds = max(0.05, soakProbeIntervalSeconds)
    }
}

/// Abstracted system thermal & hardware probe for deterministic unit testing.
public protocol MLXThermalEnvironmentProviding: Sendable {
    func currentThermalLevel() -> MLXThermalLevel
    func isLowPowerModeEnabled() -> Bool
    func hardwareModelIdentifier() -> String
}

/// Abstracted ThermalForge daemon socket transport (`"status"`, `"set <rpm>"`, `"auto"`).
public protocol MLXFanDaemonTransport: Sendable {
    func send(command: String) -> String?
}

/// Default Darwin `ProcessInfo` + `sysctlbyname("hw.model")` environment probe.
public struct SystemMLXThermalEnvironment: MLXThermalEnvironmentProviding {
    public init() {}

    public func currentThermalLevel() -> MLXThermalLevel {
        MLXThermalLevel(processThermalState: ProcessInfo.processInfo.thermalState)
    }

    public func isLowPowerModeEnabled() -> Bool {
        ProcessInfo.processInfo.isLowPowerModeEnabled
    }

    public func hardwareModelIdentifier() -> String {
        #if canImport(Darwin)
        var size: Int = 0
        guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 1 else {
            return ""
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname("hw.model", &buffer, &size, nil, 0) == 0 else {
            return ""
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #else
        return ""
        #endif
    }
}

/// Non-privileged UNIX domain socket client for `/tmp/thermalforge.sock`.
public struct ThermalForgeUnixSocketTransport: MLXFanDaemonTransport {
    public let socketPath: String
    public let timeoutSeconds: Double

    public init(socketPath: String = "/tmp/thermalforge.sock", timeoutSeconds: Double = 1.5) {
        self.socketPath = socketPath
        self.timeoutSeconds = max(0.1, timeoutSeconds)
    }

    public func send(command: String) -> String? {
        #if canImport(Darwin)
        guard !socketPath.isEmpty, FileManager.default.fileExists(atPath: socketPath) else {
            return nil
        }
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { _ = Darwin.close(fd) }

        var noSigPipe: Int32 = 1
        _ = Darwin.setsockopt(
            fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe,
            socklen_t(MemoryLayout<Int32>.size))

        let wholeSeconds = Int(timeoutSeconds)
        let micros = Int32((timeoutSeconds - Double(wholeSeconds)) * 1_000_000)
        var tv = timeval(tv_sec: wholeSeconds, tv_usec: micros)
        let tvSize = socklen_t(MemoryLayout<timeval>.size)
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, tvSize)
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, tvSize)

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let utf8 = Array(socketPath.utf8)
        let maxPathLen = MemoryLayout.size(ofValue: addr.sun_path) - 1
        guard utf8.count <= maxPathLen else { return nil }
        withUnsafeMutablePointer(to: &addr.sun_path) { sunPathPtr in
            sunPathPtr.withMemoryRebound(to: UInt8.self, capacity: maxPathLen + 1) { dst in
                for (idx, byte) in utf8.enumerated() {
                    dst[idx] = byte
                }
                dst[utf8.count] = 0
            }
        }

        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let connected = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, addrLen)
            }
        }
        guard connected == 0 else { return nil }

        let payload = Array((command + "\n").utf8)
        let written = payload.withUnsafeBytes { ptr in
            Darwin.send(fd, ptr.baseAddress, ptr.count, 0)
        }
        guard written == payload.count else { return nil }

        var responseBytes: [UInt8] = []
        var chunk = [UInt8](repeating: 0, count: 4096)
        while responseBytes.count < 16_384 {
            let n = chunk.withUnsafeMutableBytes { ptr in
                Darwin.recv(fd, ptr.baseAddress, ptr.count, 0)
            }
            if n > 0 {
                responseBytes.append(contentsOf: chunk[0 ..< n])
                if responseBytes.contains(10) { break }
            } else {
                break
            }
        }
        guard !responseBytes.isEmpty else { return nil }
        return String(decoding: responseBytes, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        #else
        return nil
        #endif
    }
}

/// Parsed snapshot of ThermalForge's `status` JSON payload.
package struct ParsedFanDaemonStatus: Sendable, Equatable {
    package struct FanRow: Sendable, Equatable {
        package let actualRPM: Int?
        package let targetRPM: Int?
        package let minRPM: Int?
        package let maxRPM: Int?
        package let mode: String?
    }

    package let fans: [FanRow]
    package let dieTemperatureCelsius: Double?
    package let dieSensor: String?

    package var maxActualRPM: Int? {
        fans.compactMap(\.actualRPM).max()
    }

    package var minHardwareMaxRPM: Int? {
        fans.compactMap { $0.maxRPM }.filter { $0 > 0 }.min()
    }

    package var allFansOnAuto: Bool {
        !fans.isEmpty
            && fans.allSatisfy { row in
                guard
                    let mode = row.mode?.trimmingCharacters(in: .whitespacesAndNewlines)
                        .lowercased()
                else { return false }
                return mode == "auto"
            }
    }

    package func matchesManualTarget(_ rpm: Int) -> Bool {
        guard !fans.isEmpty else { return false }
        let tolerance = max(250, Int(Double(rpm) * 0.12))
        return fans.contains { row in
            let mode = row.mode?.lowercased() ?? ""
            guard mode != "auto", let target = row.targetRPM else { return false }
            return abs(target - rpm) <= tolerance
        }
    }

    package static func parse(_ rawJSON: String) -> ParsedFanDaemonStatus? {
        guard let data = rawJSON.data(using: .utf8),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }

        var parsedFans: [FanRow] = []
        let rawFans = root["fans"] ?? root["Fans"]
        let fanDicts: [[String: Any]]
        if let list = rawFans as? [[String: Any]] {
            fanDicts = list
        } else if let map = rawFans as? [String: [String: Any]] {
            fanDicts = Array(map.values)
        } else {
            fanDicts = []
        }

        for entry in fanDicts {
            let actual = Self.intOrNil(entry["actual_rpm"] ?? entry["rpm"] ?? entry["RPM"])
            let target = Self.intOrNil(entry["target_rpm"])
            let minRPM = Self.intOrNil(entry["min_rpm"])
            let maxRPM = Self.intOrNil(entry["max_rpm"])
            let mode = entry["mode"] as? String
            parsedFans.append(
                FanRow(
                    actualRPM: actual, targetRPM: target, minRPM: minRPM, maxRPM: maxRPM,
                    mode: mode))
        }

        var dieTemp: Double?
        var dieSensor: String?
        if let temps = root["temperatures"] as? [String: Any] {
            var valid: [String: Double] = [:]
            for (key, value) in temps {
                if let celsius = Self.doubleOrNil(value), (1.0 ... 130.0).contains(celsius) {
                    valid[key] = celsius
                }
            }
            // Prefer CPU/GPU die cluster sensors (TC* / TG*) matching mtplx/thermal.py (#227).
            let diePool = valid.filter {
                let upper = $0.key.uppercased()
                return upper.hasPrefix("TC") || upper.hasPrefix("TG")
            }
            let chosenPool = diePool.isEmpty ? valid : diePool
            if let hottest = chosenPool.max(by: { $0.value < $1.value }) {
                dieSensor = hottest.key
                dieTemp = hottest.value
            }
        }

        return ParsedFanDaemonStatus(
            fans: parsedFans, dieTemperatureCelsius: dieTemp, dieSensor: dieSensor)
    }

    private static func intOrNil(_ value: Any?) -> Int? {
        if let i = value as? Int { return i }
        if let d = value as? Double, d.isFinite { return Int(d) }
        if let n = value as? NSNumber { return n.intValue }
        if let s = value as? String, let d = Double(s), d.isFinite { return Int(d) }
        return nil
    }

    private static func doubleOrNil(_ value: Any?) -> Double? {
        if let d = value as? Double, d.isFinite { return d }
        if let i = value as? Int { return Double(i) }
        if let n = value as? NSNumber { return n.doubleValue }
        if let s = value as? String, let d = Double(s), d.isFinite { return d }
        return nil
    }
}

/// Acoustic-aware thermal & opportunistic fan controller owned by `MLXServiceRuntime`.
public actor MLXSmartThermalController {
    private static let desktopModelPrefixes = ["MacStudio", "MacPro", "Macmini", "iMac"]
    private static let desktopModelIdentifiers: Set<String> = [
        "Mac13,1", "Mac13,2", "Mac14,3", "Mac14,8", "Mac14,12", "Mac14,13", "Mac14,14",
        "Mac15,4", "Mac15,5", "Mac15,14", "Mac16,2", "Mac16,3", "Mac16,9", "Mac16,10",
        "Mac16,11", "Mac16,12",
    ]
    private static let externalMicLaptopSteps: [(celsius: Double, fraction: Double)] = [
        (74.0, 0.42),
        (84.0, 0.58),
    ]
    private static let desktopSteps: [(celsius: Double, fraction: Double)] = [
        (75.0, 0.45),
        (85.0, 0.70),
        (92.0, 1.00),
    ]
    private static let restoreRetryDelaysSeconds: [Double] = [1.0, 3.0, 8.0]

    private let policy: MLXThermalPolicyConfiguration
    private let environment: any MLXThermalEnvironmentProviding
    private let fanTransport: (any MLXFanDaemonTransport)?
    private let desktopMac: Bool

    private var captureProfile: MLXAudioCaptureProfile = .none
    private var captureStartedAt: ContinuousClock.Instant?
    private var activeStepLevel: Int = 0
    private var commandedRPM: Int?
    private var soakDrainActive: Bool = false
    private var restoreUnverified: Bool = false
    private var epoch: UInt64 = 0
    private var backgroundTask: Task<Void, Never>?

    public init(
        policy: MLXThermalPolicyConfiguration = .init(),
        environment: any MLXThermalEnvironmentProviding = SystemMLXThermalEnvironment(),
        fanTransport: (any MLXFanDaemonTransport)? = nil
    ) {
        self.policy = policy
        self.environment = environment
        if let fanTransport {
            self.fanTransport = policy.enableOpportunisticFanControl ? fanTransport : nil
        } else if policy.enableOpportunisticFanControl {
            self.fanTransport = ThermalForgeUnixSocketTransport(
                socketPath: policy.thermalForgeSocketPath)
        } else {
            self.fanTransport = nil
        }
        self.desktopMac = Self.detectDesktopMac(model: environment.hardwareModelIdentifier())
    }

    deinit {
        backgroundTask?.cancel()
        var needsRestore = commandedRPM != nil
        if soakDrainActive { needsRestore = true }
        if restoreUnverified { needsRestore = true }
        if needsRestore {
            _ = fanTransport?.send(command: "auto")
        }
    }

    public static func detectDesktopMac(model: String) -> Bool {
        guard !model.isEmpty else { return false }
        if desktopModelIdentifiers.contains(model) { return true }
        return desktopModelPrefixes.contains { model.hasPrefix($0) }
    }

    /// Current streaming cadence budget without touching the fan socket.
    public func currentBudget() -> MLXStreamingThermalBudget {
        MLXStreamingThermalBudget.recommend(
            thermalLevel: environment.currentThermalLevel(),
            lowPowerMode: environment.isLowPowerModeEnabled(),
            baseWindowSeconds: policy.baseWindowSeconds
        )
    }

    /// Full snapshot including opportunistic ThermalForge status when reachable.
    public func snapshot() -> MLXThermalSnapshot {
        let budget = currentBudget()
        let daemonStatus = probeDaemonStatus()
        return buildSnapshot(budget: budget, daemonStatus: daemonStatus)
    }

    /// Notifies the controller that audio capture is arming/starting.
    ///
    /// For `.builtInMicrophone`, immediately cancels any post-Stop heat-soak drain
    /// and restores Apple `auto` fan mode BEFORE `EnergyCalibration` measures the
    /// room noise floor, then locks out manual fan ramps for the take.
    public func beginCapture(profile: MLXAudioCaptureProfile) -> MLXThermalSnapshot {
        cancelBackgroundWork()
        captureProfile = profile
        captureStartedAt = profile == .none ? nil : ContinuousClock.now
        activeStepLevel = 0

        if profile == .builtInMicrophone {
            if commandedRPM != nil || soakDrainActive || restoreUnverified {
                _ = restoreAutoNow(scheduleRetryOnFailure: true)
            } else if let status = probeDaemonStatus(), !status.allFansOnAuto {
                // Only restore if this process previously touched fans; never hijack external Max pins.
                soakDrainActive = false
            }
        }
        return snapshot()
    }

    /// Notifies the controller that audio capture stopped (`Stop`).
    ///
    /// When ThermalForge is reachable and die temperature exceeds `soakTriggerCelsius`,
    /// runs a bounded soft heat-soak drain (`soakTargetFraction * max_rpm`) while the
    /// microphone is closed, then restores verified Apple `auto`.
    public func endCapture() -> MLXThermalSnapshot {
        cancelBackgroundWork()
        captureProfile = .none
        captureStartedAt = nil
        activeStepLevel = 0

        let budget = currentBudget()
        guard let daemonStatus = probeDaemonStatus() else {
            if commandedRPM != nil {
                _ = restoreAutoNow(scheduleRetryOnFailure: false)
            }
            return buildSnapshot(budget: budget, daemonStatus: nil)
        }

        // Fail open (#227): without a trustworthy die temperature or fan capacity,
        // restore auto immediately rather than holding fans blind.
        guard policy.soakHoldCapSeconds > 0,
            let tempC = daemonStatus.dieTemperatureCelsius,
            tempC > policy.soakTriggerCelsius,
            let maxCapacity = daemonStatus.minHardwareMaxRPM,
            maxCapacity > 0
        else {
            if commandedRPM != nil || restoreUnverified {
                _ = restoreAutoNow(scheduleRetryOnFailure: true)
            }
            return buildSnapshot(budget: budget, daemonStatus: probeDaemonStatus() ?? daemonStatus)
        }

        let targetRPM = max(1200, Int((Double(maxCapacity) * policy.soakTargetFraction).rounded()))
        if commandFanRPM(targetRPM) {
            soakDrainActive = true
            let currentEpoch = epoch
            backgroundTask = Task(priority: .utility) { [weak self] in
                await self?.runHeatSoakDrainLoop(epoch: currentEpoch)
            }
        } else if commandedRPM != nil {
            _ = restoreAutoNow(scheduleRetryOnFailure: true)
        }

        return buildSnapshot(budget: budget, daemonStatus: probeDaemonStatus() ?? daemonStatus)
    }

    /// Evaluates active stepped cooling during sustained streaming when safe for acoustics.
    /// Never elevates fans while `.builtInMicrophone` is open on a laptop.
    public func recordStreamingActivity() -> MLXStreamingThermalBudget {
        let budget = currentBudget()
        guard fanTransport != nil else { return budget }

        // Hard Mic-Lock: built-in laptop mic never ramps fans during recording.
        if captureProfile == .builtInMicrophone && !desktopMac {
            return budget
        }

        // Only evaluate active stepped cooling when an external mic capture is open
        // or on a desktop Mac, and only after quietTurnDelaySeconds has elapsed.
        guard captureProfile == .externalMicrophone || desktopMac else {
            return budget
        }
        let now = ContinuousClock.now
        if captureStartedAt == nil {
            captureStartedAt = now
        }
        if let started = captureStartedAt,
            now - started < .milliseconds(Int(policy.quietTurnDelaySeconds * 1000.0))
        {
            return budget
        }

        guard let status = probeDaemonStatus(),
            let tempC = status.dieTemperatureCelsius,
            let maxCapacity = status.minHardwareMaxRPM,
            maxCapacity > 0
        else {
            return budget
        }

        let steps = desktopMac ? Self.desktopSteps : Self.externalMicLaptopSteps
        let desiredLevel = computeSteppedLevel(
            tempC: tempC,
            currentLevel: activeStepLevel,
            steps: steps,
            hysteresis: policy.stepHysteresisCelsius
        )
        if desiredLevel != activeStepLevel {
            activeStepLevel = desiredLevel
            if desiredLevel == 0 {
                _ = restoreAutoNow(scheduleRetryOnFailure: true)
            } else {
                let fraction = steps[desiredLevel - 1].fraction
                let rpm = max(1200, Int((Double(maxCapacity) * fraction).rounded()))
                _ = commandFanRPM(rpm)
            }
        }
        return budget
    }

    /// Immediately cancels any soak drain and restores Apple `auto` fan curve.
    @discardableResult
    public func restoreAuto() -> Bool {
        cancelBackgroundWork()
        captureProfile = .none
        captureStartedAt = nil
        activeStepLevel = 0
        return restoreAutoNow(scheduleRetryOnFailure: false)
    }

    // MARK: - Private Helpers

    private func computeSteppedLevel(
        tempC: Double,
        currentLevel: Int,
        steps: [(celsius: Double, fraction: Double)],
        hysteresis: Double
    ) -> Int {
        var level = min(max(0, currentLevel), steps.count)
        while level < steps.count && tempC >= steps[level].celsius {
            level += 1
        }
        while level > 0 && tempC <= (steps[level - 1].celsius - hysteresis) {
            level -= 1
        }
        return level
    }

    private func cancelBackgroundWork() {
        epoch &+= 1
        backgroundTask?.cancel()
        backgroundTask = nil
        soakDrainActive = false
    }

    private func probeDaemonStatus() -> ParsedFanDaemonStatus? {
        guard let raw = fanTransport?.send(command: "status"),
            !raw.lowercased().hasPrefix("error")
        else { return nil }
        return ParsedFanDaemonStatus.parse(raw)
    }

    private func commandFanRPM(_ rpm: Int) -> Bool {
        guard let reply = fanTransport?.send(command: "set \(rpm)"),
            !reply.isEmpty,
            !reply.lowercased().hasPrefix("error")
        else { return false }
        if let status = probeDaemonStatus(), status.matchesManualTarget(rpm) {
            commandedRPM = rpm
            restoreUnverified = false
            return true
        }
        return false
    }

    private func restoreAutoNow(scheduleRetryOnFailure: Bool) -> Bool {
        soakDrainActive = false
        guard let fanTransport else {
            commandedRPM = nil
            restoreUnverified = false
            return true
        }
        let reply = fanTransport.send(command: "auto")
        let replyOK =
            reply.map { !$0.isEmpty && !$0.lowercased().hasPrefix("error") } ?? false
        let verified = replyOK && (probeDaemonStatus()?.allFansOnAuto ?? false)
        commandedRPM = nil
        if verified {
            restoreUnverified = false
            return true
        }
        restoreUnverified = true
        if scheduleRetryOnFailure {
            let retryEpoch = epoch
            backgroundTask = Task(priority: .utility) { [weak self] in
                await self?.runRestoreRetryLoop(epoch: retryEpoch)
            }
        }
        return false
    }

    private func runHeatSoakDrainLoop(epoch expectedEpoch: UInt64) async {
        let started = ContinuousClock.now
        let cap = Duration.milliseconds(Int(policy.soakHoldCapSeconds * 1000.0))
        let interval = Duration.milliseconds(max(50, Int(policy.soakProbeIntervalSeconds * 1000.0)))

        while !Task.isCancelled {
            try? await Task.sleep(for: interval)
            guard !Task.isCancelled, epoch == expectedEpoch, soakDrainActive else { return }

            let elapsed = ContinuousClock.now - started
            if elapsed >= cap {
                _ = restoreAutoNow(scheduleRetryOnFailure: true)
                return
            }
            guard let status = probeDaemonStatus(),
                let tempC = status.dieTemperatureCelsius
            else {
                // Fail open (#227) if sensor disappears mid-hold.
                _ = restoreAutoNow(scheduleRetryOnFailure: true)
                return
            }
            if tempC <= policy.soakReleaseCelsius {
                _ = restoreAutoNow(scheduleRetryOnFailure: true)
                return
            }
        }
    }

    private func runRestoreRetryLoop(epoch expectedEpoch: UInt64) async {
        for delaySeconds in Self.restoreRetryDelaysSeconds {
            try? await Task.sleep(for: .milliseconds(max(20, Int(delaySeconds * 1000.0))))
            guard !Task.isCancelled, epoch == expectedEpoch, restoreUnverified else { return }
            if restoreAutoNow(scheduleRetryOnFailure: false) {
                return
            }
        }
    }

    private func buildSnapshot(
        budget: MLXStreamingThermalBudget,
        daemonStatus: ParsedFanDaemonStatus?
    ) -> MLXThermalSnapshot {
        MLXThermalSnapshot(
            budget: budget,
            captureProfile: captureProfile,
            isDesktopMac: desktopMac,
            fanControlAvailable: daemonStatus != nil,
            dieTemperatureCelsius: daemonStatus?.dieTemperatureCelsius,
            dieSensor: daemonStatus?.dieSensor,
            commandedFanRPM: commandedRPM,
            actualMaxFanRPM: daemonStatus?.maxActualRPM,
            heatSoakDrainActive: soakDrainActive
        )
    }
}
