// MLXThermalContract: Foundation-only thermal, power and capture-acoustics
// contract types shared by desktop hosts of MLXServiceRuntime (x9bus, Pensieve,
// ClipDo). Carries zero MLX or Darwin-private symbols.

import Foundation

/// Execution profile for an MLX service request.
///
/// `.interactive` serves discrete one-shot turns at caller priority.
/// `.sustainedStreaming` serves multi-minute continuous dictation and inline
/// background passes on a `.utility` QoS lane with thermal cooldown pacing,
/// single-pass greedy Whisper decode, and recycled Metal buffer pools.
public enum MLXExecutionProfile: String, Codable, Sendable, Equatable {
    case interactive = "interactive"
    case sustainedStreaming = "sustained-streaming"
}

/// Normalized host thermal pressure level, ordered from coolest to hottest.
public enum MLXThermalLevel: String, Codable, Sendable, Equatable, Comparable, CaseIterable {
    case nominal = "nominal"
    case fair = "fair"
    case serious = "serious"
    case critical = "critical"

    private var rank: Int {
        switch self {
        case .nominal: 0
        case .fair: 1
        case .serious: 2
        case .critical: 3
        }
    }

    public static func < (lhs: MLXThermalLevel, rhs: MLXThermalLevel) -> Bool {
        lhs.rank < rhs.rank
    }

    /// Maps `ProcessInfo.ThermalState` without importing platform-specific UI frameworks.
    public init(processThermalState state: ProcessInfo.ThermalState) {
        switch state {
        case .nominal:
            self = .nominal
        case .fair:
            self = .fair
        case .serious:
            self = .serious
        case .critical:
            self = .critical
        @unknown default:
            self = .serious
        }
    }
}

/// Active microphone topology, used by the thermal controller to avoid injecting
/// chassis fan noise or mid-take RPM step discontinuities into an open mic.
public enum MLXAudioCaptureProfile: String, Codable, Sendable, Equatable {
    /// No open microphone (idle, post-Stop drain, file transcription, text generation).
    case none = "none"
    /// Built-in laptop microphone array mechanically coupled to the unibody chassis.
    /// Enforces Mic-Lock: immediate return to Apple `auto` before noise-floor
    /// calibration and zero manual fan elevation while recording.
    case builtInMicrophone = "built-in-mic"
    /// External USB, Bluetooth/AirPods, or XLR audio interface acoustically decoupled
    /// from internal laptop blowers.
    case externalMicrophone = "external-mic"
}

/// Deterministic streaming cadence and GPU pacing recommendation derived from
/// live thermal state and Low Power Mode.
///
/// Returned both via `.thermalStatus` / `runtime.thermalSnapshot()` and embedded on
/// `MLXTranscriptionMetrics.thermalBudget` so Rust/Swift streaming supervisors can
/// adapt window overlap and inline LLM formatting with zero extra IPC round-trips.
public struct MLXStreamingThermalBudget: Codable, Sendable, Equatable {
    public let thermalLevel: MLXThermalLevel
    public let lowPowerMode: Bool
    /// Recommended Whisper capture window length in seconds.
    public let recommendedWindowSeconds: Double
    /// Recommended grid step between window starts in seconds (`3.0` = 3x overlap,
    /// `4.5` = 2x overlap, `9.0` = disjoint non-overlapping windows).
    public let recommendedStepSeconds: Double
    /// Minimum GPU idle cooldown between consecutive streaming windows in milliseconds.
    public let minimumInterWindowCooldownMs: Int
    /// Whether live windows should disable multi-temperature fallback retries (`[0.0]` only).
    public let singlePassGreedyDecode: Bool
    /// Whether inline LLM occurrence formatting should yield until silence or Stop
    /// to avoid concurrent Whisper + LLM System Level Cache (SLC) contention.
    public let deferInlineFormatting: Bool
    /// Whether live overlapping Whisper corroboration should pause and defer to
    /// bounded terminal gap recovery at Stop.
    public let deferLiveCorroborationToStop: Bool

    public init(
        thermalLevel: MLXThermalLevel,
        lowPowerMode: Bool,
        recommendedWindowSeconds: Double,
        recommendedStepSeconds: Double,
        minimumInterWindowCooldownMs: Int,
        singlePassGreedyDecode: Bool,
        deferInlineFormatting: Bool,
        deferLiveCorroborationToStop: Bool
    ) {
        self.thermalLevel = thermalLevel
        self.lowPowerMode = lowPowerMode
        self.recommendedWindowSeconds = recommendedWindowSeconds
        self.recommendedStepSeconds = recommendedStepSeconds
        self.minimumInterWindowCooldownMs = minimumInterWindowCooldownMs
        self.singlePassGreedyDecode = singlePassGreedyDecode
        self.deferInlineFormatting = deferInlineFormatting
        self.deferLiveCorroborationToStop = deferLiveCorroborationToStop
    }

    /// Pure deterministic mapping from `(thermalLevel, lowPowerMode)` to streaming
    /// GPU duty-cycle parameters.
    public static func recommend(
        thermalLevel: MLXThermalLevel,
        lowPowerMode: Bool = false,
        baseWindowSeconds: Double = 9.0
    ) -> MLXStreamingThermalBudget {
        let window = max(1.0, baseWindowSeconds)
        switch thermalLevel {
        case .nominal where !lowPowerMode:
            return MLXStreamingThermalBudget(
                thermalLevel: .nominal,
                lowPowerMode: false,
                recommendedWindowSeconds: window,
                recommendedStepSeconds: window / 3.0,
                minimumInterWindowCooldownMs: 0,
                singlePassGreedyDecode: true,
                deferInlineFormatting: false,
                deferLiveCorroborationToStop: false
            )
        case .nominal, .fair:
            // Low Power Mode at nominal behaves like .fair: 2x overlap (-33% GPU W),
            // 250 ms inter-window cooldown, and deferred inline LLM formatting.
            return MLXStreamingThermalBudget(
                thermalLevel: thermalLevel,
                lowPowerMode: lowPowerMode,
                recommendedWindowSeconds: window,
                recommendedStepSeconds: window / 2.0,
                minimumInterWindowCooldownMs: 250,
                singlePassGreedyDecode: true,
                deferInlineFormatting: true,
                deferLiveCorroborationToStop: false
            )
        case .serious:
            // Disjoint 1x windows (-67% GPU W) + 600 ms cooldown.
            return MLXStreamingThermalBudget(
                thermalLevel: .serious,
                lowPowerMode: lowPowerMode,
                recommendedWindowSeconds: window,
                recommendedStepSeconds: window,
                minimumInterWindowCooldownMs: 600,
                singlePassGreedyDecode: true,
                deferInlineFormatting: true,
                deferLiveCorroborationToStop: false
            )
        case .critical:
            // Emergency thermal shed: disjoint step + signal supervisor to defer
            // live Whisper corroboration to bounded terminal recovery at Stop.
            return MLXStreamingThermalBudget(
                thermalLevel: .critical,
                lowPowerMode: lowPowerMode,
                recommendedWindowSeconds: window,
                recommendedStepSeconds: window,
                minimumInterWindowCooldownMs: 1200,
                singlePassGreedyDecode: true,
                deferInlineFormatting: true,
                deferLiveCorroborationToStop: true
            )
        }
    }
}

/// Live thermal, capture-lock, and opportunistic fan-control snapshot.
public struct MLXThermalSnapshot: Codable, Sendable, Equatable {
    public let budget: MLXStreamingThermalBudget
    public let captureProfile: MLXAudioCaptureProfile
    public let isDesktopMac: Bool
    public let fanControlAvailable: Bool
    public let dieTemperatureCelsius: Double?
    public let dieSensor: String?
    public let commandedFanRPM: Int?
    public let actualMaxFanRPM: Int?
    public let heatSoakDrainActive: Bool

    public init(
        budget: MLXStreamingThermalBudget,
        captureProfile: MLXAudioCaptureProfile,
        isDesktopMac: Bool = false,
        fanControlAvailable: Bool = false,
        dieTemperatureCelsius: Double? = nil,
        dieSensor: String? = nil,
        commandedFanRPM: Int? = nil,
        actualMaxFanRPM: Int? = nil,
        heatSoakDrainActive: Bool = false
    ) {
        self.budget = budget
        self.captureProfile = captureProfile
        self.isDesktopMac = isDesktopMac
        self.fanControlAvailable = fanControlAvailable
        self.dieTemperatureCelsius = dieTemperatureCelsius
        self.dieSensor = dieSensor
        self.commandedFanRPM = commandedFanRPM
        self.actualMaxFanRPM = actualMaxFanRPM
        self.heatSoakDrainActive = heatSoakDrainActive
    }
}
