// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation

/// Health state shared by `/health`, `/v1/health` and `mlx.telemetry.v1`.
public enum MLXServerHealthStatus: String, Codable, Sendable, Equatable {
    case ok
    case degraded
    case unhealthy
}

/// Process-wide Qwen4 path witnesses. Counts only; no prompt or tensor content.
public struct Qwen4WitnessWire: Codable, Sendable, Equatable {
    public var compiledFFHits: Int
    public var compiledFFBypasses: Int
    public var compiledGDNHits: Int
    public var compiledHCHits: Int
    public var pleDeferredHits: Int
    public var pleEagerFallbacks: Int
    public var layerAsyncSubmits: Int

    private enum CodingKeys: String, CodingKey {
        case compiledFFHits = "compiled_ff_hits"
        case compiledFFBypasses = "compiled_ff_bypasses"
        case compiledGDNHits = "compiled_gdn_hits"
        case compiledHCHits = "compiled_hc_hits"
        case pleDeferredHits = "ple_deferred_hits"
        case pleEagerFallbacks = "ple_eager_fallbacks"
        case layerAsyncSubmits = "layer_async_submits"
    }

    public init(
        compiledFFHits: Int = 0, compiledFFBypasses: Int = 0, compiledGDNHits: Int = 0,
        compiledHCHits: Int = 0, pleDeferredHits: Int = 0, pleEagerFallbacks: Int = 0,
        layerAsyncSubmits: Int = 0
    ) {
        self.compiledFFHits = compiledFFHits
        self.compiledFFBypasses = compiledFFBypasses
        self.compiledGDNHits = compiledGDNHits
        self.compiledHCHits = compiledHCHits
        self.pleDeferredHits = pleDeferredHits
        self.pleEagerFallbacks = pleEagerFallbacks
        self.layerAsyncSubmits = layerAsyncSubmits
    }
}

/// `mlx.telemetry.v1`, served by `GET /metrics/json` and `GET /v1/internal/telemetry`.
/// Field names and nesting follow SHARED_WIRE_CONTRACT §3.1.
public struct MLXTelemetryV1: Codable, Sendable, Equatable {
    public static let schemaID = "mlx.telemetry.v1"

    public struct StepTimings: Codable, Sendable, Equatable {
        public var graphBuildMs: Double
        public var gpuEvalWaitMs: Double
        public var stepWallMs: Double
        public var decodeTokPerS: Double
        public var prefillTokPerS: Double
        public var ttftMsLast: Double
        public var ttftMsP50: Double
        public var ttftMsP95: Double
        public var stepsExecuted: Int
        public var chainedDecodeSteps: Int
        public var constrainedChainRedraws: Int

        private enum CodingKeys: String, CodingKey {
            case graphBuildMs = "graph_build_ms"
            case gpuEvalWaitMs = "gpu_eval_wait_ms"
            case stepWallMs = "step_wall_ms"
            case decodeTokPerS = "decode_tok_per_s"
            case prefillTokPerS = "prefill_tok_per_s"
            case ttftMsLast = "ttft_ms_last"
            case ttftMsP50 = "ttft_ms_p50"
            case ttftMsP95 = "ttft_ms_p95"
            case stepsExecuted = "steps_executed"
            case chainedDecodeSteps = "chained_decode_steps"
            case constrainedChainRedraws = "constrained_chain_redraws"
        }

        public init(
            graphBuildMs: Double = 0, gpuEvalWaitMs: Double = 0, stepWallMs: Double = 0,
            decodeTokPerS: Double = 0, prefillTokPerS: Double = 0, ttftMsLast: Double = 0,
            ttftMsP50: Double = 0, ttftMsP95: Double = 0, stepsExecuted: Int = 0,
            chainedDecodeSteps: Int = 0, constrainedChainRedraws: Int = 0
        ) {
            self.graphBuildMs = finiteOrZero(graphBuildMs)
            self.gpuEvalWaitMs = finiteOrZero(gpuEvalWaitMs)
            self.stepWallMs = finiteOrZero(stepWallMs)
            self.decodeTokPerS = finiteOrZero(decodeTokPerS)
            self.prefillTokPerS = finiteOrZero(prefillTokPerS)
            self.ttftMsLast = finiteOrZero(ttftMsLast)
            self.ttftMsP50 = finiteOrZero(ttftMsP50)
            self.ttftMsP95 = finiteOrZero(ttftMsP95)
            self.stepsExecuted = stepsExecuted
            self.chainedDecodeSteps = chainedDecodeSteps
            self.constrainedChainRedraws = constrainedChainRedraws
        }

        public init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.init(
                graphBuildMs: try container.decode(Double.self, forKey: .graphBuildMs),
                gpuEvalWaitMs: try container.decode(Double.self, forKey: .gpuEvalWaitMs),
                stepWallMs: try container.decode(Double.self, forKey: .stepWallMs),
                decodeTokPerS: try container.decode(Double.self, forKey: .decodeTokPerS),
                prefillTokPerS: try container.decode(Double.self, forKey: .prefillTokPerS),
                ttftMsLast: try container.decode(Double.self, forKey: .ttftMsLast),
                ttftMsP50: try container.decode(Double.self, forKey: .ttftMsP50),
                ttftMsP95: try container.decode(Double.self, forKey: .ttftMsP95),
                stepsExecuted: try container.decode(Int.self, forKey: .stepsExecuted),
                chainedDecodeSteps: try container.decode(Int.self, forKey: .chainedDecodeSteps),
                constrainedChainRedraws: try container.decodeIfPresent(
                    Int.self, forKey: .constrainedChainRedraws) ?? 0
            )
        }
    }

    public struct MTP: Codable, Sendable, Equatable {
        public var enabled: Bool
        public var mode: String
        public var selectedDepth: Int
        public var rounds: Int
        public var draftedTokens: Int
        public var acceptedTokens: Int
        public var acceptRate: Double
        public var perDepthAccepted: [Int]
        public var rectangularRounds: Int
        public var serialRounds: Int
        public var conditionalAcceptance: [Double]?

        private enum CodingKeys: String, CodingKey {
            case enabled
            case mode
            case selectedDepth = "selected_depth"
            case rounds
            case draftedTokens = "drafted_tokens"
            case acceptedTokens = "accepted_tokens"
            case acceptRate = "accept_rate"
            case perDepthAccepted = "per_depth_accepted"
            case rectangularRounds = "rectangular_rounds"
            case serialRounds = "serial_rounds"
            case conditionalAcceptance = "conditional_acceptance"
        }

        public init(
            enabled: Bool = false, mode: String = "off", selectedDepth: Int = 0, rounds: Int = 0,
            draftedTokens: Int = 0, acceptedTokens: Int = 0, acceptRate: Double = 0,
            perDepthAccepted: [Int] = [], rectangularRounds: Int = 0, serialRounds: Int = 0,
            conditionalAcceptance: [Double]? = nil
        ) {
            self.enabled = enabled
            self.mode = mode
            self.selectedDepth = selectedDepth
            self.rounds = rounds
            self.draftedTokens = draftedTokens
            self.acceptedTokens = acceptedTokens
            self.acceptRate = finiteOrZero(acceptRate)
            self.perDepthAccepted = perDepthAccepted
            self.rectangularRounds = rectangularRounds
            self.serialRounds = serialRounds
            self.conditionalAcceptance = conditionalAcceptance?.map(finiteOrZero)
        }
    }

    public struct KVCache: Codable, Sendable, Equatable {
        public var activeRequests: Int
        public var waitingRequests: Int
        public var activeTokens: Int
        public var kvBytesInUse: Int
        public var kvBytesReserved: Int
        public var kvBytesCapacity: Int
        public var kvUtilization: Double
        public var freePages: Int
        public var usedPages: Int

        private enum CodingKeys: String, CodingKey {
            case activeRequests = "active_requests"
            case waitingRequests = "waiting_requests"
            case activeTokens = "active_tokens"
            case kvBytesInUse = "kv_bytes_in_use"
            case kvBytesReserved = "kv_bytes_reserved"
            case kvBytesCapacity = "kv_bytes_capacity"
            case kvUtilization = "kv_utilization"
            case freePages = "free_pages"
            case usedPages = "used_pages"
        }

        public init(
            activeRequests: Int = 0, waitingRequests: Int = 0, activeTokens: Int = 0,
            kvBytesInUse: Int = 0, kvBytesReserved: Int = 0, kvBytesCapacity: Int = 0,
            kvUtilization: Double = 0, freePages: Int = 0, usedPages: Int = 0
        ) {
            self.activeRequests = activeRequests
            self.waitingRequests = waitingRequests
            self.activeTokens = activeTokens
            self.kvBytesInUse = kvBytesInUse
            self.kvBytesReserved = kvBytesReserved
            self.kvBytesCapacity = kvBytesCapacity
            self.kvUtilization = finiteOrZero(kvUtilization)
            self.freePages = freePages
            self.usedPages = usedPages
        }
    }

    public struct PrefixCache: Codable, Sendable, Equatable {
        public var residentBytes: Int
        public var budgetBytes: Int
        public var entries: Int
        public var checkpoints: Int
        public var hits: Int
        public var misses: Int
        public var hitRate: Double
        public var savedTokens: Int
        public var evictions: Int

        private enum CodingKeys: String, CodingKey {
            case residentBytes = "resident_bytes"
            case budgetBytes = "budget_bytes"
            case entries
            case checkpoints
            case hits
            case misses
            case hitRate = "hit_rate"
            case savedTokens = "saved_tokens"
            case evictions
        }

        public init(
            residentBytes: Int = 0, budgetBytes: Int = 0, entries: Int = 0, checkpoints: Int = 0,
            hits: Int = 0, misses: Int = 0, savedTokens: Int = 0, evictions: Int = 0
        ) {
            self.residentBytes = residentBytes
            self.budgetBytes = budgetBytes
            self.entries = entries
            self.checkpoints = checkpoints
            self.hits = hits
            self.misses = misses
            self.hitRate = hits + misses > 0 ? Double(hits) / Double(hits + misses) : 0
            self.savedTokens = savedTokens
            self.evictions = evictions
        }
    }

    public struct MemoryGuard: Codable, Sendable, Equatable {
        public var verdict: String
        public var activeBytes: Int
        public var cacheBytes: Int
        public var peakBytes: Int
        public var physFootprintBytes: Int
        public var limitBytes: Int
        public var wiredLimitBytes: Int
        public var vmPressureLevel: Int
        public var compressorRatio: Double
        public var warnCount: Int
        public var criticalCount: Int

        private enum CodingKeys: String, CodingKey {
            case verdict
            case activeBytes = "active_bytes"
            case cacheBytes = "cache_bytes"
            case peakBytes = "peak_bytes"
            case physFootprintBytes = "phys_footprint_bytes"
            case limitBytes = "limit_bytes"
            case wiredLimitBytes = "wired_limit_bytes"
            case vmPressureLevel = "vm_pressure_level"
            case compressorRatio = "compressor_ratio"
            case warnCount = "warn_count"
            case criticalCount = "critical_count"
        }

        public init(
            verdict: String = "ok", activeBytes: Int = 0, cacheBytes: Int = 0, peakBytes: Int = 0,
            physFootprintBytes: Int = 0, limitBytes: Int = 0, wiredLimitBytes: Int = 0,
            vmPressureLevel: Int = 0, compressorRatio: Double = 0, warnCount: Int = 0,
            criticalCount: Int = 0
        ) {
            self.verdict = verdict
            self.activeBytes = activeBytes
            self.cacheBytes = cacheBytes
            self.peakBytes = peakBytes
            self.physFootprintBytes = physFootprintBytes
            self.limitBytes = limitBytes
            self.wiredLimitBytes = wiredLimitBytes
            self.vmPressureLevel = vmPressureLevel
            self.compressorRatio = finiteOrZero(compressorRatio)
            self.warnCount = warnCount
            self.criticalCount = criticalCount
        }
    }

    public var schema: String
    public var timestampUnixMs: Int64
    public var servedModel: String
    public var modelAliases: [String]
    public var healthy: Bool
    public var status: MLXServerHealthStatus
    public var stepTimings: StepTimings
    public var mtp: MTP
    public var kvCache: KVCache
    public var prefixCache: PrefixCache
    public var memoryGuard: MemoryGuard
    public var qwen4Witness: Qwen4WitnessWire

    private enum CodingKeys: String, CodingKey {
        case schema
        case timestampUnixMs = "timestamp_unix_ms"
        case servedModel = "served_model"
        case modelAliases = "model_aliases"
        case healthy
        case status
        case stepTimings = "step_timings"
        case mtp
        case kvCache = "kv_cache"
        case prefixCache = "prefix_cache"
        case memoryGuard = "memory_guard"
        case qwen4Witness = "qwen4_witness"
    }

    public init(
        timestampUnixMs: Int64, servedModel: String, modelAliases: [String] = [],
        status: MLXServerHealthStatus, stepTimings: StepTimings = .init(), mtp: MTP = .init(),
        kvCache: KVCache = .init(), prefixCache: PrefixCache = .init(),
        memoryGuard: MemoryGuard = .init(), qwen4Witness: Qwen4WitnessWire = .init()
    ) {
        self.schema = Self.schemaID
        self.timestampUnixMs = timestampUnixMs
        self.servedModel = servedModel
        self.modelAliases = modelAliases
        self.healthy = status != .unhealthy
        self.status = status
        self.stepTimings = stepTimings
        self.mtp = mtp
        self.kvCache = kvCache
        self.prefixCache = prefixCache
        self.memoryGuard = memoryGuard
        self.qwen4Witness = qwen4Witness
    }

    /// Compact single-line JSON. Never pretty-printed: SSE `data:` needs one line.
    public func encodedLine() throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        guard let line = String(data: data, encoding: .utf8) else {
            throw EncodingError.invalidValue(
                self, .init(codingPath: [], debugDescription: "Telemetry is not UTF-8"))
        }
        return line
    }

    /// `event: telemetry\ndata: <single-line-json>\n\n`.
    public func sseFrame() throws -> String {
        "event: telemetry\ndata: \(try encodedLine())\n\n"
    }
}

/// JSONEncoder rejects NaN and infinity; telemetry must never fail on them.
private func finiteOrZero(_ value: Double) -> Double {
    value.isFinite ? value : 0
}
