// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import MLX
import MLXLMCommon

/// Command-buffer limits for Qwen4Exp / Qwen 3.8 Next plain decode steps
/// (every row one token) and speculative (MTP) rounds whose rows each carry
/// at most `EngineLoopV2.speculativeCommandBufferRowTokens` tokens (see
/// `MLXLMCommon.CBv2DecodeCommandBufferLimitsProviding`).
///
/// MLX's per-device defaults commit every 40-50 kernel dispatches or 40-50 MB
/// of distinct inputs. Each Qwen4Exp MoE layer references routed 4-bit expert
/// banks (~140 MB per projection on 35B-A3B, ~400 MB on 122B Flash-Next) plus
/// 64 MiB paged KV segments, so default limits commit a Metal command buffer
/// on nearly every MoE layer, saturate MLX's 10-in-flight command-buffer queue
/// (`Scheduler::wait_for_one()`), and stall the engine thread inside
/// `asyncEval` instead of encoding ahead of the GPU. Raising the input bound
/// to 1 TiB commits by operation count only; prefill chunks and wider rows
/// retain MLX's defaults. Output values are bit-identical regardless of
/// command-buffer partitioning.
enum Qwen4ExpDecodeCommandBuffers {
    static let defaultOperations = 100
    static let defaultMegabytes = 1 << 20

    static let environmentKey = "DARKBLOOM_QWEN4_DECODE_COMMAND_BUFFERS"
    static let speculativeEnvironmentKey = "DARKBLOOM_QWEN4_MTP_COMMAND_BUFFERS"
    static let operationsEnvironmentKey = "DARKBLOOM_QWEN4_DECODE_CB_OPS"

    static let limits = makeLimits(
        operationsRaw: ProcessInfo.processInfo.environment[operationsEnvironmentKey])

    static func makeLimits(operationsRaw: String?) -> GPU.CommandBufferLimits {
        let parsed = operationsRaw
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { Int($0) }
        let ops = max(1, parsed ?? defaultOperations)
        return GPU.CommandBufferLimits(operations: ops, megabytes: defaultMegabytes)
    }

    /// Plain decode steps take `limits` unless
    /// `DARKBLOOM_QWEN4_DECODE_COMMAND_BUFFERS` is `0`, `off`, `false`, or `no`.
    static let enabled = enabled(ProcessInfo.processInfo.environment[environmentKey])

    /// Speculative (MTP) rounds take `limits` unless either
    /// `DARKBLOOM_QWEN4_DECODE_COMMAND_BUFFERS` or
    /// `DARKBLOOM_QWEN4_MTP_COMMAND_BUFFERS` is `0`, `off`, `false`, or `no`.
    static let speculativeEnabled = enabled(
        ProcessInfo.processInfo.environment[speculativeEnvironmentKey])

    static func enabled(_ raw: String?) -> Bool {
        guard let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !value.isEmpty
        else { return true }
        return !["0", "off", "false", "no"].contains(value)
    }

    /// Tests only: replaces the environment's choice (nil: the environment's).
    /// Set only from a `.serialized` suite while no engine runs.
    nonisolated(unsafe) static var overrideForTesting: Bool?
    nonisolated(unsafe) static var speculativeOverrideForTesting: Bool?

    static var current: GPU.CommandBufferLimits? {
        (overrideForTesting ?? enabled) ? limits : nil
    }

    static var currentSpeculative: GPU.CommandBufferLimits? {
        let decodeOn = overrideForTesting ?? enabled
        let speculativeOn = speculativeOverrideForTesting ?? speculativeEnabled
        return (decodeOn && speculativeOn) ? limits : nil
    }
}

extension Qwen4ExpTextModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.current
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        Qwen4ExpDecodeCommandBuffers.currentSpeculative
    }
}

extension Qwen4ExpModel: CBv2DecodeCommandBufferLimitsProviding {
    public var decodeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.decodeCommandBufferLimits
    }

    public var speculativeCommandBufferLimits: GPU.CommandBufferLimits? {
        languageModel.speculativeCommandBufferLimits
    }
}
