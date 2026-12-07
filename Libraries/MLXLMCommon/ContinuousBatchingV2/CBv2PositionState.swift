// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// CBv2PositionState.swift
//
// Additive provenance certificate for CBv2 decode position tensors.
// `CBv2PositionState` itself lives in `CBv2Contracts.swift` and always
// broadcasts identical planes along axis 0 inside `decodePositionIds`.
// Wrapping decode/verify forwards in `.canonicalText` lets Qwen4Exp QSA
// skip the per-layer `.item(Bool.self)` host readback in `canonicalText`
// while preserving genuine divergent multimodal prompt planes.

import Foundation
import MLX

/// Task-local provenance certificate for rank-3 position tensors entering
/// model forwards.
public enum CBv2Qwen4PositionCertificate: Sendable, Equatable {
    case unknown
    case canonicalText

    @TaskLocal public static var current: CBv2Qwen4PositionCertificate = .unknown

    public static func withValue<Result>(
        _ value: CBv2Qwen4PositionCertificate,
        operation: () throws -> Result
    ) rethrows -> Result {
        try $current.withValue(value, operation: operation)
    }
}

extension CBv2PositionState {
    /// Build broadcast decode positions via `decodePositionIds` and execute
    /// `operation` with `.canonicalText` provenance when positions are present.
    public static func withCanonicalDecodePositions<Result>(
        states: [CBv2PositionState?],
        cacheOffsets: [Int],
        length: Int = 1,
        operation: (MLXArray?) throws -> Result
    ) rethrows -> Result {
        let positionIds = decodePositionIds(
            states: states, cacheOffsets: cacheOffsets, length: length)
        let certificate: CBv2Qwen4PositionCertificate =
            positionIds != nil ? .canonicalText : .unknown
        return try CBv2Qwen4PositionCertificate.$current.withValue(certificate) {
            try operation(positionIds)
        }
    }
}
