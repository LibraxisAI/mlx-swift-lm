// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Testing

@testable import MLXLMServer

@Suite("MLXServerMemoryGuard Host Survival")
struct MLXServerMemoryGuardTests {
    private let gib = 1 << 30

    @Test("Default allocator limits bound cache and memory below host RAM")
    func defaultLimitsAreBounded() {
        let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
        #expect(cfg.cacheLimitBytes == 2 * gib)
        #expect(cfg.memoryLimitBytes == 64 * gib)
        #expect(cfg.footprintCeilingBytes == 64 * gib)
    }

    @Test("Environment overrides customize cache, memory, and footprint ceiling")
    func envOverridesApply() {
        let cfg = MLXServerMemoryGuard.resolveConfig(
            environment: [
                "MLX_SERVER_CACHE_LIMIT_GB": "1.5",
                "MLX_SERVER_MEMORY_LIMIT_GB": "32",
                "MLX_SERVER_MAX_FOOTPRINT_GB": "40",
            ],
            hostBytes: 512 * gib
        )
        #expect(cfg.cacheLimitBytes == Int(1.5 * Double(gib)))
        #expect(cfg.memoryLimitBytes == 32 * gib)
        #expect(cfg.footprintCeilingBytes == 40 * gib)
    }

    @Test("Classifier escalates to warn at 50% compressor segments or pressure=2 and critical before macOS OOM")
    func classifierEscalatesBeforeHostFreeze() {
        let cfg = MLXServerMemoryGuard.Config(
            hostBytes: 512 * gib,
            cacheLimitBytes: 2 * gib,
            memoryLimitBytes: 64 * gib,
            footprintCeilingBytes: 48 * gib
        )

        #expect(
            MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 100,
                    compressorSegmentLimit: 1000
                ),
                config: cfg
            ) == .ok
        )

        if case .warn = MLXServerMemoryGuard.classify(
            snapshot: .init(
                metalBytes: 18 * gib,
                vmPressureLevel: 1,
                compressorSegmentTotal: 520,
                compressorSegmentLimit: 1000
            ),
            config: cfg
        ) {
        } else {
            Issue.record("Expected .warn at 52% compressor segments")
        }

        if case .critical = MLXServerMemoryGuard.classify(
            snapshot: .init(
                metalBytes: 18 * gib,
                vmPressureLevel: 1,
                compressorSegmentTotal: 780,
                compressorSegmentLimit: 1000
            ),
            config: cfg
        ) {
        } else {
            Issue.record("Expected .critical at 78% compressor segments")
        }

        if case .critical = MLXServerMemoryGuard.classify(
            snapshot: .init(
                metalBytes: 18 * gib,
                vmPressureLevel: 4,
                compressorSegmentTotal: 10,
                compressorSegmentLimit: 1000
            ),
            config: cfg
        ) {
        } else {
            Issue.record("Expected .critical at Darwin vm_pressure_level=4")
        }

        if case .critical = MLXServerMemoryGuard.classify(
            snapshot: .init(
                metalBytes: 50 * gib,
                vmPressureLevel: 1,
                compressorSegmentTotal: 0,
                compressorSegmentLimit: 1000
            ),
            config: cfg
        ) {
        } else {
            Issue.record("Expected .critical when Metal footprint exceeds ceiling")
        }
    }
}
