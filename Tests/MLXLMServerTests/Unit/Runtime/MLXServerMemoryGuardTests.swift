// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Testing

@testable import MLXLMServer

extension UnitTests {
    @Suite("MLXServerMemoryGuard Host Survival")
    struct MLXServerMemoryGuardTests {
        private let gib = 1 << 30

        @Test("Default allocator limits bound cache and memory below host RAM")
        func defaultLimitsAreBounded() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            #expect(cfg.cacheLimitBytes == 2 * gib)
            #expect(cfg.memoryLimitBytes == 48 * gib)
            #expect(cfg.wiredLimitBytes == 0)
            #expect(cfg.footprintCeilingBytes == 48 * gib)
            #expect(cfg.warnCompressorRatio == 0.70)
            #expect(cfg.criticalCompressorRatio == 0.85)
        }

        @Test("Warn cooldown suppresses back-to-back cache purges during active decode")
        func warnCooldownSuppressesThrashing() {
            let cfg = MLXServerMemoryGuard.Config(
                hostBytes: 512 * gib,
                cacheLimitBytes: 2 * gib,
                memoryLimitBytes: 48 * gib,
                footprintCeilingBytes: 48 * gib,
                warnCompressorRatio: 0.70,
                criticalCompressorRatio: 0.85,
                warnCooldownSeconds: 60.0
            )
            final class Counter: @unchecked Sendable { var count = 0 }
            let box = Counter()
            let guardInstance = MLXServerMemoryGuard(
                config: cfg,
                onWarn: { _ in box.count += 1 },
                onCritical: { _ in }
            )
            // Compressor escalation requires either elevated vmPressureLevel (>= 2) or low host available RAM.
            let snap = MLXServerMemoryGuard.Snapshot(
                metalBytes: 18 * gib,
                physFootprintBytes: 20 * gib,
                vmPressureLevel: 1,
                compressorSegmentTotal: 750,
                compressorSegmentLimit: 1000,
                hostAvailableBytes: 4 * gib
            )
            _ = guardInstance.evaluatePollStep(kernelSample: { snap }, metalBytesSample: { 0 })
            _ = guardInstance.evaluatePollStep(kernelSample: { snap }, metalBytesSample: { 0 })
            _ = guardInstance.evaluatePollStep(kernelSample: { snap }, metalBytesSample: { 0 })
            #expect(box.count == 1)
        }

        @Test("Environment overrides customize cache, memory, wired limit, and footprint ceiling")
        func envOverridesApply() {
            let cfg = MLXServerMemoryGuard.resolveConfig(
                environment: [
                    "MLX_SERVER_CACHE_LIMIT_GB": "1.5",
                    "MLX_SERVER_MEMORY_LIMIT_GB": "32",
                    "MLX_SERVER_WIRED_LIMIT_GB": "144",
                    "MLX_SERVER_MAX_FOOTPRINT_GB": "40",
                ],
                hostBytes: 512 * gib
            )
            #expect(cfg.cacheLimitBytes == Int(1.5 * Double(gib)))
            #expect(cfg.memoryLimitBytes == 32 * gib)
            #expect(cfg.wiredLimitBytes == 144 * gib)
            #expect(cfg.footprintCeilingBytes == 40 * gib)
        }

        @Test(
            "Classifier escalates on pressure/low-RAM-confirmed compressor segments and before macOS OOM"
        )
        func classifierEscalatesBeforeHostFreeze() {
            let cfg = MLXServerMemoryGuard.Config(
                hostBytes: 512 * gib,
                cacheLimitBytes: 2 * gib,
                memoryLimitBytes: 48 * gib,
                footprintCeilingBytes: 48 * gib
            )

            #expect(
                MLXServerMemoryGuard.classify(
                    snapshot: .init(
                        metalBytes: 18 * gib,
                        physFootprintBytes: 20 * gib,
                        vmPressureLevel: 1,
                        compressorSegmentTotal: 100,
                        compressorSegmentLimit: 1000
                    ),
                    config: cfg
                ) == .ok
            )

            // Updated from bare vmPressureLevel: 1 (with hostAvailableBytes: nil): compressor
            // occupancy alone must not warn without pressure >= 2 or low host available RAM.
            if case .warn = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 520,
                    compressorSegmentLimit: 1000,
                    hostAvailableBytes: 4 * gib
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected .warn at 52% compressor segments with low available RAM")
            }

            if case .critical = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 780,
                    compressorSegmentLimit: 1000,
                    hostAvailableBytes: 4 * gib
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected .critical at 78% compressor segments with low available RAM")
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

            if case .critical(let reason) = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 0,
                    physFootprintBytes: 52 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 0,
                    compressorSegmentLimit: 1000
                ),
                config: cfg
            ) {
                #expect(reason.contains("phys_footprint="))
            } else {
                Issue.record("Expected .critical when kernel phys_footprint exceeds ceiling")
            }

            if case .critical(let reason) = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 50 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 0,
                    compressorSegmentLimit: 1000
                ),
                config: cfg
            ) {
                #expect(reason.contains("metal_footprint="))
            } else {
                Issue.record("Expected .critical when Metal footprint exceeds ceiling")
            }

            if case .warn(let reason) = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 38 * gib,
                    vmPressureLevel: 0,
                    compressorSegmentTotal: 0,
                    compressorSegmentLimit: 1000
                ),
                config: cfg
            ) {
                #expect(reason.contains("metal_footprint="))
            } else {
                Issue.record("Expected .warn when Metal footprint reaches 75% of ceiling")
            }
        }

        @Test(
            "Critical kernel verdict triggers onCritical directly without invoking onWarn or Metal sampler"
        )
        func criticalPathIsLockFreeAndSkipsOnWarn() {
            let cfg = MLXServerMemoryGuard.Config(
                hostBytes: 512 * gib,
                cacheLimitBytes: 2 * gib,
                memoryLimitBytes: 48 * gib,
                footprintCeilingBytes: 48 * gib
            )

            final class FlagBox: @unchecked Sendable {
                var warnCalled = false
                var criticalReason: String?
                var metalSamplerCalled = false
            }
            let box = FlagBox()

            let guardInstance = MLXServerMemoryGuard(
                config: cfg,
                onWarn: { _ in box.warnCalled = true },
                onCritical: { reason in box.criticalReason = reason }
            )

            let verdict = guardInstance.evaluatePollStep(
                kernelSample: {
                    .init(
                        metalBytes: 0,
                        physFootprintBytes: 60 * gib,
                        vmPressureLevel: 1,
                        compressorSegmentTotal: 10,
                        compressorSegmentLimit: 1000
                    )
                },
                metalBytesSample: {
                    box.metalSamplerCalled = true
                    return 0
                }
            )

            if case .critical = verdict {
            } else {
                Issue.record("Expected .critical verdict from kernel phys_footprint")
            }
            #expect(!box.warnCalled)
            #expect(!box.metalSamplerCalled)
            #expect(box.criticalReason?.contains("phys_footprint=") == true)
        }

        #if canImport(Darwin)
        @Test("Darwin proc_pid_rusage reports positive process physical footprint")
        func darwinProcessFootprintReadsLive() {
            let footprint = MLXServerMemoryGuard.readProcessFootprintBytes()
            #expect((footprint ?? 0) > 0)
        }

        @Test("Darwin host_statistics64 reports positive host available RAM")
        func darwinHostAvailableReadsLive() {
            let available = MLXServerMemoryGuard.readHostAvailableBytes()
            #expect((available ?? 0) > 0)
        }
        #endif

        @Test("Dragon 512 GiB host with 73.66% or 86% compressor segments, pressure=1, and 350 GiB available returns .ok")
        func compressorRatioIgnoredWhenPressureNormalAndHostRamAbundant() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)

            // Exact Dragon live state: 73.66% compressor segments, vmPressure=1, 350 GiB free RAM.
            #expect(
                MLXServerMemoryGuard.classify(
                    snapshot: .init(
                        metalBytes: 18 * gib,
                        physFootprintBytes: 20 * gib,
                        vmPressureLevel: 1,
                        compressorSegmentTotal: 1_853_604,
                        compressorSegmentLimit: 2_516_582,
                        hostAvailableBytes: 350 * gib,
                        hostTotalBytes: 512 * gib
                    ),
                    config: cfg
                ) == .ok
            )

            // 86% compressor segments with pressure=1 and 350 GiB free must NOT trigger .critical (_exit(75)).
            #expect(
                MLXServerMemoryGuard.classify(
                    snapshot: .init(
                        metalBytes: 18 * gib,
                        physFootprintBytes: 20 * gib,
                        vmPressureLevel: 1,
                        compressorSegmentTotal: 860,
                        compressorSegmentLimit: 1000,
                        hostAvailableBytes: 350 * gib,
                        hostTotalBytes: 512 * gib
                    ),
                    config: cfg
                ) == .ok
            )

            // 73.66% + vmPressure=2 -> MUST return .warn.
            if case .warn = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    physFootprintBytes: 20 * gib,
                    vmPressureLevel: 2,
                    compressorSegmentTotal: 1_853_604,
                    compressorSegmentLimit: 2_516_582,
                    hostAvailableBytes: 350 * gib,
                    hostTotalBytes: 512 * gib
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected .warn at 73.66% compressor segments when vmPressureLevel=2")
            }

            // 73.66% + vmPressure=1 + low hostAvailableBytes (4 GiB) -> MUST return .warn.
            if case .warn = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    physFootprintBytes: 20 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 1_853_604,
                    compressorSegmentLimit: 2_516_582,
                    hostAvailableBytes: 4 * gib,
                    hostTotalBytes: 512 * gib
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected .warn at 73.66% compressor segments with 4 GiB available RAM")
            }

            // 86% + vmPressure=2 -> MUST return .critical.
            if case .critical = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    physFootprintBytes: 20 * gib,
                    vmPressureLevel: 2,
                    compressorSegmentTotal: 860,
                    compressorSegmentLimit: 1000,
                    hostAvailableBytes: 350 * gib,
                    hostTotalBytes: 512 * gib
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected .critical at 86% compressor segments when vmPressureLevel=2")
            }

            // 86% + vmPressure=1 + low hostAvailableBytes (4 GiB) -> MUST return .critical.
            if case .critical = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    physFootprintBytes: 20 * gib,
                    vmPressureLevel: 1,
                    compressorSegmentTotal: 860,
                    compressorSegmentLimit: 1000,
                    hostAvailableBytes: 4 * gib,
                    hostTotalBytes: 512 * gib
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected .critical at 86% compressor segments with 4 GiB available RAM")
            }

            // Conservative fallback: when both vmPressureLevel and hostAvailableBytes are nil,
            // compressor segment thresholds remain active.
            if case .warn = MLXServerMemoryGuard.classify(
                snapshot: .init(
                    metalBytes: 18 * gib,
                    vmPressureLevel: nil,
                    compressorSegmentTotal: 1_853_604,
                    compressorSegmentLimit: 2_516_582,
                    hostAvailableBytes: nil
                ),
                config: cfg
            ) {
            } else {
                Issue.record("Expected conservative .warn fallback when both signals are nil")
            }
        }
    }
}
