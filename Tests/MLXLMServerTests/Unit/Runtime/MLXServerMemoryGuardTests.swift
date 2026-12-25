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
            let snap = MLXServerMemoryGuard.Snapshot(
                metalBytes: 18 * gib,
                physFootprintBytes: 20 * gib,
                vmPressureLevel: 1,
                compressorSegmentTotal: 750,
                compressorSegmentLimit: 1000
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
            "Classifier escalates to warn at 50% compressor segments or pressure=2 and critical before macOS OOM"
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

        private func dragonSnapshot(
            minorCompact: Int? = 2_000_000, empty: Int = 0,
            pages: Int?, pageLimit: Int? = 40_265_312
        ) -> MLXServerMemoryGuard.Snapshot {
            .init(
                metalBytes: 0, physFootprintBytes: 20 * gib, vmPressureLevel: 1,
                compressorSegmentTotal: 2_359_419, compressorSegmentLimit: 2_516_582,
                compressorSegmentMinorCompact: minorCompact, compressorSegmentEmpty: empty,
                compressorPagesCompressed: pages, compressorPagesCompressedLimit: pageLimit
            )
        }

        @Test("Sparse minorcompact segments on Dragon stay below the warning threshold")
        func sparseMinorCompact() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            let snap = dragonSnapshot(minorCompact: 2_342_767, pages: 100_000)
            #expect(snap.activeCompressorSegments == 16_652)
            #expect((snap.compressorSegmentRatio ?? 1) < 0.01)
            #expect(MLXServerMemoryGuard.classify(snapshot: snap, config: cfg) == .ok)

            let guardInstance = MLXServerMemoryGuard(
                config: cfg, onWarn: { _ in }, onCritical: { _ in })
            let verdict = guardInstance.evaluatePollStep(
                kernelSample: { snap }, metalBytesSample: { 18 * gib })
            #expect(verdict == .ok)
            let recorded = guardInstance.lastObservation.snapshot
            #expect(recorded?.metalBytes == 18 * gib)
            #expect(recorded?.compressorSegmentRatio == snap.compressorSegmentRatio)
            #expect(recorded?.compressorSegmentEmpty == 0)
        }

        @Test("Partially occupied minorcompact segments still trigger critical pressure")
        func minorCompactOccupancyFloor() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            let snap = dragonSnapshot(pages: 36_000_000)
            #expect(snap.activeCompressorSegments == 2_250_000)
            #expect(snap.compressorSegmentRatio == 36_000_000.0 / 40_265_312)
            #expect(
                MLXServerMemoryGuard.classify(snapshot: snap, config: cfg).wireName == "critical")
        }

        @Test("Missing or invalid page counters prevent a minorcompact discount")
        func missingOccupancyFailsClosed() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            for snap in [
                dragonSnapshot(pages: nil),
                dragonSnapshot(pages: -1),
                dragonSnapshot(pages: 100_000, pageLimit: nil),
                dragonSnapshot(pages: 100_000, pageLimit: 0),
                dragonSnapshot(pages: 100_000, pageLimit: -1),
            ] {
                #expect(snap.activeCompressorSegments == 2_359_419)
                #expect(snap.compressorSegmentRatio == 2_359_419.0 / 2_516_582)
                #expect(
                    MLXServerMemoryGuard.classify(snapshot: snap, config: cfg).wireName
                        == "critical")
            }
        }

        @Test("Empty segments stay excluded even without page counters or with a stale high floor")
        func emptySegmentsExcluded() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            for snap in [
                dragonSnapshot(minorCompact: nil, empty: 2_000_000, pages: nil),
                dragonSnapshot(empty: 2_000_000, pages: nil),
                dragonSnapshot(empty: 2_000_000, pages: 36_000_000),
            ] {
                #expect(snap.activeCompressorSegments == 359_419)
                #expect(snap.compressorSegmentRatio == 359_419.0 / 2_516_582)
                #expect(MLXServerMemoryGuard.classify(snapshot: snap, config: cfg) == .ok)
            }
        }

        @Test("Only the segment count rounds up at the critical threshold")
        func fractionalOccupancy() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            let snap = MLXServerMemoryGuard.Snapshot(
                metalBytes: 0, vmPressureLevel: 1,
                compressorSegmentTotal: 100, compressorSegmentLimit: 100,
                compressorSegmentMinorCompact: 90,
                compressorPagesCompressed: 849, compressorPagesCompressedLimit: 1000)
            #expect(snap.activeCompressorSegments == 85)
            #expect(abs((snap.compressorSegmentRatio ?? 0) - 0.849) < 1e-12)
            #expect(MLXServerMemoryGuard.classify(snapshot: snap, config: cfg).wireName == "warn")
        }

        @Test("A missing or invalid segment limit preserves the nonempty count without a ratio")
        func invalidSegmentLimit() {
            for limit in [nil, 0, -1] {
                let snap = MLXServerMemoryGuard.Snapshot(
                    metalBytes: 0, vmPressureLevel: 1,
                    compressorSegmentTotal: 100, compressorSegmentLimit: limit,
                    compressorSegmentMinorCompact: 50, compressorSegmentEmpty: 10,
                    compressorPagesCompressed: 0, compressorPagesCompressedLimit: 1000)
                #expect(snap.activeCompressorSegments == 90)
                #expect(snap.compressorSegmentRatio == nil)
            }
        }

        @Test("Minorcompact discounts clamp at zero and preserve pressure outside the queue")
        func minorCompactBounds() {
            let cfg = MLXServerMemoryGuard.resolveConfig(environment: [:], hostBytes: 512 * gib)
            let clamped = MLXServerMemoryGuard.Snapshot(
                metalBytes: 0, vmPressureLevel: 1,
                compressorSegmentTotal: 100, compressorSegmentLimit: 1000,
                compressorSegmentMinorCompact: 200,
                compressorPagesCompressed: 0, compressorPagesCompressedLimit: 1000)
            #expect(clamped.activeCompressorSegments == 0)
            #expect(clamped.compressorSegmentRatio == 0.0)

            let realPressure = MLXServerMemoryGuard.Snapshot(
                metalBytes: 0, vmPressureLevel: 1,
                compressorSegmentTotal: 950, compressorSegmentLimit: 1000,
                compressorSegmentMinorCompact: 50,
                compressorPagesCompressed: 100, compressorPagesCompressedLimit: 1000)
            #expect(realPressure.activeCompressorSegments == 900)
            #expect(
                MLXServerMemoryGuard.classify(snapshot: realPressure, config: cfg).wireName
                    == "critical")
        }

        #if canImport(Darwin)
        @Test("Darwin kernel sampling reads empty segments and compressed page counters")
        func darwinCompressorCountersReadLive() throws {
            let snap = MLXServerMemoryGuard.sampleKernelSnapshot()
            let empty = try #require(snap.compressorSegmentEmpty)
            let pages = try #require(snap.compressorPagesCompressed)
            let limit = try #require(snap.compressorPagesCompressedLimit)
            #expect(empty >= 0)
            #expect(pages >= 0)
            #expect(limit > 0)
        }

        @Test("Darwin proc_pid_rusage reports positive process physical footprint")
        func darwinProcessFootprintReadsLive() {
            let footprint = MLXServerMemoryGuard.readProcessFootprintBytes()
            #expect((footprint ?? 0) > 0)
        }
        #endif
    }
}
