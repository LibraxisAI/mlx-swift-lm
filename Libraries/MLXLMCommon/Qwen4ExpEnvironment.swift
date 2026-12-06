// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import Synchronization

public struct Qwen4ExpFlags: Sendable, Equatable {
    public let bf16Hidden: Bool
    public let gatherQMM: Bool
    public let affineQMV: Bool
    public let affineQMM: Bool
    public let affineInjectPad: Bool
    public let affineQ8WideTile: Bool
    public let affineQ8TokenFloor: Int?
    public let hcHybrid: Bool
    public let hcCompile: Bool
    public let fuseElementwise: Bool
    public let exactRouter: Bool
    public let exactSharedGate: Bool
    public let qmvLogShapes: Bool
    public let qmvForceFast: String?
    public let qmvAnyN: Bool
    public let layerAsync: Bool
    public let layerAsyncDiagnostics: Bool
    public let layerAsyncStride: Int
    public let compiledFeedforward: Bool
    public let fineProfile: FineProfile?
    public let coarseProfile: Bool
    public let fineProfileWarmup: Int
    public let fineProfileInterval: Int
    public let fineProfileMaxWidth: Int
    public let coarseProfileWarmup: Int
    public let coarseProfileInterval: Int

    public enum FineProfile: String, Sendable, Equatable {
        case synchronized = "1"
        case buildOnly = "build"
    }

    public init(environment: [String: String]) {
        func integer(_ key: String, default defaultValue: Int, minimum: Int) -> Int {
            guard let value = environment[key].flatMap(Int.init) else { return defaultValue }
            return max(minimum, value)
        }

        bf16Hidden = Self.isEnabled(environment["DARKBLOOM_QWEN4_BF16_HIDDEN"])
        gatherQMM = Self.isEnabled(environment["DARKBLOOM_QWEN4_GATHER_QMM"])
        affineQMV = Self.isEnabled(environment["DARKBLOOM_QWEN4_AFFINE_QMV"])
        affineQMM = Self.isEnabled(environment["DARKBLOOM_QWEN4_AFFINE_QMM"])
        affineInjectPad = Self.isEnabled(environment["DARKBLOOM_QWEN4_AFFINE_INJECT_PAD"])
        affineQ8WideTile =
            environment["DARKBLOOM_QWEN4_AFFINE_Q8_BM"]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.flatMap(Int.init) == 128
        let q8Floor = environment["DARKBLOOM_QWEN4_AFFINE_Q8_MIN_TOKENS"]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.flatMap(Int.init)
        affineQ8TokenFloor = q8Floor.flatMap { $0 > 0 ? $0 : nil }
        hcHybrid = Self.isEnabled(environment["DARKBLOOM_QWEN4_HC_HYBRID"], trimming: .whitespaces)
        hcCompile = Self.isEnabled(environment["DARKBLOOM_QWEN4_HC_COMPILE"], trimming: .whitespaces)
        fuseElementwise = Self.isEnabled(environment["DARKBLOOM_QWEN4_FUSE_ELEMENTWISE"], trimming: [])
        exactRouter = environment["DARKBLOOM_QWEN4_EXACT_ROUTER"] != "0"
        exactSharedGate = environment["DARKBLOOM_QWEN4_EXACT_SHARED_GATE"] != "0"
        qmvLogShapes = environment["DARKBLOOM_QWEN4_QMV_LOG_SHAPES"] == "1"
        qmvForceFast = environment["DARKBLOOM_QWEN4_QMV_FORCE_FAST"]
        qmvAnyN = environment["DARKBLOOM_QWEN4_QMV_ANY_N"] != "0"
        layerAsync = environment["DARKBLOOM_QWEN4_LAYER_ASYNC", default: "1"] == "1"
        layerAsyncDiagnostics = environment["DARKBLOOM_QWEN4_LAYER_ASYNC_DIAGNOSTICS"] == "1"
        layerAsyncStride = integer("DARKBLOOM_QWEN4_LAYER_ASYNC_STRIDE", default: 1, minimum: 1)
        compiledFeedforward = Self.isEnabled(environment["DARKBLOOM_QWEN4_COMPILED_FEEDFORWARD"])
        let fine = environment["DARKBLOOM_QWEN4_DECODE_PROFILE"].flatMap(FineProfile.init(rawValue:))
        fineProfile = fine
        coarseProfile = environment["DARKBLOOM_QWEN4_DECODE_COARSE_PROFILE"] == "1" && fine == nil
        fineProfileWarmup = integer("DARKBLOOM_QWEN4_DECODE_PROFILE_WARMUP", default: 8, minimum: 0)
        fineProfileInterval = integer("DARKBLOOM_QWEN4_DECODE_PROFILE_INTERVAL", default: 16, minimum: 1)
        fineProfileMaxWidth = integer("DARKBLOOM_QWEN4_DECODE_PROFILE_MAX_WIDTH", default: 1, minimum: 1)
        coarseProfileWarmup = integer("DARKBLOOM_QWEN4_DECODE_COARSE_PROFILE_WARMUP", default: 8, minimum: 0)
        coarseProfileInterval = integer("DARKBLOOM_QWEN4_DECODE_COARSE_PROFILE_INTERVAL", default: 16, minimum: 1)
    }

    package static func isEnabled(
        _ raw: String?, trimming: CharacterSet = .whitespacesAndNewlines
    ) -> Bool {
        switch raw?.trimmingCharacters(in: trimming).lowercased() {
        case "0", "false", "no", "off": return false
        default: return true
        }
    }
}

package final class Qwen4ExpEnvironmentBox: Sendable {
    let snapshot: [String: String]
    package let flags: Qwen4ExpFlags
    package let generation: UInt64

    init(generation: UInt64) {
        let snapshot = ProcessInfo.processInfo.environment
        self.snapshot = snapshot
        self.flags = Qwen4ExpFlags(environment: snapshot)
        self.generation = generation
    }
}

public enum Qwen4ExpEnvironment: Sendable {
    private static let refreshLock = NSLock()
    // All accesses are guarded by refreshLock on the deployment-floor path.
    nonisolated(unsafe) private static var fallback: Qwen4ExpEnvironmentBox?

    @available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)
    private enum AtomicStore {
        static let pointer = Atomic<UInt>(retainedPointer(Qwen4ExpEnvironmentBox(generation: 0)))

        static func retainedPointer(_ box: Qwen4ExpEnvironmentBox) -> UInt {
            // Refresh is test-only. Keep published boxes alive so a reader can
            // safely retain an old box after another thread replaces its pointer.
            UInt(bitPattern: Unmanaged.passRetained(box).toOpaque())
        }

        static var current: Qwen4ExpEnvironmentBox {
            let raw = pointer.load(ordering: .acquiring)
            return Unmanaged<Qwen4ExpEnvironmentBox>
                .fromOpaque(UnsafeRawPointer(bitPattern: raw)!).takeUnretainedValue()
        }
    }

    package static var current: Qwen4ExpEnvironmentBox {
        if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, *) {
            return AtomicStore.current
        }
        return refreshLock.withLock {
            if let fallback { return fallback }
            let initial = Qwen4ExpEnvironmentBox(generation: 0)
            fallback = initial
            return initial
        }
    }

    public static var snapshot: [String: String] { current.snapshot }
    public static var flags: Qwen4ExpFlags { current.flags }
    public static var generation: UInt64 { current.generation }

    /// Re-read the process environment and publish a new generation.
    public static func refresh() {
        refreshLock.withLock {
            if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, *) {
                let box = Qwen4ExpEnvironmentBox(generation: AtomicStore.current.generation &+ 1)
                AtomicStore.pointer.store(AtomicStore.retainedPointer(box), ordering: .releasing)
            } else {
                fallback = Qwen4ExpEnvironmentBox(generation: (fallback?.generation ?? 0) &+ 1)
            }
        }
    }
}
