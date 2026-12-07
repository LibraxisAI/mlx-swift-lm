// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import Synchronization

public enum Qwen4ExpFineProfileMode: Sendable, Equatable {
    case synchronized, buildOnly
}

public struct Qwen4ExpFlags: Sendable, Equatable {
    public let compiledFeedforward: Bool
    public let exactRouter: Bool
    public let exactSharedGate: Bool
    public let bf16Hidden: Bool
    public let fuseElementwise: Bool
    public let affineQMM: Bool
    public let gatherQMM: Bool
    public let affineQMV: Bool
    public let injectPad: Bool
    public let q8TileM: Int
    public let q8Floor: Int
    public let logShapes: Bool
    public let qmvAnyN: Bool
    public let qmvForceFast: String?
    public let hcCompile: Bool
    public let hcHybrid: Bool
    public let layerAsync: Bool
    public let layerAsyncStride: Int
    public let layerAsyncDiagnostics: Bool
    public let pleVerifyDeferred: Bool
    public let mtpEarlySubmit: Bool
    public let qsaStaticUnion: Bool
    public let fastRMSNorm: Bool
    public let compiledGDN: Bool
    public let mtpCompiledHead: Bool
    public let mtpFRSpec: Bool
    public let mtpHistoryCacheOnly: Bool
    public let bufferDonation: Bool

    public let fineProfile: Qwen4ExpFineProfileMode?
    public let coarseProfile: Bool
    public let profileWarmup: Int
    public let profileInterval: Int
    public let coarseProfileWarmup: Int
    public let coarseProfileInterval: Int
    public let profileMaxWidth: Int

    public init(environment: [String: String]) {
        func raw(_ key: String) -> String? { environment["DARKBLOOM_QWEN4_" + key] }
        func enabled(_ key: String, trim: CharacterSet = .whitespacesAndNewlines) -> Bool {
            guard let value = raw(key) else { return true }
            return !["0", "false", "no", "off"].contains(
                value.trimmingCharacters(in: trim).lowercased())
        }
        func integer(_ key: String) -> Int? {
            raw(key).flatMap { Int($0.trimmingCharacters(in: .whitespacesAndNewlines)) }
        }

        func profileInteger(_ key: String, default fallback: Int, minimum: Int) -> Int {
            max(minimum, raw(key).flatMap(Int.init) ?? fallback)
        }
        switch raw("DECODE_PROFILE") {
        case "1": fineProfile = .synchronized
        case "build": fineProfile = .buildOnly
        default: fineProfile = nil
        }
        coarseProfile = fineProfile == nil && raw("DECODE_COARSE_PROFILE") == "1"
        profileWarmup = profileInteger("DECODE_PROFILE_WARMUP", default: 8, minimum: 0)
        profileInterval = profileInteger("DECODE_PROFILE_INTERVAL", default: 16, minimum: 1)
        coarseProfileWarmup = profileInteger("DECODE_COARSE_PROFILE_WARMUP", default: 8, minimum: 0)
        coarseProfileInterval = profileInteger("DECODE_COARSE_PROFILE_INTERVAL", default: 16, minimum: 1)
        profileMaxWidth = profileInteger("DECODE_PROFILE_MAX_WIDTH", default: 1, minimum: 1)

        compiledFeedforward = enabled("COMPILED_FEEDFORWARD")
        exactRouter = raw("EXACT_ROUTER") != "0"
        exactSharedGate = raw("EXACT_SHARED_GATE") != "0"
        bf16Hidden = enabled("BF16_HIDDEN")
        fuseElementwise = enabled("FUSE_ELEMENTWISE", trim: CharacterSet())
        affineQMM = enabled("AFFINE_QMM")
        gatherQMM = enabled("GATHER_QMM")
        affineQMV = enabled("AFFINE_QMV")
        injectPad = enabled("AFFINE_INJECT_PAD")
        q8TileM = integer("AFFINE_Q8_BM") == 128 ? 128 : 64
        if let floor = integer("AFFINE_Q8_MIN_TOKENS"), floor > 0 {
            q8Floor = floor
        } else {
            q8Floor = q8TileM == 128 ? 8192 : 16384
        }
        logShapes = raw("QMV_LOG_SHAPES") == "1"
        qmvAnyN = raw("QMV_ANY_N") != "0"
        qmvForceFast = raw("QMV_FORCE_FAST")
        hcCompile = enabled("HC_COMPILE", trim: .whitespaces)
        hcHybrid = enabled("HC_HYBRID", trim: .whitespaces)
        layerAsync = (raw("LAYER_ASYNC") ?? "1") == "1"
        // Default unchained stride coarsened past PLE layer 1 (matches fullAttentionInterval=4).
        layerAsyncStride = max(1, integer("LAYER_ASYNC_STRIDE") ?? 4)
        layerAsyncDiagnostics = raw("LAYER_ASYNC_DIAGNOSTICS") == "1"
        pleVerifyDeferred = enabled("PLE_VERIFY_DEFERRED")
        mtpEarlySubmit = enabled("MTP_EARLY_SUBMIT")
        qsaStaticUnion = enabled("QSA_STATIC_UNION")
        fastRMSNorm = enabled("FAST_RMSNORM")
        compiledGDN = enabled("COMPILED_GDN")
        mtpCompiledHead = enabled("MTP_COMPILED_HEAD")
        mtpFRSpec = enabled("MTP_FRSPEC")
        mtpHistoryCacheOnly = enabled("MTP_HISTORY_CACHE_ONLY")
        bufferDonation = enabled("BUFFER_DONATION")
    }
}

private final class Qwen4ExpEnvironmentBox: Sendable {
    let snapshot: [String: String]
    let flags: Qwen4ExpFlags
    let generation: UInt64

    init(generation: UInt64) {
        snapshot = ProcessInfo.processInfo.environment
        flags = Qwen4ExpFlags(environment: snapshot)
        self.generation = generation
    }
}

public enum Qwen4ExpEnvironment: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var fallback = Qwen4ExpEnvironmentBox(generation: 0)

    @available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)
    private static let pointer = Atomic<UInt>(retainedAddress(Qwen4ExpEnvironmentBox(generation: 0)))

    // Boxes are immortal so a reader can dereference its address during a rare test refresh.
    private static func retainedAddress(_ box: Qwen4ExpEnvironmentBox) -> UInt {
        UInt(bitPattern: Unmanaged.passRetained(box).toOpaque())
    }

    @available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)
    private static var atomicBox: Qwen4ExpEnvironmentBox {
        let address = UnsafeRawPointer(bitPattern: pointer.load(ordering: .acquiring))!
        return Unmanaged<Qwen4ExpEnvironmentBox>.fromOpaque(address).takeUnretainedValue()
    }

    private static var box: Qwen4ExpEnvironmentBox {
        if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, *) {
            return atomicBox
        }
        return lock.withLock { fallback }
    }

    public static var snapshot: [String: String] { box.snapshot }
    public static var flags: Qwen4ExpFlags { box.flags }
    public static var generation: UInt64 { box.generation }

    public static func flags(for environment: [String: String]?) -> Qwen4ExpFlags {
        environment.map(Qwen4ExpFlags.init(environment:)) ?? flags
    }

    public static func refresh() {
        lock.withLock {
            if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, *) {
                let fresh = Qwen4ExpEnvironmentBox(generation: atomicBox.generation &+ 1)
                pointer.store(retainedAddress(fresh), ordering: .releasing)
            } else {
                fallback = Qwen4ExpEnvironmentBox(generation: fallback.generation &+ 1)
            }
        }
    }
}
