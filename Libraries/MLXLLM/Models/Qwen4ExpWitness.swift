// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI
//
// Qwen4ExpWitness.swift
//
// Public witness aggregator for Qwen4Exp compiled/deferred execution paths
// (Frozen Cross-Band Seam #1 for Band 2 server observability).

import Foundation
import MLXLMCommon

/// Numeric path witness for compiled Qwen4Exp GDN linear-attention blocks
/// (`attn_hc + Qwen35GatedDeltaNet + attn_residual`).
public enum Qwen4ExpCompiledGDNInvocation: Sendable {
    public struct Snapshot: Sendable, Equatable {
        public let compiled: Int
        public let eager: Int

        public init(compiled: Int, eager: Int) {
            self.compiled = compiled
            self.eager = eager
        }
    }

    private static let compiledCounter = Qwen4ExpRelaxedCounter()
    private static let eagerCounter = Qwen4ExpRelaxedCounter()

    static func recordCompiled() {
        compiledCounter.increment()
    }

    static func recordEager() {
        eagerCounter.increment()
    }

    public static func snapshot() -> Snapshot {
        Snapshot(compiled: compiledCounter.load(), eager: eagerCounter.load())
    }

    public static func reset() {
        compiledCounter.reset()
        eagerCounter.reset()
    }

    public static func resetForTesting() {
        reset()
    }
}

/// Unified process-wide snapshot across Qwen4Exp compiled, deferred, and
/// layer-submission execution witnesses.
public enum Qwen4ExpWitness: Sendable {
    public struct Snapshot: Sendable, Equatable {
        public let compiledFFHits: Int
        public let compiledFFBypasses: Int
        public let compiledGDNHits: Int
        public let compiledHCHits: Int
        public let pleDeferredHits: Int
        public let pleEagerFallbacks: Int
        public let layerAsyncSubmits: Int

        public init(
            compiledFFHits: Int,
            compiledFFBypasses: Int,
            compiledGDNHits: Int,
            compiledHCHits: Int,
            pleDeferredHits: Int,
            pleEagerFallbacks: Int,
            layerAsyncSubmits: Int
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

    public static func snapshot() -> Snapshot {
        let ff = Qwen4ExpCompiledFeedforwardInvocation.snapshot()
        let gdn = Qwen4ExpCompiledGDNInvocation.snapshot()
        let hc = Qwen4ExpHyperConnectionCompile.snapshot()
        let ple = Qwen4ExpPLEDeferredInvocation.snapshot()
        let layerAsync = Qwen4ExpLayerSubmissionInvocation.snapshot()
        return Snapshot(
            compiledFFHits: ff.compiled,
            compiledFFBypasses: ff.eager,
            compiledGDNHits: gdn.compiled,
            compiledHCHits: hc.compiled,
            pleDeferredHits: ple.deferred,
            pleEagerFallbacks: ple.eager,
            layerAsyncSubmits: layerAsync
        )
    }
}
