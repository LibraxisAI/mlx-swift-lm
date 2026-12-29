// Copyright © 2026 Apple Inc.

import Dispatch

/// Runs one generation's blocking work outside Swift's cooperative pool.
actor GenerationWorker {
    private nonisolated let queue = DispatchSerialQueue(
        label: "ml-explore.mlx-swift-lm.generation")

    nonisolated var unownedExecutor: UnownedSerialExecutor {
        queue.asUnownedSerialExecutor()
    }

    // Keep evaluation on this executor, including after an async checkpoint.
    func run<R: Sendable>(_ body: @Sendable (isolated GenerationWorker) async -> R) async -> R {
        await body(self)
    }
}
