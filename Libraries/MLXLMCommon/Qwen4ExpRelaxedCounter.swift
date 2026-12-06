import Foundation
import Synchronization

/// Numeric telemetry. Each counter is independent of every other counter.
package final class Qwen4ExpRelaxedCounter: Sendable {
    private protocol Storage: Sendable {
        func add(_ amount: Int) -> Int
        func load() -> Int
        func reset()
    }

    @available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)
    private final class AtomicStorage: Storage {
        let value = Atomic<Int>(0)

        func add(_ amount: Int) -> Int { value.wrappingAdd(amount, ordering: .relaxed).newValue }
        func load() -> Int { value.load(ordering: .relaxed) }
        func reset() { value.store(0, ordering: .relaxed) }
    }

    private final class LockedStorage: Storage {
        private let lock = NSLock()
        // The lock guards every access, including reads and resets.
        nonisolated(unsafe) private var value = 0

        func add(_ amount: Int) -> Int {
            lock.withLock {
                value &+= amount
                return value
            }
        }

        func load() -> Int { lock.withLock { value } }
        func reset() { lock.withLock { value = 0 } }
    }

    private let storage: any Storage

    package init() {
        if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, *) {
            storage = AtomicStorage()
        } else {
            storage = LockedStorage()
        }
    }

    @discardableResult
    package func increment() -> Int { add(1) }

    @discardableResult
    package func add(_ amount: Int) -> Int { storage.add(amount) }

    package func load() -> Int { storage.load() }
    package func reset() { storage.reset() }
}
