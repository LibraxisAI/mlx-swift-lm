import Foundation
import Synchronization

private protocol CounterStorage: Sendable {
    func add(_ delta: Int) -> Int
    func load() -> Int
    func reset()
}

@available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)
private final class AtomicCounterStorage: CounterStorage {
    private let value = Atomic<Int>(0)

    func add(_ delta: Int) -> Int { value.wrappingAdd(delta, ordering: .relaxed).newValue }
    func load() -> Int { value.load(ordering: .relaxed) }
    func reset() { value.store(0, ordering: .relaxed) }
}

private final class LockedCounterStorage: CounterStorage {
    private let lock = NSLock()
    // Every access is protected by lock on the deployment-floor fallback.
    nonisolated(unsafe) private var value = 0

    func add(_ delta: Int) -> Int {
        lock.withLock {
            value &+= delta
            return value
        }
    }

    func load() -> Int { lock.withLock { value } }
    func reset() { lock.withLock { value = 0 } }
}

public struct Qwen4ExpRelaxedCounter: Sendable {
    private let storage: any CounterStorage

    public init() {
        if #available(macOS 15, iOS 18, tvOS 18, visionOS 2, *) {
            storage = AtomicCounterStorage()
        } else {
            storage = LockedCounterStorage()
        }
    }

    @discardableResult public func increment() -> Int { add(1) }
    @discardableResult public func add(_ delta: Int) -> Int { storage.add(delta) }
    public func load() -> Int { storage.load() }
    public func reset() { storage.reset() }
}
