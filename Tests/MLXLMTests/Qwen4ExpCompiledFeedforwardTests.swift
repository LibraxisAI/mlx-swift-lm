import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

@Suite("Qwen4Exp compiled feedforward & lock-free flags", .serialized)
struct Qwen4ExpCompiledFeedforwardTests {
    @Test(
        "admits serial T=1, rectangular MTP T=2...6, and batched B=2...maximumCandidateRows T=1 only"
    )
    func shapeAdmissionBounds() {
        for width in 1 ... 6 {
            #expect(Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: 1, width: width))
        }
        #expect(!Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: 1, width: 7))
        #expect(!Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: 1, width: 0))

        for rows in 2 ... CBv2Qwen4BatchPolicy.maximumCandidateRows {
            #expect(Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: rows, width: 1))
            #expect(!Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: rows, width: 2))
        }
        #expect(
            !Qwen4ExpCompiledFeedforwardCache.admitsShape(
                rows: CBv2Qwen4BatchPolicy.maximumCandidateRows + 1, width: 1))
    }

    @Test("Qwen4ExpFlags and refresh advance generation and parse stride / compile toggles")
    func environmentFlagsAndRefresh() {
        let beforeGen = Qwen4ExpEnvironment.generation
        let custom = Qwen4ExpFlags(environment: [
            "DARKBLOOM_QWEN4_COMPILED_FEEDFORWARD": "0",
            "DARKBLOOM_QWEN4_EXACT_ROUTER": "0",
            "DARKBLOOM_QWEN4_LAYER_ASYNC_STRIDE": "4",
            "DARKBLOOM_QWEN4_DECODE_COARSE_PROFILE": "1",
        ])
        #expect(!custom.compiledFeedforward)
        #expect(!custom.exactRouter)
        #expect(custom.layerAsyncStride == 4)
        #expect(custom.coarseProfile)
        #expect(custom.fineProfile == nil)

        let invalidStride = Qwen4ExpFlags(environment: [
            "DARKBLOOM_QWEN4_LAYER_ASYNC_STRIDE": "-3"
        ])
        #expect(invalidStride.layerAsyncStride == 1)

        Qwen4ExpEnvironment.refresh()
        #expect(Qwen4ExpEnvironment.generation == beforeGen + 1)
    }

    @Test("Qwen4ExpRelaxedCounter increments and resets accurately")
    func relaxedCounterOperations() {
        let counter = Qwen4ExpRelaxedCounter()
        #expect(counter.load() == 0)
        #expect(counter.increment() == 1)
        #expect(counter.add(4) == 5)
        #expect(counter.load() == 5)
        counter.reset()
        #expect(counter.load() == 0)
    }
}
