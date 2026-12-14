// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4FrontierBand2Tests: XCTestCase {
    func testPLEResidencyAutoAndExplicitPolicy() {
        let ram128GiB: UInt64 = 128 * 1024 * 1024 * 1024
        let ple12GiB: UInt64 = 12 * 1024 * 1024 * 1024
        let ple48GiB: UInt64 = 48 * 1024 * 1024 * 1024

        // Unset preserves historical mmap=true behavior
        XCTAssertTrue(
            Qwen4ExpPLEResidency.shouldUseMmap(
                estimatedPLEBytes: ple12GiB,
                physicalMemoryBytes: ram128GiB,
                explicitFlag: nil
            )
        )

        // Explicit 0/false/off -> resident (mmap=false)
        for raw in ["0", "false", "no", "off", " FALSE "] {
            XCTAssertFalse(
                Qwen4ExpPLEResidency.shouldUseMmap(
                    estimatedPLEBytes: ple48GiB,
                    physicalMemoryBytes: ram128GiB,
                    explicitFlag: raw
                )
            )
        }

        // Explicit 1/true/on -> mmap=true
        for raw in ["1", "true", "yes", "on"] {
            XCTAssertTrue(
                Qwen4ExpPLEResidency.shouldUseMmap(
                    estimatedPLEBytes: ple12GiB,
                    physicalMemoryBytes: ram128GiB,
                    explicitFlag: raw
                )
            )
        }

        // auto: <= 25% of physical RAM stays resident; > 25% or unknown uses mmap
        XCTAssertFalse(
            Qwen4ExpPLEResidency.shouldUseMmap(
                estimatedPLEBytes: ple12GiB,
                physicalMemoryBytes: ram128GiB,
                explicitFlag: "auto"
            )
        )
        XCTAssertTrue(
            Qwen4ExpPLEResidency.shouldUseMmap(
                estimatedPLEBytes: ple48GiB,
                physicalMemoryBytes: ram128GiB,
                explicitFlag: "auto"
            )
        )
        XCTAssertTrue(
            Qwen4ExpPLEResidency.shouldUseMmap(
                estimatedPLEBytes: nil,
                physicalMemoryBytes: ram128GiB,
                explicitFlag: "auto"
            )
        )
    }

    func testExplicitResidentOffloadFallsBackToMmapForMonolithicSidecar() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-sidecar-guard-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let configJSON = #"{"mlx_lm_extra_tensors":{"ngram_file":"ngram-table.safetensors"}}"#
        try Data(configJSON.utf8).write(to: dir.appendingPathComponent("config.json"))

        let headerJSON = #"{"ngram.weight":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#
        let headerData = Data(headerJSON.utf8)
        var lengthLE = UInt64(headerData.count).littleEndian
        var blob = Data(bytes: &lengthLE, count: MemoryLayout<UInt64>.size)
        blob.append(headerData)
        blob.append(Data(count: 16))
        try blob.write(to: dir.appendingPathComponent("ngram-table.safetensors"))

        // Monolithic sidecar checkpoints (e.g. Qwen3.8-Flash) have no resident shard tensors;
        // explicit DARKBLOOM_QWEN4_PLE_SSD_OFFLOAD=0 must fall back to mmap instead of crashing.
        XCTAssertTrue(
            Qwen4ExpPLEResidency.resolveUseMmap(
                directory: dir,
                physicalMemoryBytes: 512 * 1024 * 1024 * 1024,
                explicitFlag: "0"
            )
        )
    }

    func testBatchedQSARowPositionValidationBounds() {
        for b in 1 ... CBv2Qwen4BatchPolicy.maximumCandidateRows {
            let validated = Qwen4ExpBatchedQSA.validatedRowPositions(nil, batch: b, length: 4)
            XCTAssertEqual(validated?.count, b)
        }
        XCTAssertNil(
            Qwen4ExpBatchedQSA.validatedRowPositions(
                nil, batch: CBv2Qwen4BatchPolicy.maximumCandidateRows + 1, length: 4))
    }

    func testLayerSubmissionPerBatchCounters() {
        Qwen4ExpLayerSubmissionInvocation.resetForTesting()
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot(), 0)
        Qwen4ExpLayerSubmissionInvocation.record(batchSize: 1, width: 2)
        Qwen4ExpLayerSubmissionInvocation.record(batchSize: 3, width: 1)
        Qwen4ExpLayerSubmissionInvocation.record(batchSize: 3, width: 1)
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot(), 3)
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot(batchSize: 1), 1)
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot(batchSize: 3), 2)
        Qwen4ExpLayerSubmissionInvocation.resetForTesting()
    }
}
