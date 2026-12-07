// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen4ExpZeroSyncAndFoundryTests: XCTestCase {
    func testPositionCertificateTaskLocalRestoresPreviousValue() {
        XCTAssertEqual(CBv2Qwen4PositionCertificate.current, .unknown)
        CBv2Qwen4PositionCertificate.withValue(.canonicalText) {
            XCTAssertEqual(CBv2Qwen4PositionCertificate.current, .canonicalText)
        }
        XCTAssertEqual(CBv2Qwen4PositionCertificate.current, .unknown)
    }

    func testFoundrySidecarSupportsNestedAndFlatFormatsAndRejectsConflicts() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("lbrx-foundry-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Absent files -> standard HF checkpoint (nil sidecar).
        XCTAssertNil(try Qwen4ExpFoundrySidecar.load(from: tmp))

        // Nested §3.4 lbrx_foundry.json format.
        let nested = """
        {
          "schema": "libraxis.foundry.v1",
          "prefused": {
            "moe_gate_up": true,
            "gdn_in_proj": true,
            "qsa_qkv_indexer": false,
            "mtp_fc": false,
            "ple_dedup_sidecar": false,
            "frspec_vocab_file": "mtp_frspec_ids.safetensors"
          }
        }
        """
        let sidecarURL = tmp.appendingPathComponent("lbrx_foundry.json")
        try Data(nested.utf8).write(to: sidecarURL)
        let loaded = try XCTUnwrap(try Qwen4ExpFoundrySidecar.load(from: tmp))
        XCTAssertTrue(loaded.moeGateUp)
        XCTAssertTrue(loaded.gdnInProj)
        XCTAssertFalse(loaded.qsaQKVIndexer)
        XCTAssertEqual(loaded.frspecVocabFile, "mtp_frspec_ids.safetensors")

        // Disagreeing config.json["lbrx_prefused"] must fail closed.
        let conflictingConfig = """
        {
          "lbrx_prefused": {
            "schema": "libraxis.foundry.v1",
            "moe_gate_up": false,
            "gdn_in_proj": true
          }
        }
        """
        try Data(conflictingConfig.utf8).write(to: tmp.appendingPathComponent("config.json"))
        XCTAssertThrowsError(try Qwen4ExpFoundrySidecar.load(from: tmp))

        // Reserved mtp_fc: true must fail closed.
        try? FileManager.default.removeItem(at: tmp.appendingPathComponent("config.json"))
        let badMTP = """
        {
          "schema": "libraxis.foundry.v1",
          "prefused": { "mtp_fc": true }
        }
        """
        try Data(badMTP.utf8).write(to: sidecarURL)
        XCTAssertThrowsError(try Qwen4ExpFoundrySidecar.load(from: tmp))
    }

    func testCompiledGDNWitnessResetsAndSnapshotsCleanly() {
        Qwen4ExpCompiledGDNInvocation.resetForTesting()
        let before = Qwen4ExpWitness.snapshot()
        XCTAssertEqual(before.compiledGDNHits, 0)
        Qwen4ExpCompiledGDNInvocation.recordCompiled()
        let after = Qwen4ExpWitness.snapshot()
        XCTAssertEqual(after.compiledGDNHits, 1)
        Qwen4ExpCompiledGDNInvocation.resetForTesting()
    }
}
