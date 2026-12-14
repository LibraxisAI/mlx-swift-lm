import Foundation
import MLX
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

/// Qualifies B=5 batched QSA preconditions without raising the server default.
/// CLI still uses `maxConcurrency ?? 4`; `MLX_SERVER_MAX_CONCURRENCY=5` is the opt-in.
final class Qwen4FifthLaneTests: XCTestCase {
    private let expertsPerToken = 10
    private let sortCliff = 64

    func testLanesOneThroughFourRemainAdmitted() {
        for batch in 1 ... 4 {
            XCTAssertEqual(
                Qwen4ExpBatchedQSA.validatedRowPositions(nil, batch: batch, length: 4)?.count,
                batch)
        }
    }

    func testFifthLaneAdmitsFiveSequenceLengths() {
        XCTAssertEqual(CBv2Qwen4BatchPolicy.maximumCandidateRows, 5)
        for length in [1, 2, 3, 4, 8] {
            let validated = Qwen4ExpBatchedQSA.validatedRowPositions(
                nil, batch: 5, length: length)
            XCTAssertEqual(validated?.count, 5, "B=5 length=\(length)")
        }
    }

    func testSixthLaneStaysOutsideTheCeiling() {
        XCTAssertNil(
            Qwen4ExpBatchedQSA.validatedRowPositions(
                nil, batch: CBv2Qwen4BatchPolicy.maximumCandidateRows + 1, length: 4))
        XCTAssertNil(Qwen4ExpBatchedQSA.validatedRowPositions(nil, batch: 0, length: 4))
        XCTAssertNil(Qwen4ExpBatchedQSA.validatedRowPositions(nil, batch: 5, length: 0))
    }

    func testFifthLaneKeepsPerRowMRopeSlices() throws {
        // 3 planes × 5 rows × length 2, distinct per-row values.
        var values: [Int32] = []
        values.reserveCapacity(30)
        for plane in 0 ..< 3 {
            for row in 0 ..< 5 {
                values.append(Int32(plane * 100 + row * 10 + 1))
                values.append(Int32(plane * 100 + row * 10 + 2))
            }
        }
        let positions = MLXArray(values, [3, 5, 2])
        let kinds = [false, true, false, true, false]
        try CBv2Qwen4PositionScope.withExplicitRows(kinds) {
            let validated = try XCTUnwrap(
                Qwen4ExpBatchedQSA.validatedRowPositions(positions, batch: 5, length: 2))
            XCTAssertEqual(validated.count, 5)
            for row in 0 ..< 5 {
                if kinds[row] {
                    let slice = try XCTUnwrap(validated[row])
                    XCTAssertEqual(slice.shape, [3, 1, 2])
                    XCTAssertEqual(
                        slice.asArray(Int32.self),
                        [
                            Int32(row * 10 + 1), Int32(row * 10 + 2),
                            Int32(100 + row * 10 + 1), Int32(100 + row * 10 + 2),
                            Int32(200 + row * 10 + 1), Int32(200 + row * 10 + 2),
                        ])
                } else {
                    XCTAssertNil(validated[row])
                }
            }
        }
    }

    func testMoeDispatchStaysBelowSortAndKernelCliffs() {
        let assignments = CBv2Qwen4BatchPolicy.maximumCandidateRows * expertsPerToken
        XCTAssertEqual(assignments, 50)
        XCTAssertLessThan(assignments, sortCliff)
        XCTAssertLessThan(assignments, Qwen4ExpAffineQMV.maxAssignments)
        XCTAssertLessThan(assignments, Qwen4ExpGatherQMM.minAssignments)
        XCTAssertGreaterThanOrEqual(7 * expertsPerToken, sortCliff)
        XCTAssertGreaterThanOrEqual(8 * expertsPerToken, sortCliff)
        XCTAssertLessThan(4 * expertsPerToken, sortCliff)
    }

    func testCompiledDecodeShapesAdmitFifthLaneAtWidthOneOnly() {
        XCTAssertTrue(Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: 5, width: 1))
        XCTAssertFalse(Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: 5, width: 2))
        XCTAssertFalse(
            Qwen4ExpCompiledFeedforwardCache.admitsShape(
                rows: CBv2Qwen4BatchPolicy.maximumCandidateRows + 1, width: 1))
        XCTAssertTrue(Qwen4ExpCompiledLinearAttentionCache.admitsDecodeShape(rows: 5, width: 1))
        XCTAssertFalse(Qwen4ExpCompiledLinearAttentionCache.admitsDecodeShape(rows: 5, width: 2))
        for rows in 1 ... 4 {
            XCTAssertTrue(Qwen4ExpCompiledFeedforwardCache.admitsShape(rows: rows, width: 1))
        }
    }

    func testLayerSubmissionCountersCoverFifthLane() {
        Qwen4ExpLayerSubmissionInvocation.resetForTesting()
        Qwen4ExpLayerSubmissionInvocation.record(batchSize: 4, width: 1)
        Qwen4ExpLayerSubmissionInvocation.record(batchSize: 5, width: 1)
        Qwen4ExpLayerSubmissionInvocation.record(batchSize: 5, width: 1)
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot(batchSize: 4), 1)
        XCTAssertEqual(Qwen4ExpLayerSubmissionInvocation.snapshot(batchSize: 5), 2)
        Qwen4ExpLayerSubmissionInvocation.resetForTesting()
    }
}
