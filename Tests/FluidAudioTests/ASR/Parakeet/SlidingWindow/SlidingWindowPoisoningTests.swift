import CoreML
import XCTest

@testable import FluidAudio

/// Regression coverage for the sliding-window "one bad window poisons its
/// neighbours" bug: a degenerate (empty-decode) window must not propagate its
/// decoder state forward, while a healthy window must commit its state unchanged
/// so clean audio stays byte-identical.
final class SlidingWindowPoisoningTests: XCTestCase {

    // MARK: - Helpers

    /// Build a decoder state with distinguishable fields so a rollback can be
    /// verified field-by-field. LSTM arrays are filled with `hiddenFill`.
    private func makeState(lastToken: Int?, timeJump: Int?, hiddenFill: Float) -> TdtDecoderState {
        var state = TdtDecoderState.make(decoderLayers: 2)
        state.lastToken = lastToken
        state.timeJump = timeJump
        for i in 0..<state.hiddenState.count { state.hiddenState[i] = NSNumber(value: hiddenFill) }
        for i in 0..<state.cellState.count { state.cellState[i] = NSNumber(value: hiddenFill) }
        return state
    }

    private func assertStatesEqual(
        _ a: TdtDecoderState,
        _ b: TdtDecoderState,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(a.lastToken, b.lastToken, "lastToken mismatch", file: file, line: line)
        XCTAssertEqual(a.timeJump, b.timeJump, "timeJump mismatch", file: file, line: line)
        XCTAssertEqual(a.hiddenState.count, b.hiddenState.count, "hidden count mismatch", file: file, line: line)
        for i in 0..<a.hiddenState.count {
            XCTAssertEqual(
                a.hiddenState[i].floatValue, b.hiddenState[i].floatValue,
                accuracy: 1e-6, "hiddenState[\(i)] mismatch", file: file, line: line)
        }
        for i in 0..<a.cellState.count {
            XCTAssertEqual(
                a.cellState[i].floatValue, b.cellState[i].floatValue,
                accuracy: 1e-6, "cellState[\(i)] mismatch", file: file, line: line)
        }
    }

    // MARK: - Detection

    func testDegenerateWindowDetection() {
        // Only a zero-token (raw, pre-dedup) decode is degenerate.
        XCTAssertTrue(SlidingWindowAsrManager.isDegenerateWindow(rawTokenCount: 0))
        XCTAssertFalse(SlidingWindowAsrManager.isDegenerateWindow(rawTokenCount: 1))
        XCTAssertFalse(SlidingWindowAsrManager.isDegenerateWindow(rawTokenCount: 7))
    }

    // MARK: - Quarantine keeps the good neighbour alive

    func testEmptyWindowDoesNotPoisonForwardState() {
        // good window 1 leaves a clean, healthy decoder context
        let healthy = makeState(lastToken: 100, timeJump: 0, hiddenFill: 0.25)
        // deep-copy snapshot, exactly as processWindow takes before decoding
        let snapshot = try! TdtDecoderState(from: healthy)

        // the bad window decodes empty, but its post-decode state is degenerate:
        // a different last token, a jumped time index, garbage LSTM activations
        let poisoned = makeState(lastToken: 8191, timeJump: 37, hiddenFill: -9.0)

        let carried = SlidingWindowAsrManager.decoderStateToCarryForward(
            rawTokenCount: 0,
            preDecodeState: snapshot,
            postDecodeState: poisoned
        )

        // the next (good) window must resume from the healthy pre-decode context,
        // not the poisoned one, so its clean speech survives
        assertStatesEqual(carried, healthy)
        XCTAssertNotEqual(carried.lastToken, poisoned.lastToken)
        XCTAssertNotEqual(carried.timeJump, poisoned.timeJump)
    }

    func testHealthyWindowCommitsPostDecodeStateUnchanged() {
        let prior = makeState(lastToken: 100, timeJump: 0, hiddenFill: 0.25)
        let snapshot = try! TdtDecoderState(from: prior)
        let advanced = makeState(lastToken: 200, timeJump: 3, hiddenFill: 0.9)

        let carried = SlidingWindowAsrManager.decoderStateToCarryForward(
            rawTokenCount: 5,
            preDecodeState: snapshot,
            postDecodeState: advanced
        )

        // healthy windows are untouched by the quarantine — identical to the
        // pre-fix behaviour of committing the decode's state
        assertStatesEqual(carried, advanced)
    }

    func testFullyDeduplicatedWindowIsNotQuarantined() {
        // raw decode produced tokens but overlap dedup removed them all: the
        // decoder advanced legitimately, so its state must NOT be rolled back
        let prior = makeState(lastToken: 100, timeJump: 0, hiddenFill: 0.25)
        let snapshot = try! TdtDecoderState(from: prior)
        let advanced = makeState(lastToken: 205, timeJump: 1, hiddenFill: 0.5)

        let carried = SlidingWindowAsrManager.decoderStateToCarryForward(
            rawTokenCount: 4,  // raw tokens existed even though deduplicated to empty
            preDecodeState: snapshot,
            postDecodeState: advanced
        )

        assertStatesEqual(carried, advanced)
    }

    func testMissingSnapshotFallsBackToPostDecodeState() {
        // If the deep copy could not be taken, the quarantine degrades to current
        // behaviour rather than dropping state entirely.
        let advanced = makeState(lastToken: 200, timeJump: 3, hiddenFill: 0.9)
        let carried = SlidingWindowAsrManager.decoderStateToCarryForward(
            rawTokenCount: 0,
            preDecodeState: nil,
            postDecodeState: advanced
        )
        assertStatesEqual(carried, advanced)
    }

    // MARK: - Snapshot isolation (load-bearing for rollback)

    func testDeepCopySnapshotSurvivesInPlaceMutation() throws {
        // transcribeChunk mutates the decoder state's LSTM arrays in place (they
        // are reused as CoreML output backings), so the rollback snapshot must be
        // a deep copy that is immune to that mutation.
        let original = makeState(lastToken: 100, timeJump: 0, hiddenFill: 0.25)
        let snapshot = try TdtDecoderState(from: original)

        // mutate the ORIGINAL's arrays in place, as the decoder does
        for i in 0..<original.hiddenState.count { original.hiddenState[i] = NSNumber(value: -1.0) }
        for i in 0..<original.cellState.count { original.cellState[i] = NSNumber(value: -1.0) }

        // the snapshot must be unaffected
        for i in 0..<snapshot.hiddenState.count {
            XCTAssertEqual(snapshot.hiddenState[i].floatValue, 0.25, accuracy: 1e-6)
        }
        for i in 0..<snapshot.cellState.count {
            XCTAssertEqual(snapshot.cellState[i].floatValue, 0.25, accuracy: 1e-6)
        }
    }

    // MARK: - Sequence: good -> bad -> good

    func testGoodBadGoodSequencePreservesHealthyState() {
        // Simulate the reported failure shape: a clean window, then a degenerate
        // window, then a clean window. The quarantine must ensure the third
        // window starts from the first window's state, not the bad window's.
        let good1 = makeState(lastToken: 100, timeJump: 0, hiddenFill: 0.25)

        // window 2 (bad): snapshot is good1; decode is empty and poisons state
        let snapshotBeforeBad = try! TdtDecoderState(from: good1)
        let badPost = makeState(lastToken: 8191, timeJump: 51, hiddenFill: 3.14)
        let afterBad = SlidingWindowAsrManager.decoderStateToCarryForward(
            rawTokenCount: 0,
            preDecodeState: snapshotBeforeBad,
            postDecodeState: badPost
        )
        assertStatesEqual(afterBad, good1)

        // window 3 (good): decodes normally from the (restored) clean state
        let snapshotBeforeGood3 = try! TdtDecoderState(from: afterBad)
        let good3Post = makeState(lastToken: 300, timeJump: 2, hiddenFill: 0.7)
        let afterGood3 = SlidingWindowAsrManager.decoderStateToCarryForward(
            rawTokenCount: 6,
            preDecodeState: snapshotBeforeGood3,
            postDecodeState: good3Post
        )
        assertStatesEqual(afterGood3, good3Post)
    }
}
