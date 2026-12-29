import Foundation
import Testing

@testable import MLXWhisper

@Suite("WhisperHotwordLogitProcessor acoustic gate")
struct WhisperHotwordLogitProcessorTests {
    private static func approxEqual(_ lhs: Float, _ rhs: Float, tolerance: Float = 1e-5) -> Bool {
        abs(lhs - rhs) <= tolerance
    }

    @Test("caseVariants expands lowercase terms without creating ALL-CAPS or altering mixed case")
    func caseVariantsUnicodeAndPreservation() {
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "sztudio") == ["sztudio", "Sztudio"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "łódź") == ["łódź", "Łódź"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "x9bus") == ["x9bus", "X9bus"])
        #expect(
            WhisperHotwordLogitProcessor.caseVariants(for: "  sztudio  ") == ["sztudio", "Sztudio"]
        )
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "API") == ["API"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "Klaudiusz") == ["Klaudiusz"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "iPhone") == ["iPhone"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "pH") == ["pH"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "macOS") == ["macOS"])
        #expect(WhisperHotwordLogitProcessor.caseVariants(for: "   ").isEmpty)

        for term in ["sztudio", "łódź", "x9bus", "Klaudiusz", "iPhone", "pH", "macOS"] {
            let variants = WhisperHotwordLogitProcessor.caseVariants(for: term)
            #expect(!variants.contains(term.uppercased()) || term == term.uppercased())
        }
    }

    @Test("isShortAmbiguousPrefix catches empty, split UTF-8, single-char, and 2-byte roots")
    func shortAmbiguousPrefixDetection() {
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix("", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix("   ", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" \u{FFFD}", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix("ł\u{FFFD}", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix("s", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" s", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" s", stepIndex: 1))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" sz", stepIndex: 0))
        #expect(WhisperHotwordLogitProcessor.isShortAmbiguousPrefix("ł", stepIndex: 0))
        #expect(!WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" sz", stepIndex: 1))
        #expect(!WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" szt", stepIndex: 1))
        #expect(!WhisperHotwordLogitProcessor.isShortAmbiguousPrefix(" Kla", stepIndex: 0))
        #expect(!WhisperHotwordLogitProcessor.isShortAmbiguousPrefix("łó", stepIndex: 0))
    }

    @Test("nodePotential front-loads sqrt(d/L) and caps ambiguous incomplete prefixes at 0.55")
    func nodePotentialCurveAndCap() {
        let boost: Float = 4.0
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 1, length: 1, boost: boost, isShortPrefix: false),
                boost
            )
        )
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 1, length: 1, boost: boost, isShortPrefix: true),
                boost
            )
        )
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 1, length: 4, boost: boost, isShortPrefix: true),
                2.0
            )
        )
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 2, length: 4, boost: boost, isShortPrefix: false),
                boost * Float(0.5).squareRoot()
            )
        )
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 3, length: 4, boost: boost, isShortPrefix: false),
                boost * Float(0.75).squareRoot()
            )
        )
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 4, length: 4, boost: boost, isShortPrefix: false),
                boost
            )
        )
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.nodePotential(
                    step: 1, length: 2, boost: boost, isShortPrefix: true),
                boost * WhisperHotwordLogitProcessor.shortPrefixCapFactor
            )
        )
        #expect(
            WhisperHotwordLogitProcessor.nodePotential(
                step: 0, length: 4, boost: boost, isShortPrefix: false) == 0
        )
        #expect(
            WhisperHotwordLogitProcessor.nodePotential(
                step: 1, length: 0, boost: boost, isShortPrefix: false) == 0
        )
        #expect(
            WhisperHotwordLogitProcessor.nodePotential(
                step: 1, length: 4, boost: .nan, isShortPrefix: false) == 0
        )
        #expect(
            WhisperHotwordLogitProcessor.nodePotential(
                step: 1, length: 4, boost: -1.0, isShortPrefix: false) == 0
        )
    }

    @Test("acousticGate enforces separate shortRoot, root, and continuation windows")
    func threeTierAcousticGateCurve() {
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: -2.0, tier: .shortRoot) == 1)
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: 1.0, tier: .shortRoot) == 1)
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.acousticGate(deficit: 1.4, tier: .shortRoot),
                0.5
            )
        )
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: 1.8, tier: .shortRoot) == 0)

        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: 1.5, tier: .root) == 1)
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.acousticGate(deficit: 2.0, tier: .root),
                0.5
            )
        )
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: 2.5, tier: .root) == 0)

        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: 2.1, tier: .continuation) == 1)
        #expect(
            Self.approxEqual(
                WhisperHotwordLogitProcessor.acousticGate(deficit: 2.8, tier: .continuation),
                0.5
            )
        )
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: 3.5, tier: .continuation) == 0)

        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: .nan, tier: .root) == 0)
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: .infinity, tier: .root) == 0)
        #expect(WhisperHotwordLogitProcessor.acousticGate(deficit: -.infinity, tier: .root) == 0)
    }

    @Test("Control-token winner disables bias completely while earliest-index tie allows text")
    func controlWinnerEarlyExitAndTies() throws {
        let textLimit = 50
        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: textLimit,
                wordEntries: [
                    (tokens: [10, 11], decodedPrefixes: [" Kla"], boost: 4.0)
                ]
            )
        )

        // <|endoftext|> winning by 0.01 leaves every logit untouched.
        var eotWin = [Float](repeating: 0.0, count: 60)
        eotWin[10] = 5.0
        eotWin[textLimit] = 5.01
        let eotBefore = eotWin
        processor.apply(generated: [1], logits: &eotWin)
        #expect(eotWin == eotBefore)

        // Timestamp token (>= textLimit) winning by 0.01 leaves every logit untouched.
        var tsWin = [Float](repeating: 0.0, count: 60)
        tsWin[10] = 5.0
        tsWin[textLimit + 5] = 5.01
        let tsBefore = tsWin
        processor.apply(generated: [1], logits: &tsWin)
        #expect(tsWin == tsBefore)

        // Exact tie between text token 10 and EOT breaks to earliest index (10 < textLimit).
        var tie = [Float](repeating: 0.0, count: 60)
        tie[10] = 5.0
        tie[textLimit] = 5.0
        processor.apply(generated: [1], logits: &tie)
        #expect(tie[10] > 5.0)
        #expect(tie[textLimit] == 5.0)

        // Non-finite vectors stay untouched without crashing.
        var allNegInf = [Float](repeating: -.infinity, count: 60)
        processor.apply(generated: [1], logits: &allNegInf)
        #expect(allNegInf.allSatisfy { $0 == -.infinity })

        var allNaN = [Float](repeating: .nan, count: 60)
        processor.apply(generated: [1], logits: &allNaN)
        #expect(allNaN.allSatisfy { $0.isNaN })
    }

    @Test("3-tier margins gate sztudio vs studio, Klaudiusz root, and Przez szy continuation")
    func threeTierMarginsEndToEnd() throws {
        let textLimit = 100
        let sTok = 10
        let ztTok = 11
        let udTok = 12
        let ioTok = 13
        let studioTok = 20
        let zyTok = 21
        let klaTok = 30
        let ud2Tok = 31

        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: textLimit,
                wordEntries: [
                    (
                        tokens: [sTok, ztTok, udTok, ioTok],
                        decodedPrefixes: [" s", " sz", " szt"],
                        boost: 3.0
                    ),
                    (
                        tokens: [klaTok, ud2Tok],
                        decodedPrefixes: [" Kla"],
                        boost: 3.0
                    ),
                ]
            )
        )

        // Close acoustic plausibility for spoken "sztudio": 'Ġs' flips over 'Ġstudio' and clamps.
        var closeRoot = [Float](repeating: -5.0, count: 110)
        closeRoot[studioTok] = 10.0
        closeRoot[sTok] = 9.2  // deficit 0.8 <= shortRoot fullCutoff (1.0)
        processor.apply(generated: [1], logits: &closeRoot)
        #expect(closeRoot[sTok] > closeRoot[studioTok])
        #expect(closeRoot[sTok] <= 10.0 + WhisperHotwordLogitProcessor.maxNonTopOvershoot)

        // Genuine "studio": deficit 1.9 >= shortRoot margin (1.8), while normal root still fires.
        var wideRoot = [Float](repeating: -5.0, count: 110)
        wideRoot[studioTok] = 10.0
        wideRoot[sTok] = 8.1  // deficit 1.9 -> blocked by shortRoot margin 1.8
        wideRoot[klaTok] = 8.1  // deficit 1.9 -> inside root window [1.5, 2.5], gate = 0.6
        processor.apply(generated: [1], logits: &wideRoot)
        #expect(wideRoot[sTok] == 8.1)
        #expect(wideRoot[studioTok] == 10.0)
        #expect(wideRoot[klaTok] > 8.1)
        let expectedKlaBonus = Float(3.0) * Float(0.5).squareRoot() * Float(0.6)
        #expect(Self.approxEqual(wideRoot[klaTok], 8.1 + expectedKlaBonus))

        // Continuation 'zt' fires cleanly at deficit 2.0 (<= 2.1) and clamps overshoot.
        var contClose = [Float](repeating: -5.0, count: 110)
        contClose[zyTok] = 10.0
        contClose[ztTok] = 8.0
        processor.apply(generated: [1, sTok], logits: &contClose)
        #expect(contClose[ztTok] > contClose[zyTok])
        #expect(contClose[ztTok] <= 10.0 + WhisperHotwordLogitProcessor.maxNonTopOvershoot)

        // Continuation taper at deficit 2.8 (midpoint of [2.1, 3.5]) delivers 0.5 * potential.
        var contTaper = [Float](repeating: -5.0, count: 110)
        contTaper[zyTok] = 10.0
        contTaper[ztTok] = 7.2
        processor.apply(generated: [1, sTok], logits: &contTaper)
        let expectedZtTaper = Float(3.0) * Float(0.5).squareRoot() * Float(0.5)
        #expect(Self.approxEqual(contTaper[ztTok], 7.2 + expectedZtTaper))

        // "Przez szy": 'zt' at deficit 4.0 (>= 3.5) stays untouched even with boost 6.0.
        let strongProcessor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: textLimit,
                wordEntries: [
                    (
                        tokens: [sTok, ztTok, udTok, ioTok],
                        decodedPrefixes: [" s", " sz", " szt"],
                        boost: 6.0
                    )
                ]
            )
        )
        var szyLogits = [Float](repeating: -5.0, count: 110)
        szyLogits[zyTok] = 10.0
        szyLogits[ztTok] = 6.0
        strongProcessor.apply(generated: [1, sTok], logits: &szyLogits)
        #expect(szyLogits[ztTok] == 6.0)
        #expect(szyLogits[zyTok] == 10.0)
    }

    @Test("Split space+letter prefixes and split UTF-8 bytes stay capped at 0.55 * boost")
    func splitSpaceAndUtf8PrefixesStayCapped() throws {
        let boost: Float = 4.0
        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: 100,
                wordEntries: [
                    // ['Ġ', 's', 'zt', 'ud', 'io']: step 2 decoded prefix is " s" -> capped!
                    (
                        tokens: [5, 6, 7, 8, 9],
                        decodedPrefixes: [" ", " s", " sz", " szt"],
                        boost: boost
                    ),
                    // Split UTF-8 lead byte of 'ł' at root -> capped!
                    (
                        tokens: [15, 16],
                        decodedPrefixes: [" \u{FFFD}"],
                        boost: boost
                    ),
                ]
            )
        )

        var step2 = [Float](repeating: 0.0, count: 105)
        processor.apply(generated: [1, 5], logits: &step2)
        // Uncapped sqrt(2/5)*4 = 2.5298; capped at 0.55*4 = 2.2.
        #expect(
            Self.approxEqual(step2[6], boost * WhisperHotwordLogitProcessor.shortPrefixCapFactor)
        )

        var splitUtf8 = [Float](repeating: 0.0, count: 105)
        processor.apply(generated: [1], logits: &splitUtf8)
        // Uncapped sqrt(1/2)*4 = 2.8284; capped at 0.55*4 = 2.2.
        #expect(
            Self.approxEqual(
                splitUtf8[15],
                boost * WhisperHotwordLogitProcessor.shortPrefixCapFactor
            )
        )
    }

    @Test("Shared root relaxes from shortRoot to root when a single-token term lands on it")
    func sharedRootRelaxesForSingleTokenTerm() throws {
        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: 100,
                wordEntries: [
                    (tokens: [10, 11, 12], decodedPrefixes: [" s", " sz"], boost: 3.0),
                    (tokens: [10], decodedPrefixes: [], boost: 3.0),
                ]
            )
        )

        var logits = [Float](repeating: -5.0, count: 105)
        logits[20] = 10.0
        logits[10] = 8.1  // deficit 1.9: blocked for shortRoot, allowed for root
        processor.apply(generated: [1], logits: &logits)
        #expect(logits[10] > 8.1)
        #expect(logits[10] <= 10.0 + WhisperHotwordLogitProcessor.maxNonTopOvershoot)
    }

    @Test("Non-top overshoot clamp caps huge boost while top token keeps full potential")
    func nonTopOvershootClampAndTopToken() throws {
        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: 100,
                wordEntries: [
                    (tokens: [10], decodedPrefixes: [], boost: 10.0)
                ]
            )
        )

        var nonTop = [Float](repeating: -5.0, count: 105)
        nonTop[20] = 10.0
        nonTop[10] = 9.5
        processor.apply(generated: [1], logits: &nonTop)
        #expect(
            Self.approxEqual(
                nonTop[10],
                10.0 + WhisperHotwordLogitProcessor.maxNonTopOvershoot
            )
        )

        var alreadyTop = [Float](repeating: -5.0, count: 105)
        alreadyTop[10] = 10.0
        alreadyTop[20] = 9.5
        processor.apply(generated: [1], logits: &alreadyTop)
        #expect(Self.approxEqual(alreadyTop[10], 20.0))
    }

    @Test("Segment root resets after control tokens, non-finite and control tokens stay untouched")
    func segmentResetAndNonFinitePreservation() throws {
        let textLimit = 50
        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: textLimit,
                wordEntries: [
                    (tokens: [10, 11], decodedPrefixes: [" Vet"], boost: 3.0)
                ],
                segmentEntries: [
                    (tokens: [20, 21], decodedPrefixes: ["Vet"], boost: 3.0)
                ]
            )
        )

        // After a control token, segmentRoot is active.
        var atSegStart = [Float](repeating: 0.0, count: 60)
        atSegStart[textLimit] = -.infinity
        atSegStart[textLimit + 1] = .infinity
        atSegStart[25] = .nan
        processor.apply(generated: [1, textLimit + 2], logits: &atSegStart)
        #expect(atSegStart[10] > 0)
        #expect(atSegStart[20] > 0)
        #expect(atSegStart[textLimit] == -.infinity)
        #expect(atSegStart[textLimit + 1] == .infinity)
        #expect(atSegStart[25].isNaN)

        // Uniform 0.0 Vetmedin compatibility after control token + segment first token.
        var segCont = [Float](repeating: 0.0, count: 60)
        segCont[textLimit] = -.infinity
        processor.apply(generated: [1, textLimit + 2, 20], logits: &segCont)
        #expect(Self.approxEqual(segCont[21], 3.0))
        #expect(segCont[textLimit] == -.infinity)

        // Mid-segment text token before [20] disables segmentRoot continuation.
        var midSeg = [Float](repeating: 0.0, count: 60)
        processor.apply(generated: [1, 20], logits: &midSeg)
        #expect(midSeg[21] == 0.0)
        #expect(midSeg[20] == 0.0)
    }

    @Test("Overflow accumulator handles > 2 candidates and merges overlapping origins via max")
    func overflowCandidatesAndOverlapMerge() throws {
        let processor = try #require(
            WhisperHotwordLogitProcessor(
                textLimit: 100,
                wordEntries: [
                    (tokens: [10], decodedPrefixes: [], boost: 2.0),
                    (tokens: [11], decodedPrefixes: [], boost: 2.5),
                    (tokens: [12], decodedPrefixes: [], boost: 3.0),
                    (tokens: [13], decodedPrefixes: [], boost: 3.5),
                    // Continuation onto token 10 with stronger boost (4.0) merges via max, not sum.
                    (tokens: [1, 10], decodedPrefixes: ["foo"], boost: 4.0),
                ]
            )
        )

        var logits = [Float](repeating: 0.0, count: 105)
        processor.apply(generated: [1], logits: &logits)
        // Token 10 is already top (0.0 == maxLogit), so exact max bonus = 4.0 (not 2.0 + 4.0).
        #expect(Self.approxEqual(logits[1], Float(4.0) * Float(0.5).squareRoot()))
        #expect(Self.approxEqual(logits[10], 4.0))
        #expect(Self.approxEqual(logits[11], 2.5))
        #expect(Self.approxEqual(logits[12], 3.0))
        #expect(Self.approxEqual(logits[13], 3.5))
    }

    @Test("Failable init rejects empty, invalid, out-of-range, and overlong entries")
    func invalidInitInputsReturnNil() {
        #expect(
            WhisperHotwordLogitProcessor(
                textLimit: 0,
                wordEntries: [(tokens: [1], decodedPrefixes: [], boost: 1.0)]
            ) == nil
        )
        #expect(WhisperHotwordLogitProcessor(textLimit: 50, wordEntries: []) == nil)
        #expect(
            WhisperHotwordLogitProcessor(
                textLimit: 50,
                wordEntries: [(tokens: [50], decodedPrefixes: [], boost: 1.0)]
            ) == nil
        )
        #expect(
            WhisperHotwordLogitProcessor(
                textLimit: 50,
                wordEntries: [(tokens: [-1], decodedPrefixes: [], boost: 1.0)]
            ) == nil
        )
        #expect(
            WhisperHotwordLogitProcessor(
                textLimit: 50,
                wordEntries: [(tokens: [1], decodedPrefixes: [], boost: 0.0)]
            ) == nil
        )
        #expect(
            WhisperHotwordLogitProcessor(
                textLimit: 50,
                wordEntries: [(tokens: [1], decodedPrefixes: [], boost: .infinity)]
            ) == nil
        )
        #expect(
            WhisperHotwordLogitProcessor(
                textLimit: 50,
                wordEntries: [(tokens: Array(1 ... 17), decodedPrefixes: [], boost: 2.0)]
            ) == nil
        )
    }
}
