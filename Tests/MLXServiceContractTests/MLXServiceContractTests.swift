import Foundation
import MLXServiceContract
import Testing

@Suite struct MLXServiceContractTests {
    @Test func requestRoundTripsThroughJSONAndPropertyList() throws {
        let request = MLXRequest(
            operation: .transcribe(pcm16kMono: [0, 0.5, -0.5], language: .polish, hotwords: ["ketamina"]),
            model: "org/whisper", residencyHint: .evictAfter)
        for (encode, decode) in codecs() {
            let decoded = try decode(try encode(request))
            #expect(decoded.contractVersion == MLXServiceContractVersion.current)
            #expect(decoded.model == "org/whisper")
            #expect(decoded.residencyHint == .evictAfter)
            guard case .transcribe(let pcm, let language, let hotwords) = decoded.operation else {
                Issue.record("operation changed in round trip")
                continue
            }
            #expect(pcm == [0, 0.5, -0.5])
            #expect(language == .polish)
            #expect(hotwords == ["ketamina"])
        }
    }

    @Test func moduleQualifiedNamesResolve() {
        // A top-level type named like the module would shadow it here.
        let type: MLXServiceContract.MLXRequest.Type = MLXRequest.self
        #expect(type == MLXRequest.self)
        #expect(MLXServiceContractVersion.current == 1)
    }

    @Test func unversionedRequestDecodesAsVersionOne() throws {
        let legacy = Data(#"{"operation":{"ping":{}},"model":"org/m"}"#.utf8)
        let decoded = try JSONDecoder().decode(MLXRequest.self, from: legacy)
        #expect(decoded.contractVersion == 1)
        #expect(decoded.residencyHint == .keepWarm)
    }

    @Test func languageEncodesAsBareString() throws {
        let data = try JSONEncoder().encode([MLXLanguage.auto, .polish, .english])
        #expect(String(decoding: data, as: UTF8.self) == #"["auto","pl-PL","en-US"]"#)
    }

    @Test func languageMapsToWhisperCodesAndDetectedTags() {
        #expect(MLXLanguage.auto.whisperCode == nil)
        #expect(MLXLanguage.polish.whisperCode == "pl")
        #expect(MLXLanguage(rawValue: "de-DE").whisperCode == "de")
        #expect(MLXLanguage.auto.tag(detected: "Polish") == .polish)
        #expect(MLXLanguage.auto.tag(detected: "de") == MLXLanguage(rawValue: "de"))
        #expect(MLXLanguage.auto.tag(detected: nil) == .auto)
        #expect(MLXLanguage.english.tag(detected: "pl") == .english)
    }

    @Test func eventsRoundTrip() throws {
        let events: [MLXEvent] = [
            .transcription(
                text: "ok", language: .english,
                words: [MLXWord(text: "ok", start: 0, end: 0.4, probability: 0.9)],
                metrics: MLXTranscriptionMetrics(
                    audioSeconds: 1, elapsedSeconds: 0.2, generatedTokens: 3,
                    noSpeechProbability: 0.01, averageLogProbability: -0.2,
                    compressionRatio: 1.1, discardedHallucinationSegments: 0)),
            .speakerTurns([MLXSpeakerTurn(speaker: 0, start: 0, end: 1)]),
            .capabilities(MLXCapabilities(contractVersion: 1, operations: ["ping"])),
            .failed(.memoryPressure),
        ]
        // Sorted keys: synthesized Codable output has no stable key order otherwise.
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let data = try encoder.encode(events)
        let decoded = try JSONDecoder().decode([MLXEvent].self, from: data)
        #expect(try encoder.encode(decoded) == data)
    }

    @Test func analysisAudioSourceRoundTrips() throws {
        let request = MLXRequest(
            operation: .diarize(
                audio: .file(path: "/Users/tester/visit.m4a"),
                options: MLXDiarizationOptions(chunkSeconds: 5, threshold: 0.5)),
            model: "/models/sortformer")
        let decoded = try JSONDecoder().decode(
            MLXRequest.self, from: try JSONEncoder().encode(request))
        guard case .diarize(.file(let path), let options) = decoded.operation else {
            Issue.record("diarize operation changed in round trip")
            return
        }
        #expect(path == "/Users/tester/visit.m4a")
        #expect(options == MLXDiarizationOptions(chunkSeconds: 5, threshold: 0.5))
    }

    @Test func failurePhaseSeparatesLaunchFromRuntime() {
        #expect(MLXServiceError.modelUnavailable.phase == .launch)
        #expect(MLXServiceError.memoryPressure.phase == .launch)
        #expect(MLXServiceError.unsupportedContract.phase == .launch)
        #expect(MLXServiceError.inferenceFailed.phase == .runtime)
        #expect(MLXServiceError.preempted.phase == .runtime)
    }

    @Test func operationPriorities() {
        #expect(MLXOperation.diarize(audio: .pcm16kMono([])).priority == .audio)
        #expect(MLXOperation.detectSpeech(audio: .file(path: "/tmp/a.wav")).priority == .audio)
        #expect(MLXOperation.embed(text: "x").priority == .text)
        #expect(MLXOperation.capabilities.isModelFree)
        #expect(!MLXOperation.embed(text: "x").isModelFree)
    }

    @Test func speakerTimelineClampsMergesAndRenumbers() {
        let turns = MLXSpeakerTimeline.normalize(
            [
                (speaker: 3, start: 1.0, end: 2.0),
                (speaker: 3, start: 1.5, end: 2.5),
                (speaker: 7, start: -1.0, end: 0.8),
                (speaker: 7, start: 4.0, end: 9.0),
                (speaker: 5, start: .nan, end: 1),
                (speaker: 5, start: 2, end: 2),
            ], duration: 5)
        #expect(
            turns == [
                MLXSpeakerTurn(speaker: 0, start: 0, end: 0.8),
                MLXSpeakerTurn(speaker: 1, start: 1.0, end: 2.5),
                MLXSpeakerTurn(speaker: 0, start: 4.0, end: 5.0),
            ])
        #expect(MLXSpeakerTimeline.normalize([(speaker: 0, start: 0, end: 1)], duration: 0).isEmpty)
    }

    private func codecs() -> [(
        (MLXRequest) throws -> Data, (Data) throws -> MLXRequest
    )] {
        [
            ({ try JSONEncoder().encode($0) }, { try JSONDecoder().decode(MLXRequest.self, from: $0) }),
            (
                { try PropertyListEncoder().encode($0) },
                { try PropertyListDecoder().decode(MLXRequest.self, from: $0) }
            ),
        ]
    }
}
