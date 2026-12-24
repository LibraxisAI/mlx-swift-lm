import Foundation
import Testing

@testable import MLXWhisper

@Suite("WhisperAudio in-memory AudioToolbox decoding")
struct InMemoryAudioDecodeTests {
    @Test("Decodes 16 kHz mono 16-bit PCM WAV in memory matching sine wave and URL loader")
    func decodesPCM16MonoWAVMatchesSineAndURLLoader() async throws {
        let sampleRate = 16_000
        let frameCount = 8_000  // 0.5 s
        let frequency = 440.0
        let amplitude = 0.5
        let expected = (0 ..< frameCount).map { i in
            Float(amplitude * sin(2.0 * .pi * frequency * Double(i) / Double(sampleRate)))
        }
        let wavData = Self.makeWAVData(
            sampleRate: sampleRate,
            channels: 1,
            bitDepth: 16,
            isFloat: false,
            interleavedSamples: expected
        )

        let decoded = try WhisperAudio.loadPCM16kMono(from: wavData, fileExtension: "wav")
        #expect(decoded.count == frameCount)
        let maxSineDiff = zip(decoded, expected).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxSineDiff < 1e-3, "maxSineDiff=\(maxSineDiff)")

        // Compare against URL-based AVAssetReader loader.
        let url = Self.tempFile(ext: "wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try wavData.write(to: url, options: .atomic)
        let fromURL = try await WhisperAudio.loadPCM16kMono(from: url)
        #expect(fromURL.count == decoded.count)
        let maxLoaderDiff = zip(decoded, fromURL).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxLoaderDiff < 1e-3, "maxLoaderDiff=\(maxLoaderDiff)")
    }

    @Test("Decodes 16 kHz mono Float32 WAV in memory matching sine wave and URL loader")
    func decodesFloat32MonoWAVMatchesSineAndURLLoader() async throws {
        let sampleRate = 16_000
        let frameCount = 8_000
        let frequency = 880.0
        let amplitude = 0.4
        let expected = (0 ..< frameCount).map { i in
            Float(amplitude * sin(2.0 * .pi * frequency * Double(i) / Double(sampleRate)))
        }
        let wavData = Self.makeWAVData(
            sampleRate: sampleRate,
            channels: 1,
            bitDepth: 32,
            isFloat: true,
            interleavedSamples: expected
        )

        let decoded = try WhisperAudio.loadPCM16kMono(from: wavData, fileExtension: "wav")
        #expect(decoded.count == frameCount)
        let maxSineDiff = zip(decoded, expected).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxSineDiff < 1e-3, "maxSineDiff=\(maxSineDiff)")

        let url = Self.tempFile(ext: "wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try wavData.write(to: url, options: .atomic)
        let fromURL = try await WhisperAudio.loadPCM16kMono(from: url)
        #expect(fromURL.count == decoded.count)
        let maxLoaderDiff = zip(decoded, fromURL).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxLoaderDiff < 1e-3, "maxLoaderDiff=\(maxLoaderDiff)")
    }

    @Test("Resamples 48 kHz stereo WAV to 16 kHz mono and preserves signal duration and energy")
    func resamples48kHzStereoTo16kHzMono() async throws {
        let srcRate = 48_000
        let durationSec = 0.5
        let srcFrames = Int(Double(srcRate) * durationSec)
        let frequency = 440.0
        let amplitude = 0.5
        var interleaved: [Float] = []
        interleaved.reserveCapacity(srcFrames * 2)
        for i in 0 ..< srcFrames {
            let s = Float(amplitude * sin(2.0 * .pi * frequency * Double(i) / Double(srcRate)))
            interleaved.append(s)  // L
            interleaved.append(s)  // R
        }
        let wavData = Self.makeWAVData(
            sampleRate: srcRate,
            channels: 2,
            bitDepth: 16,
            isFloat: false,
            interleavedSamples: interleaved
        )

        let tmpBefore = Set(
            (try? FileManager.default.contentsOfDirectory(
                atPath: FileManager.default.temporaryDirectory.path)) ?? []
        ).filter { $0.hasPrefix("mlx-whisper-") }
        let decoded = try WhisperAudio.loadPCM16kMono(from: wavData, fileExtension: "wav")
        let expectedFrames = Int(Double(WhisperAudioConfig.sampleRate) * durationSec)
        #expect(abs(decoded.count - expectedFrames) <= 16, "got \(decoded.count) vs ~\(expectedFrames)")

        let rms = Self.rms(decoded)
        let expectedRMS = Float(amplitude / sqrt(2.0))
        #expect(abs(rms - expectedRMS) < 0.05, "rms=\(rms) expected~\(expectedRMS)")

        // Confirm zero new mlx-whisper-* temp files were created in temporaryDirectory.
        let tmpAfter = Set(
            (try? FileManager.default.contentsOfDirectory(
                atPath: FileManager.default.temporaryDirectory.path)) ?? []
        ).filter { $0.hasPrefix("mlx-whisper-") }
        #expect(
            tmpAfter.subtracting(tmpBefore).isEmpty,
            "new mlx-whisper temp files created: \(tmpAfter.subtracting(tmpBefore))"
        )

        // Compare against a Right-channel-only signal to verify downmix doesn't drop R.
        var rightOnly: [Float] = []
        rightOnly.reserveCapacity(srcFrames * 2)
        for i in 0 ..< srcFrames {
            let s = Float(amplitude * sin(2.0 * .pi * frequency * Double(i) / Double(srcRate)))
            rightOnly.append(0)  // L silent
            rightOnly.append(s)  // R active
        }
        let rightData = Self.makeWAVData(
            sampleRate: srcRate,
            channels: 2,
            bitDepth: 16,
            isFloat: false,
            interleavedSamples: rightOnly
        )
        let rightDecoded = try WhisperAudio.loadPCM16kMono(from: rightData, fileExtension: "wav")
        let rightRMS = Self.rms(rightDecoded)
        let expectedRightRMS = Float(amplitude * 0.5 / sqrt(2.0))
        #expect(
            abs(rightRMS - expectedRightRMS) < 0.03,
            "stereo->mono downmix mismatch on right-only signal (rms=\(rightRMS), expected~\(expectedRightRMS))"
        )
    }

    @Test("Decodes non-zero startIndex Data slices safely")
    func decodesDataSliceWithNonZeroStartIndex() throws {
        let sampleRate = 16_000
        let frameCount = 1_600
        let expected = (0 ..< frameCount).map { i in
            Float(0.3 * sin(2.0 * .pi * 440.0 * Double(i) / Double(sampleRate)))
        }
        let wavData = Self.makeWAVData(
            sampleRate: sampleRate,
            channels: 1,
            bitDepth: 16,
            isFloat: false,
            interleavedSamples: expected
        )
        var padded = Data([0xAA, 0xBB, 0xCC, 0xDD, 0xEE])
        let sliceStart = padded.count
        padded.append(wavData)
        let sliceEnd = padded.count
        padded.append(Data([0x11, 0x22]))

        let slice = padded[sliceStart ..< sliceEnd]
        #expect(slice.startIndex != 0)
        let decoded = try WhisperAudio.loadPCM16kMono(from: slice, fileExtension: "wav")
        #expect(decoded.count == frameCount)
        let maxDiff = zip(decoded, expected).map { abs($0 - $1) }.max() ?? .infinity
        #expect(maxDiff < 1e-3, "maxDiff=\(maxDiff)")
    }

    @Test("Decodes M4A (AAC), CAF, AIFF, and FLAC purely from Data after source deletion")
    func decodesContainerFormatsInMemory() throws {
        let sampleRate = 16_000
        let frameCount = 8_000
        let samples = (0 ..< frameCount).map { i in
            Float(0.4 * sin(2.0 * .pi * 440.0 * Double(i) / Double(sampleRate)))
        }
        let srcWAV = Self.makeWAVData(
            sampleRate: sampleRate,
            channels: 1,
            bitDepth: 16,
            isFloat: false,
            interleavedSamples: samples
        )
        let srcURL = Self.tempFile(ext: "wav")
        try srcWAV.write(to: srcURL, options: .atomic)
        defer { try? FileManager.default.removeItem(at: srcURL) }

        let targets: [(ext: String, format: String, dataFormat: String)] = [
            ("m4a", "m4af", "aac "),
            ("caf", "caff", "LEI16"),
            ("aiff", "AIFF", "BEI16"),
            ("flac", "flac", "flac"),
        ]

        for target in targets {
            let outURL = Self.tempFile(ext: target.ext)
            try Self.runAfconvert(
                input: srcURL, output: outURL, fileFormat: target.format,
                dataFormat: target.dataFormat
            )
            let bytes = try Data(contentsOf: outURL)
            try FileManager.default.removeItem(at: outURL)
            #expect(!FileManager.default.fileExists(atPath: outURL.path))

            let decoded = try WhisperAudio.loadPCM16kMono(from: bytes, fileExtension: target.ext)
            #expect(
                decoded.count >= frameCount - 2048,
                "\(target.ext): unexpectedly short decode (\(decoded.count) frames)"
            )
            let rms = Self.rms(decoded)
            #expect(rms > 0.15, "\(target.ext): signal lost (rms=\(rms))")
        }
    }

    @Test("Auto-detects container when fileExtension hint mismatches actual bytes")
    func mismatchedExtensionFallbackAutoDetects() throws {
        let sampleRate = 16_000
        let frameCount = 4_000
        let expected = (0 ..< frameCount).map { i in
            Float(0.4 * sin(2.0 * .pi * 440.0 * Double(i) / Double(sampleRate)))
        }
        let wavData = Self.makeWAVData(
            sampleRate: sampleRate,
            channels: 1,
            bitDepth: 16,
            isFloat: false,
            interleavedSamples: expected
        )

        // WAV bytes mislabeled as M4A.
        let wavAsM4A = try WhisperAudio.loadPCM16kMono(from: wavData, fileExtension: "m4a")
        #expect(wavAsM4A.count == frameCount)

        // M4A bytes mislabeled as WAV.
        let srcURL = Self.tempFile(ext: "wav")
        let m4aURL = Self.tempFile(ext: "m4a")
        try wavData.write(to: srcURL, options: .atomic)
        defer {
            try? FileManager.default.removeItem(at: srcURL)
            try? FileManager.default.removeItem(at: m4aURL)
        }
        try Self.runAfconvert(input: srcURL, output: m4aURL, fileFormat: "m4af", dataFormat: "aac ")
        let m4aData = try Data(contentsOf: m4aURL)
        try FileManager.default.removeItem(at: m4aURL)

        let m4aAsWAV = try WhisperAudio.loadPCM16kMono(from: m4aData, fileExtension: "wav")
        #expect(m4aAsWAV.count >= frameCount - 2048)
        #expect(Self.rms(m4aAsWAV) > 0.15)
    }

    @Test("Throws WhisperError.audioLoadFailed on empty, corrupt, and truncated payloads")
    func rejectsInvalidPayloads() {
        #expect(throws: WhisperError.self) {
            _ = try WhisperAudio.loadPCM16kMono(from: Data(), fileExtension: "wav")
        }
        #expect(throws: WhisperError.self) {
            _ = try WhisperAudio.loadPCM16kMono(
                from: Data("not audio at all".utf8), fileExtension: "wav")
        }
        #expect(throws: WhisperError.self) {
            _ = try WhisperAudio.loadPCM16kMono(
                from: Data("RIFF\u{10}\u{00}\u{00}\u{00}WAVEfmt ".utf8), fileExtension: "wav")
        }
        #expect(throws: WhisperError.self) {
            _ = try WhisperAudio.loadPCM16kMono(
                from: Data([0xFF, 0xFB, 0x90, 0x64]), fileExtension: "mp3")
        }
    }

    // MARK: - Helpers

    private static func rms(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        let sumSq = samples.reduce(Float(0)) { $0 + $1 * $1 }
        return sqrt(sumSq / Float(samples.count))
    }

    private static func tempFile(ext: String) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("whisper-fixture-\(UUID().uuidString)")
            .appendingPathExtension(ext)
    }

    private static func runAfconvert(
        input: URL, output: URL, fileFormat: String, dataFormat: String
    ) throws {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/afconvert")
        proc.arguments = ["-f", fileFormat, "-d", dataFormat, input.path, output.path]
        let errPipe = Pipe()
        proc.standardError = errPipe
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let errText = String(
                decoding: errPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            throw NSError(
                domain: "InMemoryAudioDecodeTests",
                code: Int(proc.terminationStatus),
                userInfo: [NSLocalizedDescriptionKey: "afconvert failed: \(errText)"]
            )
        }
    }

    /// Build a minimal valid RIFF/WAVE payload in memory (16-bit signed PCM or 32-bit float).
    private static func makeWAVData(
        sampleRate: Int,
        channels: Int,
        bitDepth: Int,
        isFloat: Bool,
        interleavedSamples: [Float]
    ) -> Data {
        let bytesPerSample = bitDepth / 8
        let blockAlign = channels * bytesPerSample
        let byteRate = sampleRate * blockAlign
        let dataByteCount = interleavedSamples.count * bytesPerSample
        let riffChunkSize = 36 + dataByteCount

        var data = Data(capacity: 44 + dataByteCount)
        func appendASCII(_ s: String) { data.append(Data(s.utf8)) }
        func appendU16(_ v: UInt16) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        appendASCII("RIFF")
        appendU32(UInt32(riffChunkSize))
        appendASCII("WAVE")
        appendASCII("fmt ")
        appendU32(16)
        appendU16(isFloat ? 3 : 1)  // IEEE float (3) or PCM (1)
        appendU16(UInt16(channels))
        appendU32(UInt32(sampleRate))
        appendU32(UInt32(byteRate))
        appendU16(UInt16(blockAlign))
        appendU16(UInt16(bitDepth))
        appendASCII("data")
        appendU32(UInt32(dataByteCount))

        if isFloat {
            for sample in interleavedSamples {
                var bits = sample.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
            }
        } else {
            for sample in interleavedSamples {
                let clamped = max(-1.0, min(1.0, sample))
                var intVal = Int16((clamped * Float(Int16.max)).rounded()).littleEndian
                withUnsafeBytes(of: &intVal) { data.append(contentsOf: $0) }
            }
        }
        return data
    }
}
