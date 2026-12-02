import Foundation
import MLX

#if canImport(Compression)
import Compression
#endif

/// Loads pinned OpenAI/LibraxisAI `mel_filters.npz` (`mel_80.npy` / `mel_128.npy`) directly via
/// Apple's `Compression` framework (zero third-party deps, App Sandbox safe), with an exact
/// pure-Swift Slaney mel filterbank fallback when `mel_filters.npz` is absent or Compression is unavailable.
public enum WhisperMelFilters {
    public static func loadOrCompute(weightsDirectory: URL, nMels: Int) throws -> MLXArray {
        let npzURL = weightsDirectory.appendingPathComponent("mel_filters.npz")
        if FileManager.default.fileExists(atPath: npzURL.path) {
            #if canImport(Compression)
            let floats = try loadFromNPZ(url: npzURL, nMels: nMels)
            return MLXArray(floats, [nMels, WhisperAudioConfig.nFft / 2 + 1])
            #else
            if let floats = try? loadFromNPZ(url: npzURL, nMels: nMels) {
                return MLXArray(floats, [nMels, WhisperAudioConfig.nFft / 2 + 1])
            }
            #endif
        }
        let floats = computeSlaneyFilterbank(
            sampleRate: WhisperAudioConfig.sampleRate,
            nFft: WhisperAudioConfig.nFft,
            nMels: nMels
        )
        return MLXArray(floats, [nMels, WhisperAudioConfig.nFft / 2 + 1])
    }

    /// Reads `mel_<nMels>.npy` from a NumPy `.npz` (ZIP archive) into row-major `[nMels, nFreqs]`.
    public static func loadFromNPZ(url: URL, nMels: Int) throws -> [Float] {
        let data = try Data(contentsOf: url)
        let entryName = "mel_\(nMels).npy"
        guard let npyData = try extractZipEntry(named: entryName, from: data) else {
            throw WhisperError.invalidMelFilters("Entry \(entryName) not found in \(url.lastPathComponent)")
        }
        return try parseFloat32NPY(
            npyData, expectedRows: nMels, expectedCols: WhisperAudioConfig.nFft / 2 + 1)
    }

    /// Pure-Swift Slaney mel filterbank matching `librosa.filters.mel(sr=16000, n_fft=400, n_mels=nMels)`.
    /// Returns row-major `[nMels, nFft / 2 + 1]`.
    public static func computeSlaneyFilterbank(
        sampleRate: Int = WhisperAudioConfig.sampleRate,
        nFft: Int = WhisperAudioConfig.nFft,
        nMels: Int
    ) -> [Float] {
        let nFreqs = nFft / 2 + 1
        let fMin = 0.0
        let fMax = Double(sampleRate) / 2.0

        let minMel = hzToMelSlaney(fMin)
        let maxMel = hzToMelSlaney(fMax)

        var melFreqs = [Double](repeating: 0, count: nMels + 2)
        for i in 0 ..< (nMels + 2) {
            let mel = minMel + (maxMel - minMel) * Double(i) / Double(nMels + 1)
            melFreqs[i] = melToHzSlaney(mel)
        }

        var fftFreqs = [Double](repeating: 0, count: nFreqs)
        for k in 0 ..< nFreqs {
            fftFreqs[k] = Double(k) * Double(sampleRate) / Double(nFft)
        }

        var weights = [Float](repeating: 0, count: nMels * nFreqs)
        for i in 0 ..< nMels {
            let lower = melFreqs[i]
            let center = melFreqs[i + 1]
            let upper = melFreqs[i + 2]
            let lowerSpan = center - lower
            let upperSpan = upper - center
            let enorm = 2.0 / (upper - lower)

            for k in 0 ..< nFreqs {
                let f = fftFreqs[k]
                let leftSlope = (f - lower) / lowerSpan
                let rightSlope = (upper - f) / upperSpan
                let w = max(0.0, min(leftSlope, rightSlope)) * enorm
                weights[i * nFreqs + k] = Float(w)
            }
        }
        return weights
    }

    private static func hzToMelSlaney(_ freq: Double) -> Double {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp
        let logstep = log(6.4) / 27.0
        if freq >= minLogHz {
            return minLogMel + log(freq / minLogHz) / logstep
        }
        return freq / fSp
    }

    private static func melToHzSlaney(_ mel: Double) -> Double {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp
        let logstep = log(6.4) / 27.0
        if mel >= minLogMel {
            return minLogHz * exp(logstep * (mel - minLogMel))
        }
        return mel * fSp
    }

    // MARK: - Minimal Central-Directory ZIP Reader (STORED + DEFLATE)

    private static func extractZipEntry(named targetName: String, from archive: Data) throws -> Data? {
        let bytes = [UInt8](archive)
        let count = bytes.count
        guard count >= 22 else {
            throw WhisperError.invalidMelFilters("Archive too small (\(count) bytes)")
        }

        // Locate End of Central Directory (0x06054b50) scanning backwards from the tail.
        let minEocdOffset = max(0, count - 65_557)
        var eocdOffset: Int? = nil
        var pos = count - 22
        while pos >= minEocdOffset {
            if readUInt32LE(bytes, at: pos) == 0x0605_4b50 {
                eocdOffset = pos
                break
            }
            pos -= 1
        }
        guard let eocd = eocdOffset else {
            throw WhisperError.invalidMelFilters("Missing ZIP end-of-central-directory signature")
        }

        let entryCount = Int(readUInt16LE(bytes, at: eocd + 10))
        let cdOffset = Int(readUInt32LE(bytes, at: eocd + 16))
        var cursor = cdOffset

        for _ in 0 ..< entryCount {
            guard cursor + 46 <= count, readUInt32LE(bytes, at: cursor) == 0x0201_4b50 else {
                throw WhisperError.invalidMelFilters("Malformed ZIP central directory header")
            }
            let method = readUInt16LE(bytes, at: cursor + 10)
            let compressedSize = Int(readUInt32LE(bytes, at: cursor + 20))
            let uncompressedSize = Int(readUInt32LE(bytes, at: cursor + 24))
            let nameLen = Int(readUInt16LE(bytes, at: cursor + 28))
            let extraLen = Int(readUInt16LE(bytes, at: cursor + 30))
            let commentLen = Int(readUInt16LE(bytes, at: cursor + 32))
            let localHeaderOffset = Int(readUInt32LE(bytes, at: cursor + 42))

            let nameStart = cursor + 46
            let nameEnd = nameStart + nameLen
            guard nameEnd <= count else {
                throw WhisperError.invalidMelFilters("ZIP filename out of bounds")
            }
            let name = String(decoding: bytes[nameStart ..< nameEnd], as: UTF8.self)
            cursor = nameEnd + extraLen + commentLen

            guard name == targetName else { continue }

            guard localHeaderOffset + 30 <= count,
                readUInt32LE(bytes, at: localHeaderOffset) == 0x0403_4b50
            else {
                throw WhisperError.invalidMelFilters("Malformed ZIP local header for \(targetName)")
            }
            let localNameLen = Int(readUInt16LE(bytes, at: localHeaderOffset + 26))
            let localExtraLen = Int(readUInt16LE(bytes, at: localHeaderOffset + 28))
            let payloadStart = localHeaderOffset + 30 + localNameLen + localExtraLen
            let payloadEnd = payloadStart + compressedSize
            guard payloadEnd <= count else {
                throw WhisperError.invalidMelFilters("ZIP payload out of bounds for \(targetName)")
            }

            if method == 0 {
                return Data(bytes[payloadStart ..< payloadEnd])
            } else if method == 8 {
                #if canImport(Compression)
                var dst = [UInt8](repeating: 0, count: max(uncompressedSize, 1))
                let decodedCount: Int = bytes.withUnsafeBufferPointer { srcBuf in
                    guard let base = srcBuf.baseAddress else { return 0 }
                    return dst.withUnsafeMutableBufferPointer { dstBuf in
                        guard let dstBase = dstBuf.baseAddress else { return 0 }
                        return compression_decode_buffer(
                            dstBase,
                            uncompressedSize,
                            base.advanced(by: payloadStart),
                            compressedSize,
                            nil,
                            COMPRESSION_ZLIB
                        )
                    }
                }
                guard decodedCount == uncompressedSize else {
                    throw WhisperError.invalidMelFilters(
                        "Deflate size mismatch for \(targetName): got \(decodedCount), expected \(uncompressedSize)"
                    )
                }
                return Data(dst.prefix(decodedCount))
                #else
                throw WhisperError.invalidMelFilters(
                    "DEFLATE compression is unavailable without Compression framework")
                #endif
            } else {
                throw WhisperError.invalidMelFilters("Unsupported ZIP compression method \(method)")
            }
        }
        return nil
    }

    private static func parseFloat32NPY(
        _ data: Data,
        expectedRows: Int,
        expectedCols: Int
    ) throws -> [Float] {
        let bytes = [UInt8](data)
        guard bytes.count >= 10,
            bytes[0] == 0x93,
            bytes[1] == UInt8(ascii: "N"),
            bytes[2] == UInt8(ascii: "U"),
            bytes[3] == UInt8(ascii: "M"),
            bytes[4] == UInt8(ascii: "P"),
            bytes[5] == UInt8(ascii: "Y")
        else {
            throw WhisperError.invalidMelFilters("Invalid .npy magic header")
        }
        let major = bytes[6]
        let headerLen: Int
        let headerStart: Int
        if major == 1 {
            headerLen = Int(readUInt16LE(bytes, at: 8))
            headerStart = 10
        } else if major == 2 {
            guard bytes.count >= 12 else {
                throw WhisperError.invalidMelFilters("Truncated .npy v2 header")
            }
            headerLen = Int(readUInt32LE(bytes, at: 8))
            headerStart = 12
        } else {
            throw WhisperError.invalidMelFilters("Unsupported .npy version \(major)")
        }
        let payloadStart = headerStart + headerLen
        guard payloadStart <= bytes.count else {
            throw WhisperError.invalidMelFilters("Truncated .npy header text")
        }
        let headerText = String(decoding: bytes[headerStart ..< payloadStart], as: UTF8.self)
        guard headerText.contains("'<f4'") || headerText.contains("\"<f4\"") else {
            throw WhisperError.invalidMelFilters(
                "Expected little-endian float32 (<f4) in .npy header: \(headerText)")
        }
        guard headerText.contains("(\(expectedRows), \(expectedCols))") else {
            throw WhisperError.invalidMelFilters(
                "Expected shape (\(expectedRows), \(expectedCols)) in .npy header: \(headerText)"
            )
        }
        let expectedCount = expectedRows * expectedCols
        let expectedBytes = expectedCount * MemoryLayout<UInt32>.size
        guard bytes.count - payloadStart >= expectedBytes else {
            throw WhisperError.invalidMelFilters("Truncated .npy float32 payload")
        }

        var result = [Float](repeating: 0, count: expectedCount)
        for i in 0 ..< expectedCount {
            let bits = readUInt32LE(bytes, at: payloadStart + i * 4)
            result[i] = Float(bitPattern: bits)
        }
        return result
    }

    private static func readUInt16LE(_ bytes: [UInt8], at offset: Int) -> UInt16 {
        UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ bytes: [UInt8], at offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }
}
