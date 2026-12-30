import Foundation
import MLX

#if canImport(AVFoundation)
@preconcurrency import AVFoundation
#endif

#if canImport(AudioToolbox)
import AudioToolbox
#endif

/// Native Apple audio decoding (in-memory `AudioToolbox` or `AVAssetReader` ->
/// 16 kHz mono Float32 PCM) and MLX log-mel spectrogram computation for Whisper.
public enum WhisperAudio {
    /// Decode encoded audio bytes (WAV, MP3, M4A, MP4, AAC, FLAC, CAF, AIFF)
    /// into 16 kHz mono Float32 PCM samples **entirely in memory** via
    /// `AudioToolbox` (`AudioFileOpenWithCallbacks` + `ExtAudioFileWrapAudioFileID`).
    /// Performs zero disk I/O and never touches temporary files.
    public static func loadPCM16kMono(
        from data: Data,
        fileExtension: String? = nil
    ) throws -> [Float] {
        guard !data.isEmpty else {
            throw WhisperError.audioLoadFailed("Audio data is empty.")
        }

        #if canImport(AudioToolbox)
        let context = InMemoryAudioBuffer(data: data)
        return try withExtendedLifetime(context) {
            let clientData = Unmanaged.passUnretained(context).toOpaque()
            let hint = audioFileTypeHint(for: fileExtension)

            var audioFileID: AudioFileID?
            var openStatus = AudioFileOpenWithCallbacks(
                clientData,
                inMemoryAudioReadProc,
                nil,
                inMemoryAudioGetSizeProc,
                nil,
                hint,
                &audioFileID
            )
            if openStatus != noErr, hint != 0 {
                audioFileID = nil
                openStatus = AudioFileOpenWithCallbacks(
                    clientData,
                    inMemoryAudioReadProc,
                    nil,
                    inMemoryAudioGetSizeProc,
                    nil,
                    0,
                    &audioFileID
                )
            }
            guard openStatus == noErr, let audioFileID else {
                throw WhisperError.audioLoadFailed(
                    "AudioFileOpenWithCallbacks failed (OSStatus \(openStatus)).")
            }
            defer { AudioFileClose(audioFileID) }

            var extFile: ExtAudioFileRef?
            let wrapStatus = ExtAudioFileWrapAudioFileID(audioFileID, false, &extFile)
            guard wrapStatus == noErr, let extFile else {
                throw WhisperError.audioLoadFailed(
                    "ExtAudioFileWrapAudioFileID failed (OSStatus \(wrapStatus)).")
            }
            defer { ExtAudioFileDispose(extFile) }

            var sourceFormat = AudioStreamBasicDescription()
            var sourceFormatSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
            let hasSourceFormat =
                ExtAudioFileGetProperty(
                    extFile, kExtAudioFileProperty_FileDataFormat, &sourceFormatSize, &sourceFormat)
                == noErr
            // Decode at the source channel count and average channels in Swift:
            // ExtAudioFile's default 2->1 downmix drops the right channel on macOS.
            let channelCount = hasSourceFormat ? max(1, Int(sourceFormat.mChannelsPerFrame)) : 1
            let bytesPerSample = MemoryLayout<Float>.size
            let bytesPerFrame = bytesPerSample * channelCount

            var clientFormat = AudioStreamBasicDescription(
                mSampleRate: Double(WhisperAudioConfig.sampleRate),
                mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                mBytesPerPacket: UInt32(bytesPerFrame),
                mFramesPerPacket: 1,
                mBytesPerFrame: UInt32(bytesPerFrame),
                mChannelsPerFrame: UInt32(channelCount),
                mBitsPerChannel: UInt32(bytesPerSample * 8),
                mReserved: 0
            )
            let formatStatus = ExtAudioFileSetProperty(
                extFile,
                kExtAudioFileProperty_ClientDataFormat,
                UInt32(MemoryLayout<AudioStreamBasicDescription>.size),
                &clientFormat
            )
            guard formatStatus == noErr else {
                throw WhisperError.audioLoadFailed(
                    "ExtAudioFileSetProperty(ClientDataFormat) failed (OSStatus \(formatStatus)).")
            }

            let chunkFrames = 16_384
            var chunk = [Float](repeating: 0, count: chunkFrames * channelCount)
            var samples: [Float] = []

            var totalSourceFrames: Int64 = 0
            var totalSourceFramesSize = UInt32(MemoryLayout<Int64>.size)
            if hasSourceFormat,
                ExtAudioFileGetProperty(
                    extFile, kExtAudioFileProperty_FileLengthFrames, &totalSourceFramesSize,
                    &totalSourceFrames) == noErr,
                sourceFormat.mSampleRate > 0,
                totalSourceFrames > 0
            {
                let estimated = Int(
                    (Double(totalSourceFrames) * Double(WhisperAudioConfig.sampleRate)
                        / sourceFormat.mSampleRate).rounded(.up))
                samples.reserveCapacity(min(max(estimated, 0), WhisperAudioConfig.sampleRate * 600))
            }

            let channelScale = 1.0 / Float(channelCount)
            while true {
                var framesToRead = UInt32(chunkFrames)
                let readStatus: OSStatus = chunk.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return kAudioFileInvalidFileError }
                    var bufferList = AudioBufferList(
                        mNumberBuffers: 1,
                        mBuffers: AudioBuffer(
                            mNumberChannels: UInt32(channelCount),
                            mDataByteSize: UInt32(chunkFrames * bytesPerFrame),
                            mData: base
                        )
                    )
                    return ExtAudioFileRead(extFile, &framesToRead, &bufferList)
                }
                guard readStatus == noErr else {
                    throw WhisperError.audioLoadFailed(
                        "ExtAudioFileRead failed (OSStatus \(readStatus)).")
                }
                if framesToRead == 0 {
                    break
                }
                let count = Int(framesToRead)
                if channelCount == 1 {
                    samples.append(contentsOf: chunk[0 ..< count])
                } else {
                    samples.reserveCapacity(samples.count + count)
                    for frame in 0 ..< count {
                        let base = frame * channelCount
                        var sum: Float = 0
                        for ch in 0 ..< channelCount {
                            sum += chunk[base + ch]
                        }
                        samples.append(sum * channelScale)
                    }
                }
            }
            return samples
        }
        #else
        throw WhisperError.audioLoadFailed("In-memory audio decoding is not supported on this platform.")
        #endif
    }

    #if canImport(AudioToolbox)
    private static func audioFileTypeHint(for fileExtension: String?) -> AudioFileTypeID {
        guard let raw = fileExtension else { return 0 }
        let normalized = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .trimmingCharacters(in: CharacterSet(charactersIn: "."))
        switch normalized {
        case "wav", "wave":
            return kAudioFileWAVEType
        case "mp3":
            return kAudioFileMP3Type
        case "m4a":
            return kAudioFileM4AType
        case "mp4":
            return kAudioFileMPEG4Type
        case "aac":
            return kAudioFileAAC_ADTSType
        case "flac":
            return kAudioFileFLACType
        case "caf":
            return kAudioFileCAFType
        case "aif", "aiff":
            return kAudioFileAIFFType
        default:
            return 0
        }
    }
    #endif

    /// Decode any AVFoundation-supported media file (WAV, MP3, M4A, MOV, MP4, AAC, AIFF)
    /// into 16 kHz mono Float32 PCM samples. 100% App Sandbox compatible, zero ffmpeg.
    public static func loadPCM16kMono(from url: URL) async throws -> [Float] {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw WhisperError.audioLoadFailed("File does not exist: \(url.path)")
        }

        #if canImport(AVFoundation)
        let asset = AVURLAsset(url: url)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        guard let track = audioTracks.first else {
            throw WhisperError.audioLoadFailed("No audio track found in \(url.lastPathComponent)")
        }

        let reader: AVAssetReader
        do {
            reader = try AVAssetReader(asset: asset)
        } catch {
            throw WhisperError.audioLoadFailed("AVAssetReader init failed: \(error.localizedDescription)")
        }

        let outputSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: WhisperAudioConfig.sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        let trackOutput = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
        trackOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(trackOutput) else {
            throw WhisperError.audioLoadFailed("Cannot attach PCM track output for \(url.lastPathComponent)")
        }
        reader.add(trackOutput)

        guard reader.startReading() else {
            let reason = reader.error?.localizedDescription ?? "unknown AVAssetReader start error"
            throw WhisperError.audioLoadFailed(reason)
        }

        var samples: [Float] = []
        samples.reserveCapacity(WhisperAudioConfig.sampleRate * 30)

        while reader.status == .reading {
            guard let sampleBuffer = trackOutput.copyNextSampleBuffer() else { break }
            guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }
            var totalLength = 0
            var dataPointer: UnsafeMutablePointer<Int8>?
            let status = CMBlockBufferGetDataPointer(
                blockBuffer,
                atOffset: 0,
                lengthAtOffsetOut: nil,
                totalLengthOut: &totalLength,
                dataPointerOut: &dataPointer
            )
            guard status == kCMBlockBufferNoErr, let ptr = dataPointer, totalLength > 0 else {
                continue
            }
            let floatCount = totalLength / MemoryLayout<Float>.size
            let floatPtr = UnsafeRawPointer(ptr).bindMemory(to: Float.self, capacity: floatCount)
            samples.append(contentsOf: UnsafeBufferPointer(start: floatPtr, count: floatCount))
        }

        if reader.status == .failed {
            let reason = reader.error?.localizedDescription ?? "AVAssetReader failed"
            throw WhisperError.audioLoadFailed(reason)
        }
        return samples
        #else
        throw WhisperError.audioLoadFailed("Audio decoding is not supported on this platform.")
        #endif
    }

    /// Contiguous sample range for one `<= 30 s` Whisper encoder window.
    public struct AudioWindow: Sendable, Equatable {
        public let index: Int
        public let startSample: Int
        public let endSample: Int

        public var sampleCount: Int { endSample - startSample }
        public var startSeconds: Double { Double(startSample) / Double(WhisperAudioConfig.sampleRate) }
        public var durationSeconds: Double {
            Double(sampleCount) / Double(WhisperAudioConfig.sampleRate)
        }
    }

    /// Split 16 kHz mono PCM into contiguous non-overlapping `<= maxWindowSeconds` windows,
    /// snapping interior splits to the lowest-RMS-energy valley in `[searchStartSeconds, maxWindowSeconds]`.
    public static func splitIntoWindows(
        samples: [Float],
        maxWindowSeconds: Double = Double(WhisperAudioConfig.chunkLengthSeconds),
        searchStartSeconds: Double = 25.0
    ) -> [AudioWindow] {
        let total = samples.count
        guard total > 0 else { return [] }

        let sampleRate = WhisperAudioConfig.sampleRate
        let hop = WhisperAudioConfig.hopLength
        let maxSamples = max(hop, min(WhisperAudioConfig.chunkLengthSamples, Int((maxWindowSeconds * Double(sampleRate)).rounded(.down))))
        guard total > maxSamples else {
            return [AudioWindow(index: 0, startSample: 0, endSample: total)]
        }

        let searchStartSamples = max(hop, min(maxSamples, Int((searchStartSeconds * Double(sampleRate)).rounded(.down))))
        // Align interior cuts to STFT hop boundaries so window timestamps line up cleanly.
        let rmsWindow = min(maxSamples, max(hop, sampleRate / 20))  // 50 ms RMS window

        // Build prefix sums of squared samples only once for O(1) RMS lookup per candidate cut.
        var prefixEnergy = [Double](repeating: 0.0, count: total + 1)
        samples.withUnsafeBufferPointer { src in
            for i in 0 ..< total {
                let v = Double(src[i])
                prefixEnergy[i + 1] = prefixEnergy[i] + v * v
            }
        }

        var windows: [AudioWindow] = []
        var cursor = 0
        var windowIndex = 0
        while cursor < total {
            let remaining = total - cursor
            if remaining <= maxSamples {
                windows.append(AudioWindow(index: windowIndex, startSample: cursor, endSample: total))
                break
            }

            let latestCut = cursor + ((maxSamples / hop) * hop)
            let earliestCut = min(latestCut, cursor + max(hop, (searchStartSamples / hop) * hop))
            var bestCut = latestCut
            var bestEnergy = Double.infinity

            // Walk backwards with strict `<` so uniform/silent audio cuts cleanly at maxSamples.
            let halfWindow = rmsWindow / 2
            var candidate = latestCut
            while candidate >= earliestCut {
                let lo = max(cursor, candidate - halfWindow)
                let hi = min(total, candidate + halfWindow)
                let count = hi - lo
                let meanSq = count > 0 ? (prefixEnergy[hi] - prefixEnergy[lo]) / Double(count) : 0.0
                if meanSq < bestEnergy {
                    bestEnergy = meanSq
                    bestCut = candidate
                }
                candidate -= hop
            }

            if bestCut <= cursor {
                bestCut = min(total, cursor + maxSamples)
            }
            windows.append(AudioWindow(index: windowIndex, startSample: cursor, endSample: bestCut))
            cursor = bestCut
            windowIndex += 1
        }
        return windows
    }

    /// Build the cached Hann analysis window for Whisper STFT.
    static func makeHannWindow() -> MLXArray {
        let nFft = WhisperAudioConfig.nFft
        let nIdx = MLXArray(0 ..< nFft).asType(.float32)
        return 0.5 * (1.0 - cos((2.0 * Float.pi * nIdx) / Float(nFft)))
    }

    /// Pad or trim a 1D waveform to the 30 s window Whisper expects.
    static func padOrTrimToWindow(_ audio: MLXArray) -> MLXArray {
        let target = WhisperAudioConfig.chunkLengthSamples
        let n = audio.dim(0)
        if n == target { return audio }
        if n > target { return audio[0 ..< target] }
        return MLX.padded(audio, widths: [.init((0, target - n))])
    }

    /// Compute the log-mel spectrogram for a 1D, 16 kHz, mono waveform.
    /// `melFilters` has shape `[nMels, nFft / 2 + 1]`. Output shape is `[nMels, nFrames]`.
    static func logMelSpectrogram(
        _ audio: MLXArray,
        melFilters: MLXArray,
        window cachedWindow: MLXArray? = nil
    ) -> MLXArray {
        let nFft = WhisperAudioConfig.nFft
        let hop = WhisperAudioConfig.hopLength
        let nMels = melFilters.dim(0)
        let window = cachedWindow ?? makeHannWindow()

        let mono: MLXArray = audio.ndim > 1 ? audio.reshaped([-1]) : audio
        let padded = reflectPad(mono.asType(.float32), pad: nFft / 2)

        let nSamples = padded.dim(0)
        let nFrames = nSamples >= nFft ? 1 + (nSamples - nFft) / hop : 0
        if nFrames <= 0 {
            return MLXArray.zeros([nMels, 0], type: Float.self)
        }

        let framesView = asStrided(
            padded,
            [nFrames, nFft],
            strides: [hop, 1],
            offset: 0
        )
        let windowed = framesView * window.expandedDimensions(axis: 0)
        let spectrum = MLXFFT.rfft(windowed, axis: -1)
        var magnitudes = MLX.abs(spectrum).square()

        // Drop the last frame to match torch.stft(center=True).
        if magnitudes.shape[0] > 0 {
            magnitudes = magnitudes[0 ..< (magnitudes.shape[0] - 1), 0...]
        }
        magnitudes = magnitudes.transposed(1, 0)

        var melSpec = MLX.matmul(melFilters, magnitudes)

        melSpec = MLX.maximum(melSpec, MLXArray(Float(1e-10)))
        var logSpec = MLX.log10(melSpec)
        let dynamicFloor = logSpec.max() - MLXArray(Float(8.0))
        logSpec = MLX.maximum(logSpec, dynamicFloor)
        logSpec = (logSpec + MLXArray(Float(4.0))) / MLXArray(Float(4.0))
        return logSpec
    }

    /// Pad/trim to 30 s and return the encoder's input features `[1, nFrames, nMels]`.
    static func encoderFeatures(
        audio: MLXArray,
        melFilters: MLXArray,
        window cachedWindow: MLXArray? = nil
    ) -> MLXArray {
        let padded = padOrTrimToWindow(audio)
        let mel = logMelSpectrogram(padded, melFilters: melFilters, window: cachedWindow)
        return mel.transposed(1, 0).expandedDimensions(axis: 0)
    }

    /// Compute per-sample log-mel spectrograms and stack into `[B, nFrames, nMels]`.
    /// Each item computes its own `logSpec.max()` floor so loud clips never mask quiet clips.
    static func encoderFeaturesBatch(
        audios: [MLXArray],
        melFilters: MLXArray,
        window cachedWindow: MLXArray? = nil
    ) -> MLXArray {
        precondition(!audios.isEmpty, "encoderFeaturesBatch requires at least one audio window")
        let window = cachedWindow ?? makeHannWindow()
        let features = audios.map { audio -> MLXArray in
            let padded = padOrTrimToWindow(audio)
            return logMelSpectrogram(padded, melFilters: melFilters, window: window)
                .transposed(1, 0)
        }
        if features.count == 1 {
            return features[0].expandedDimensions(axis: 0)
        }
        return MLX.stacked(features, axis: 0)
    }

    private static func reflectPad(_ audio: MLXArray, pad: Int) -> MLXArray {
        if pad <= 0 { return audio }
        let n = audio.dim(0)
        if n <= 1 {
            return MLX.padded(audio, widths: [.init((pad, pad))])
        }
        let leftCount = min(pad, n - 1)
        let rightCount = min(pad, n - 1)
        let leftSrc = audio[1 ... leftCount]
        let rightSrc = audio[(n - 1 - rightCount) ..< (n - 1)]
        let left = reverseAlongFirstAxis(leftSrc)
        let right = reverseAlongFirstAxis(rightSrc)
        var pieces: [MLXArray] = []
        if leftCount < pad {
            pieces.append(MLXArray.zeros([pad - leftCount], type: Float.self))
        }
        pieces.append(left)
        pieces.append(audio)
        pieces.append(right)
        if rightCount < pad {
            pieces.append(MLXArray.zeros([pad - rightCount], type: Float.self))
        }
        return MLX.concatenated(pieces, axis: 0)
    }

    private static func reverseAlongFirstAxis(_ array: MLXArray) -> MLXArray {
        let n = array.dim(0)
        if n <= 1 { return array }
        let idx = MLXArray((0 ..< n).reversed().map { Int32($0) })
        return array[idx]
    }
}

#if canImport(AudioToolbox)
private final class InMemoryAudioBuffer {
    let data: Data

    init(data: Data) {
        self.data = data
    }

    func read(
        position: Int64,
        requestCount: UInt32,
        buffer: UnsafeMutableRawPointer
    ) -> (status: OSStatus, bytesRead: UInt32) {
        guard position >= 0 else {
            return (kAudioFilePositionError, 0)
        }
        let total = Int64(data.count)
        guard position <= total else {
            return (kAudioFilePositionError, 0)
        }
        let available = Int(total - position)
        let toCopy = min(available, Int(requestCount))
        if toCopy > 0 {
            let start = data.index(data.startIndex, offsetBy: Int(position))
            let end = data.index(start, offsetBy: toCopy)
            data.copyBytes(to: buffer.assumingMemoryBound(to: UInt8.self), from: start ..< end)
        }
        return (noErr, UInt32(toCopy))
    }
}

private func inMemoryAudioReadProc(
    inClientData: UnsafeMutableRawPointer,
    inPosition: Int64,
    requestCount: UInt32,
    buffer: UnsafeMutableRawPointer,
    actualCount: UnsafeMutablePointer<UInt32>
) -> OSStatus {
    let context = Unmanaged<InMemoryAudioBuffer>.fromOpaque(inClientData).takeUnretainedValue()
    let result = context.read(position: inPosition, requestCount: requestCount, buffer: buffer)
    actualCount.pointee = result.bytesRead
    return result.status
}

private func inMemoryAudioGetSizeProc(inClientData: UnsafeMutableRawPointer) -> Int64 {
    let context = Unmanaged<InMemoryAudioBuffer>.fromOpaque(inClientData).takeUnretainedValue()
    return Int64(context.data.count)
}
#endif
