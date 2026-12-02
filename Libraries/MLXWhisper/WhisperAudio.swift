import Foundation
import MLX

#if canImport(AVFoundation)
@preconcurrency import AVFoundation
#endif

/// Native Apple audio decoding (`AVAssetReader` -> 16 kHz mono Float32 PCM) and
/// MLX log-mel spectrogram computation for Whisper.
public enum WhisperAudio {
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
    static func logMelSpectrogram(_ audio: MLXArray, melFilters: MLXArray) -> MLXArray {
        let nFft = WhisperAudioConfig.nFft
        let hop = WhisperAudioConfig.hopLength
        let nMels = melFilters.dim(0)

        let nIdx = MLXArray(0 ..< nFft).asType(.float32)
        let window = 0.5 * (1.0 - cos((2.0 * Float.pi * nIdx) / Float(nFft)))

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
    static func encoderFeatures(audio: MLXArray, melFilters: MLXArray) -> MLXArray {
        let window = padOrTrimToWindow(audio)
        let mel = logMelSpectrogram(window, melFilters: melFilters)
        return mel.transposed(1, 0).expandedDimensions(axis: 0)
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
