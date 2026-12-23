import Foundation
import Testing
@testable import MLXWhisper

@Suite("MLXWhisper core contracts")
struct MLXWhisperTests {
    @Test("Decodes OpenAI/LibraxisAI config.json keys")
    func decodesMlxWhisperConfig() throws {
        let json = """
        {
          "n_mels": 128,
          "n_audio_ctx": 1500,
          "n_audio_state": 1280,
          "n_audio_head": 20,
          "n_audio_layer": 32,
          "n_vocab": 51866,
          "n_text_ctx": 448,
          "n_text_state": 1280,
          "n_text_head": 20,
          "n_text_layer": 4,
          "quantization": { "group_size": 32, "bits": 8 },
          "model_type": "whisper"
        }
        """
        let cfg = try JSONDecoder().decode(WhisperConfig.self, from: Data(json.utf8))
        #expect(cfg.numMelBins == 128)
        #expect(cfg.vocabSize == 51866)
        #expect(cfg.dModel == 1280)
        #expect(cfg.encoderLayers == 32)
        #expect(cfg.decoderLayers == 4)
        #expect(cfg.encoderFfnDim == 5120)
        #expect(cfg.decoderFfnDim == 5120)
    }

    @Test("Remaps quantized MLX Whisper safetensors keys including scales and biases")
    func remapsQuantizedMlxKeys() {
        #expect(WhisperModel.remapMlxWhisperKey("decoder.token_embedding.weight") == "model.decoder.embed_tokens.weight")
        #expect(WhisperModel.remapMlxWhisperKey("decoder.token_embedding.scales") == "model.decoder.embed_tokens.scales")
        #expect(WhisperModel.remapMlxWhisperKey("decoder.token_embedding.biases") == "model.decoder.embed_tokens.biases")
        #expect(WhisperModel.remapMlxWhisperKey("encoder.blocks.0.attn.query.scales") == "model.encoder.layers.0.self_attn.q_proj.scales")
        #expect(WhisperModel.remapMlxWhisperKey("encoder.blocks.0.attn.key.biases") == "model.encoder.layers.0.self_attn.k_proj.biases")
        #expect(WhisperModel.remapMlxWhisperKey("decoder.blocks.3.cross_attn.out.bias") == "model.decoder.layers.3.encoder_attn.out_proj.bias")
        #expect(WhisperModel.remapMlxWhisperKey("decoder.blocks.3.mlp1.scales") == "model.decoder.layers.3.fc1.scales")
        #expect(WhisperModel.remapMlxWhisperKey("encoder.ln_post.weight") == "model.encoder.layer_norm.weight")
        #expect(WhisperModel.remapMlxWhisperKey("decoder.ln.bias") == "model.decoder.layer_norm.bias")
    }

    @Test("splitWindow preserves single-segment opening timestamp and clamps end")
    func splitWindowSingleSegmentStartAndClamp() {
        let tsBegin = 50365
        // Opening timestamp 2.40s (120), text tokens [100, 101], closing timestamp 14.00s (700) on 12.00s clip (1200 frames)
        let tokens = [tsBegin + 120, 100, 101, tsBegin + 700]
        let split = WhisperDecoding.splitWindow(tokens: tokens, timestampBegin: tsBegin, segmentFrames: 1200)
        #expect(split.segments.count == 1)
        #expect(abs(split.segments[0].start - 2.40) < 1e-6)
        #expect(abs(split.segments[0].end - 12.00) < 1e-6)
        #expect(split.seekFrames == 1200)
    }

    @Test("splitWindow cuts paired timestamps and computes seekFrames")
    func splitWindowMultipleSegments() {
        let tsBegin = 50365
        // [0.00, 10, 2.00, 2.00, 20, 5.00]
        let tokens = [tsBegin, 10, tsBegin + 100, tsBegin + 100, 20, tsBegin + 250]
        let split = WhisperDecoding.splitWindow(tokens: tokens, timestampBegin: tsBegin, segmentFrames: 3000)
        #expect(split.segments.count == 2)
        #expect(abs(split.segments[0].start - 0.0) < 1e-6)
        #expect(abs(split.segments[0].end - 2.0) < 1e-6)
        #expect(abs(split.segments[1].start - 2.0) < 1e-6)
        #expect(abs(split.segments[1].end - 5.0) < 1e-6)
        // Single timestamp ending advances through the whole window.
        #expect(split.seekFrames == 3000)
    }

    @Test("detectRepetitionLoop allows legitimate 5x speech repeats and catches runaway loops")
    func repetitionLoopDetection() {
        #expect(WhisperDecoding.detectRepetitionLoop(textTokens: [1, 2, 3, 4, 5]) == nil)
        // Legitimate 5x repeated word (e.g. "pięć, pięć, pięć, pięć, pięć") must NOT trigger.
        let fiveRepeats = Array(repeating: [10, 20, 30], count: 5).flatMap { $0 }
        #expect(WhisperDecoding.detectRepetitionLoop(textTokens: fiveRepeats) == nil)
        // 12x single-token runaway triggers and trims 11 tokens.
        #expect(WhisperDecoding.detectRepetitionLoop(textTokens: [1] + Array(repeating: 9, count: 12)) == 11)
        // 8x 2-token cycle triggers and trims 14 tokens.
        let cycle = [5] + Array(repeating: [10, 20], count: 8).flatMap { $0 }
        #expect(WhisperDecoding.detectRepetitionLoop(textTokens: cycle) == 14)
    }

    @Test("applyTimestampRules forces opening timestamp and enforces monotonicity")
    func timestampRules() {
        let vocab = 51866
        let tsBegin = 50365
        let eot = 50257
        let noTs = 50364

        // Step 0: must pick a timestamp token (>= 50365) and respect maxWindowTimestampIndex.
        var logits = [Float](repeating: 0.0, count: vocab)
        logits[100] = 10.0 // text token should be suppressed at step 0
        logits[tsBegin + 10] = 3.0
        logits[tsBegin + 800] = 9.0 // beyond 10s window (500) -> suppressed
        WhisperDecoding.applyTimestampRules(
            &logits,
            generated: [],
            timestampBegin: tsBegin,
            endOfText: eot,
            noTimestamps: noTs,
            maxInitialTimestampIndex: nil,
            maxWindowTimestampIndex: 500
        )
        #expect(logits[100] == -.infinity)
        #expect(logits[noTs] == -.infinity)
        #expect(logits[tsBegin + 800] == -.infinity)
        #expect(WhisperDecoding.sampleToken(logits: logits, temperature: 0) == tsBegin + 10)
    }

    @Test("Pure-Swift Slaney mel filterbank matches OpenAI mel_filters.npz when present")
    func slaneyMatchesPinnedNPZIfPresent() throws {
        guard let configuredDir = ProcessInfo.processInfo.environment["MLX_WHISPER_TEST_MODEL_DIR"],
            !configuredDir.isEmpty
        else { return }
        let cachedNPZ = URL(fileURLWithPath: configuredDir).appendingPathComponent("mel_filters.npz")
        guard FileManager.default.fileExists(atPath: cachedNPZ.path) else { return }

        for nMels in [80, 128] {
            let npz = try WhisperMelFilters.loadFromNPZ(url: cachedNPZ, nMels: nMels)
            let computed = WhisperMelFilters.computeSlaneyFilterbank(nMels: nMels)
            #expect(npz.count == computed.count)
            var maxDiff: Float = 0
            for i in 0..<npz.count {
                let d = abs(npz[i] - computed[i])
                if d > maxDiff { maxDiff = d }
            }
            #expect(maxDiff < 1e-5, "Slaney mismatch for nMels=\(nMels): maxDiff=\(maxDiff)")
        }
    }

    @Test("Tokenizer loads tokenizer.json-only LibraxisAI bundle with exact v3 turbo IDs")
    func tokenizerLoadsLibraxisBundleIfPresent() throws {
        guard let configuredDir = ProcessInfo.processInfo.environment["MLX_WHISPER_TEST_MODEL_DIR"],
            !configuredDir.isEmpty
        else { return }
        let modelDir = URL(fileURLWithPath: configuredDir)
        guard FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("tokenizer.json").path) else {
            return
        }
        let cfgData = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        let cfg = try JSONDecoder().decode(WhisperConfig.self, from: cfgData)
        let tok = try WhisperTokenizer(modelDirectory: modelDir, baseConfig: cfg, generationConfig: nil)

        #expect(tok.isMultilingual == true)
        #expect(tok.startOfTranscriptId == 50258)
        #expect(tok.endOfTextId == 50257)
        #expect(tok.resolveLanguage("pl") == 50269)
        #expect(tok.resolveLanguage("Polish") == 50269)
        #expect(tok.transcribeId == 50360)
        #expect(tok.noSpeechId == 50363)
        #expect(tok.noTimestampsId == 50364)
        #expect(tok.timestampBeginId == 50365)
        #expect(tok.defaultSuppressTokens.contains(50363))
        #expect(!tok.defaultSuppressTokens.contains(50257))
    }
}
