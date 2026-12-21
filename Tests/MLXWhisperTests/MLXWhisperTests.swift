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
        #expect(
            WhisperModel.remapMlxWhisperKey("decoder.token_embedding.weight")
                == "model.decoder.embed_tokens.weight")
        #expect(
            WhisperModel.remapMlxWhisperKey("decoder.token_embedding.scales")
                == "model.decoder.embed_tokens.scales")
        #expect(
            WhisperModel.remapMlxWhisperKey("decoder.token_embedding.biases")
                == "model.decoder.embed_tokens.biases")
        #expect(
            WhisperModel.remapMlxWhisperKey("encoder.blocks.0.attn.query.scales")
                == "model.encoder.layers.0.self_attn.q_proj.scales")
        #expect(
            WhisperModel.remapMlxWhisperKey("encoder.blocks.0.attn.key.biases")
                == "model.encoder.layers.0.self_attn.k_proj.biases")
        #expect(
            WhisperModel.remapMlxWhisperKey("decoder.blocks.3.cross_attn.out.bias")
                == "model.decoder.layers.3.encoder_attn.out_proj.bias")
        #expect(
            WhisperModel.remapMlxWhisperKey("decoder.blocks.3.mlp1.scales")
                == "model.decoder.layers.3.fc1.scales")
        #expect(
            WhisperModel.remapMlxWhisperKey("encoder.ln_post.weight")
                == "model.encoder.layer_norm.weight")
        #expect(
            WhisperModel.remapMlxWhisperKey("decoder.ln.bias") == "model.decoder.layer_norm.bias")
    }

    @Test("splitWindow preserves single-segment opening timestamp and clamps end")
    func splitWindowSingleSegmentStartAndClamp() {
        let tsBegin = 50365
        // Opening timestamp 2.40s (120), text tokens [100, 101], closing timestamp 14.00s (700) on 12.00s clip (1200 frames)
        let tokens = [tsBegin + 120, 100, 101, tsBegin + 700]
        let split = WhisperDecoding.splitWindow(
            tokens: tokens, timestampBegin: tsBegin, segmentFrames: 1200)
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
        let split = WhisperDecoding.splitWindow(
            tokens: tokens, timestampBegin: tsBegin, segmentFrames: 3000)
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
        #expect(
            WhisperDecoding.detectRepetitionLoop(textTokens: [1] + Array(repeating: 9, count: 12))
                == 11)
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
        logits[100] = 10.0  // text token should be suppressed at step 0
        logits[tsBegin + 10] = 3.0
        logits[tsBegin + 800] = 9.0  // beyond 10s window (500) -> suppressed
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
        let cachedNPZ = URL(
            fileURLWithPath:
                "/Users/polyversai/.cache/huggingface/hub/models--LibraxisAI--whisper-large-v3-turbo-mlx-q8/snapshots/eab9cd60acde7d1d8e295cf78170378ac66eb61a/mel_filters.npz"
        )
        guard FileManager.default.fileExists(atPath: cachedNPZ.path) else { return }

        for nMels in [80, 128] {
            let npz = try WhisperMelFilters.loadFromNPZ(url: cachedNPZ, nMels: nMels)
            let computed = WhisperMelFilters.computeSlaneyFilterbank(nMels: nMels)
            #expect(npz.count == computed.count)
            var maxDiff: Float = 0
            for i in 0 ..< npz.count {
                let d = abs(npz[i] - computed[i])
                if d > maxDiff { maxDiff = d }
            }
            #expect(maxDiff < 1e-5, "Slaney mismatch for nMels=\(nMels): maxDiff=\(maxDiff)")
        }
    }

    @Test("Tokenizer loads tokenizer.json-only LibraxisAI bundle with exact v3 turbo IDs")
    func tokenizerLoadsLibraxisBundleIfPresent() throws {
        let modelDir = URL(
            fileURLWithPath:
                "/Users/polyversai/.cache/huggingface/hub/models--LibraxisAI--whisper-large-v3-turbo-mlx-q8/snapshots/eab9cd60acde7d1d8e295cf78170378ac66eb61a"
        )
        guard
            FileManager.default.fileExists(
                atPath: modelDir.appendingPathComponent("tokenizer.json").path)
        else {
            return
        }
        let cfgData = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        let cfg = try JSONDecoder().decode(WhisperConfig.self, from: cfgData)
        let tok = try WhisperTokenizer(
            modelDirectory: modelDir, baseConfig: cfg, generationConfig: nil)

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

        // Shallow-fusion hotword processor biases subword run and leaves -infinity masked.
        if let processor = WhisperHotwordLogitProcessor(
            tokenizer: tok,
            hotwords: [WhisperHotword(term: "Vetmedin", boost: 3.0)]
        ) {
            let tokenIds = tok.inner.encode(text: " Vetmedin", addSpecialTokens: false)
            if tokenIds.count >= 2 {
                var logits = [Float](repeating: 0.0, count: cfg.vocabSize)
                logits[tok.endOfTextId] = -.infinity
                processor.apply(generated: [tokenIds[0]], logits: &logits)
                #expect(logits[tokenIds[1]] > 0.0)
                #expect(logits[tok.endOfTextId] == -.infinity)
            }
        }
    }

    @Test("Compression ratio, silent-window gate, cross-segment loop, and quality flags")
    func decodingMetricsAndQualityFlags() {
        #expect(WhisperDecoding.compressionRatio(text: "") == 1.0)
        #expect(WhisperDecoding.compressionRatio(text: "U psa stwierdzono szmer skurczowy.") < 2.4)
        let runaway = String(repeating: "Dziękujemy za obejrzenie filmu. ", count: 20)
        #expect(WhisperDecoding.compressionRatio(text: runaway) > 2.4)

        // High no_speech_prob alone never drops confident speech.
        #expect(
            !WhisperDecoding.shouldSuppressSilentWindow(
                noSpeechProb: 0.75,
                noSpeechThreshold: 0.6,
                avgLogprob: -0.35,
                logprobThreshold: -1.0,
                hasTextTokens: true,
                degraded: false
            )
        )
        // High no_speech_prob + low avg_logprob drops silent hallucinations.
        #expect(
            WhisperDecoding.shouldSuppressSilentWindow(
                noSpeechProb: 0.75,
                noSpeechThreshold: 0.6,
                avgLogprob: -1.25,
                logprobThreshold: -1.0,
                hasTextTokens: true,
                degraded: false
            )
        )

        // Cross-segment phrase loop detection across 4 cycles of 4 tokens (16 tokens).
        let repeatedPhrase = Array(repeating: [11, 22, 33, 44], count: 4).flatMap { $0 }
        #expect(WhisperDecoding.detectCrossSegmentRepetition(textTokens: repeatedPhrase) == 12)

        // Multi-window aggregation preserves min no_speech_prob and token-weighted avg_logprob.
        let agg = WhisperDecoding.aggregateDecodeMetrics(
            windows: [
                .init(noSpeechProb: 0.40, avgLogprob: -0.60, compressionRatio: 1.2, tokenCount: 10),
                .init(noSpeechProb: 0.05, avgLogprob: -0.20, compressionRatio: 1.1, tokenCount: 30),
            ],
            fullText: "U psa stwierdzono szmer skurczowy drugiego stopnia."
        )
        #expect(agg.noSpeechProb == 0.05)
        #expect(abs((agg.avgLogprob ?? 0) - (-0.30)) < 1e-5)

        let flags = WhisperDecoding.qualityFlags(
            noSpeechProb: 0.45,
            avgLogprob: -0.82,
            compressionRatio: 2.15,
            discardedInWindow: true,
            unalignedPhraseGrain: true
        )
        #expect(
            flags == [
                "low_logprob",
                "high_no_speech",
                "high_compression_ratio",
                "discarded_hallucination_in_window",
                "unaligned_phrase_grain",
            ]
        )
    }

    @Test("DTW aligner solves synthetic QK attention path and proportional fallback is explicit")
    func syntheticDtwAndProportionalFallback() throws {
        // rows = 1 (no_timestamps) + 2 text tokens + 1 (eot) = 4 rows; frames = 60 (1.20 s).
        let frames = 60
        let makeRow: (Int) -> [Float] = { peak in
            (0 ..< frames).map { f in
                let d = Float(f - peak)
                return max(-10.0, 6.0 - 0.5 * d * d)
            }
        }
        let head = [
            makeRow(10),  // no_timestamps predicts word 0 onset (~10 -> 0.20 s)
            makeRow(25),  // word 0 end / word 1 start (~25 -> 0.50 s)
            makeRow(45),  // word 1 end (~45 -> 0.90 s)
            makeRow(55),  // eot
        ]
        let measured = WhisperAlignment.alignMeasuredWords(
            headQK: [head],
            sotPrefixLen: 0,
            wordTokenCounts: [1, 1],
            wordTexts: ["raz", "dwa"],
            contentFrames: frames
        )
        let words = try #require(measured)
        #expect(words.count == 2)
        #expect(words[0].text == "raz")
        #expect(words[1].text == "dwa")
        #expect(words[0].endSeconds > words[0].startSeconds)
        #expect(words[1].startSeconds >= words[0].endSeconds)
        #expect(words[1].endSeconds > words[1].startSeconds)

        let proportional = WhisperAlignment.proportionalWords(
            text: "pierwszy drugi",
            start: 1.0,
            end: 3.0
        )
        #expect(proportional.count == 2)
        #expect(proportional.allSatisfy { $0.timingSource == "proportional_split" })
        #expect(abs(proportional[0].start - 1.0) < 1e-6)
        #expect(abs(proportional[1].end - 3.0) < 1e-6)

        // When predictive onset (row 0 -> ~35) lands after word 0's DTW jump (row 1 -> ~10),
        // word 0 ("raz") gets end <= start while "dwa" is measured; alignMeasuredWords must
        // return nil rather than silently omitting "raz".
        let collapsedHead = [
            makeRow(35),
            makeRow(10),
            makeRow(45),
            makeRow(55),
        ]
        let collapsed = WhisperAlignment.alignMeasuredWords(
            headQK: [collapsedHead],
            sotPrefixLen: 0,
            wordTokenCounts: [1, 1],
            wordTexts: ["raz", "dwa"],
            contentFrames: frames
        )
        #expect(collapsed == nil)
    }

    @Test("disableNoSpeechSuppression bypasses silent-window gate and no-speech segment discard")
    func disableNoSpeechSuppressionBypassesThreshold() {
        #expect(WhisperTranscriptionOptions().disableNoSpeechSuppression == false)
        #expect(
            WhisperTranscriptionOptions(disableNoSpeechSuppression: true).disableNoSpeechSuppression
        )

        // Default (suppression enabled): high noSpeechProb + low avgLogprob suppresses the window.
        #expect(
            WhisperDecoding.shouldSuppressSilentWindow(
                noSpeechProb: 0.95,
                noSpeechThreshold: 0.6,
                avgLogprob: -1.5,
                logprobThreshold: -1.0,
                hasTextTokens: true,
                degraded: false
            )
        )
        // Explicit disableNoSpeechSuppression: true disables suppression regardless of threshold.
        #expect(
            !WhisperDecoding.shouldSuppressSilentWindow(
                noSpeechProb: 0.95,
                noSpeechThreshold: 0.6,
                avgLogprob: -1.5,
                logprobThreshold: -1.0,
                hasTextTokens: true,
                degraded: false,
                disableNoSpeechSuppression: true
            )
        )
        // Even with no text tokens or degraded retries, disableNoSpeechSuppression prevents suppression.
        #expect(
            !WhisperDecoding.shouldSuppressSilentWindow(
                noSpeechProb: 0.99,
                noSpeechThreshold: 0.1,
                avgLogprob: -2.0,
                logprobThreshold: -1.0,
                hasTextTokens: false,
                degraded: true,
                disableNoSpeechSuppression: true
            )
        )

        // Segment discard: default drops high noSpeechProb + low avgLogprob, disabled keeps it.
        #expect(
            WhisperDecoding.shouldDiscardSegment(
                noSpeechProb: 0.92,
                avgLogprob: -1.4,
                compressionRatio: 1.2,
                noSpeechThreshold: 0.6,
                logprobThreshold: -1.0,
                compressionRatioThreshold: 2.4
            )
        )
        #expect(
            !WhisperDecoding.shouldDiscardSegment(
                noSpeechProb: 0.92,
                avgLogprob: -1.4,
                compressionRatio: 1.2,
                noSpeechThreshold: 0.6,
                logprobThreshold: -1.0,
                compressionRatioThreshold: 2.4,
                disableNoSpeechSuppression: true
            )
        )
        // Compression-ratio runaway guard still fires even when no-speech suppression is disabled.
        #expect(
            WhisperDecoding.shouldDiscardSegment(
                noSpeechProb: 0.92,
                avgLogprob: -1.4,
                compressionRatio: 3.1,
                noSpeechThreshold: 0.6,
                logprobThreshold: -1.0,
                compressionRatioThreshold: 2.4,
                disableNoSpeechSuppression: true
            )
        )
    }
}
