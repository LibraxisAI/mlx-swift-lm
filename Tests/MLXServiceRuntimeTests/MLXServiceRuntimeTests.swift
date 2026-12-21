import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon
import MLXNN
import MLXServiceContract
import MLXVLM
import Testing
import os

@testable import MLXServiceRuntime
@testable import MLXWhisper

// MARK: - Deterministic Thermal & Fan Daemon Test Doubles

private final class MutableThermalEnvironment: MLXThermalEnvironmentProviding, Sendable {
    private struct State: Sendable {
        var level: MLXThermalLevel
        var lowPowerMode: Bool
        var hwModel: String
    }

    private let state: OSAllocatedUnfairLock<State>

    init(
        level: MLXThermalLevel = .nominal,
        lowPowerMode: Bool = false,
        hwModel: String = "Mac16,7"  // Laptop (MacBook Pro)
    ) {
        self.state = OSAllocatedUnfairLock(
            initialState: State(level: level, lowPowerMode: lowPowerMode, hwModel: hwModel))
    }

    func setLevel(_ level: MLXThermalLevel) {
        state.withLock { $0.level = level }
    }

    func setLowPowerMode(_ enabled: Bool) {
        state.withLock { $0.lowPowerMode = enabled }
    }

    func currentThermalLevel() -> MLXThermalLevel {
        state.withLock { $0.level }
    }

    func isLowPowerModeEnabled() -> Bool {
        state.withLock { $0.lowPowerMode }
    }

    func hardwareModelIdentifier() -> String {
        state.withLock { $0.hwModel }
    }
}

private final class MockThermalForgeDaemon: MLXFanDaemonTransport, Sendable {
    private struct State: Sendable {
        var dieTempC: Double?
        var maxRPM: Int
        var minRPM: Int
        var targetRPM: Int
        var actualRPM: Int
        var mode: String
        var ignoreNextAutoCount: Int
        var commands: [String]
    }

    private let state: OSAllocatedUnfairLock<State>

    init(
        dieTempC: Double? = 62.0,
        maxRPM: Int = 7800,
        minRPM: Int = 2300,
        ignoreNextAutoCount: Int = 0
    ) {
        self.state = OSAllocatedUnfairLock(
            initialState: State(
                dieTempC: dieTempC,
                maxRPM: maxRPM,
                minRPM: minRPM,
                targetRPM: minRPM,
                actualRPM: minRPM,
                mode: "auto",
                ignoreNextAutoCount: ignoreNextAutoCount,
                commands: []
            ))
    }

    func setDieTemp(_ temp: Double?) {
        state.withLock { $0.dieTempC = temp }
    }

    func recordedCommands() -> [String] {
        state.withLock { $0.commands }
    }

    func currentMode() -> String {
        state.withLock { $0.mode }
    }

    func send(command: String) -> String? {
        state.withLock { state in
            state.commands.append(command)
            if command == "status" {
                let tempJSON: String
                if let temp = state.dieTempC {
                    tempJSON = "\"TC0P\": \(temp), \"Battery\": 34.0"
                } else {
                    tempJSON = ""
                }
                return """
                    {"fans":[{"actual_rpm":\(state.actualRPM),"target_rpm":\(state.targetRPM),"min_rpm":\(state.minRPM),"max_rpm":\(state.maxRPM),"mode":"\(state.mode)","index":0}],"temperatures":{\(tempJSON)}}
                    """
            }
            if command == "auto" {
                if state.ignoreNextAutoCount > 0 {
                    state.ignoreNextAutoCount -= 1
                    // Simulate #201: daemon replies "ok" without dropping back to auto.
                    return "ok"
                }
                state.mode = "auto"
                state.targetRPM = state.minRPM
                state.actualRPM = state.minRPM
                return "ok"
            }
            if command.hasPrefix("set "),
                let rpm = Int(command.dropFirst(4).trimmingCharacters(in: .whitespaces))
            {
                state.mode = "manual"
                state.targetRPM = rpm
                state.actualRPM = rpm
                return "ok"
            }
            return "error: unknown command"
        }
    }
}

// MARK: - Synthetic Tiny Whisper Fixture Builder

private func createTinyWhisperModelDirectory(weightsFileName: String = "weights.safetensors")
    throws -> URL
{
    let dir = FileManager.default.temporaryDirectory
        .appendingPathComponent("mlx-service-whisper-test-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

    // Minimal tiny Whisper graph: 80 mel bins, 16 dModel, 2 heads, 1 encoder layer, 1 decoder layer, 34 vocab tokens.
    // Tokens:
    // 0: "o", 1: "k", 2: "ok"
    // 3: "<|endoftext|>"
    // 4: "<|startoftranscript|>"
    // 5: "<|en|>"
    // 6: "<|pl|>"
    // 7: "<|transcribe|>"
    // 8: "<|translate|>"
    // 9: "<|nospeech|>"
    // 10: "<|notimestamps|>"
    // 11..33: "<|0.00|>" .. "<|0.44|>"
    let configJSON = """
        {
          "model_type": "whisper",
          "d_model": 16,
          "encoder_layers": 1,
          "encoder_attention_heads": 2,
          "encoder_ffn_dim": 32,
          "decoder_layers": 1,
          "decoder_attention_heads": 2,
          "decoder_ffn_dim": 32,
          "num_mel_bins": 80,
          "max_source_positions": 1500,
          "max_target_positions": 64,
          "vocab_size": 34,
          "bos_token_id": 3,
          "eos_token_id": 3,
          "pad_token_id": 3,
          "decoder_start_token_id": 4,
          "scale_embedding": false
        }
        """
    try Data(configJSON.utf8).write(to: dir.appendingPathComponent("config.json"))

    let generationConfigJSON = """
        {
          "decoder_start_token_id": 4,
          "eos_token_id": 3,
          "no_timestamps_token_id": 10,
          "prev_sot_token_id": 3,
          "suppress_tokens": [],
          "begin_suppress_tokens": [],
          "alignment_heads": [[0, 0]],
          "lang_to_id": { "<|en|>": 5, "<|pl|>": 6 },
          "task_to_id": { "transcribe": 7, "translate": 8 }
        }
        """
    try Data(generationConfigJSON.utf8).write(
        to: dir.appendingPathComponent("generation_config.json"))

    var vocabEntries: [String] = [
        "\"o\": 0",
        "\"k\": 1",
        "\"ok\": 2",
        "\"<|endoftext|>\": 3",
        "\"<|startoftranscript|>\": 4",
        "\"<|en|>\": 5",
        "\"<|pl|>\": 6",
        "\"<|transcribe|>\": 7",
        "\"<|translate|>\": 8",
        "\"<|nospeech|>\": 9",
        "\"<|notimestamps|>\": 10",
    ]
    var addedTokensEntries: [String] = [
        #"{"id":3,"content":"<|endoftext|>","special":true}"#,
        #"{"id":4,"content":"<|startoftranscript|>","special":true}"#,
        #"{"id":5,"content":"<|en|>","special":true}"#,
        #"{"id":6,"content":"<|pl|>","special":true}"#,
        #"{"id":7,"content":"<|transcribe|>","special":true}"#,
        #"{"id":8,"content":"<|translate|>","special":true}"#,
        #"{"id":9,"content":"<|nospeech|>","special":true}"#,
        #"{"id":10,"content":"<|notimestamps|>","special":true}"#,
    ]
    for id in 11 ..< 34 {
        let ts = String(format: "<|%.2f|>", Double(id - 11) * 0.02)
        vocabEntries.append("\"\(ts)\": \(id)")
        addedTokensEntries.append(#"{"id":\#(id),"content":"\#(ts)","special":true}"#)
    }

    let tokenizerJSON = """
        {
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [\(addedTokensEntries.joined(separator: ","))],
          "normalizer": null,
          "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
          "post_processor": null,
          "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
          "model": {
            "type": "BPE",
            "vocab": {\(vocabEntries.joined(separator: ","))},
            "merges": ["o k"]
          }
        }
        """
    try Data(tokenizerJSON.utf8).write(to: dir.appendingPathComponent("tokenizer.json"))

    let config = try JSONDecoder().decode(WhisperConfig.self, from: Data(configJSON.utf8))
    let submodels = WhisperSubmodels(config: config)
    var arrays: [String: MLXArray] = [:]
    for (key, array) in submodels.parameters().flattened() {
        let fullKey = "model.\(key)"
        var tensor = MLXArray.zeros(array.shape, dtype: .float16)
        if fullKey == "model.encoder.conv1.weight" || fullKey == "model.encoder.conv2.weight",
            tensor.ndim == 3
        {
            // HuggingFace layout stores Conv1d as [out, in, kernel]; sanitizeHuggingFace transposes (0, 2, 1).
            tensor = tensor.transposed(0, 2, 1)
        }
        arrays[fullKey] = tensor
    }
    // Bias token 1 (<|endoftext|>) slightly through embed_tokens row 1? Actually with zero weights
    // logits are all 0.0: at step 0 applyTimestampRules picks timestamp <|0.00|> (id 9), and at
    // step 1 tie-break picks token 0 ("ok") or we can make embed_tokens row 1 (<|endoftext|>) tiny
    // positive after opening timestamp so decoding terminates immediately in <= 3 tokens!
    // Even simpler: all-zero weights produce opening timestamp (9), then token 0 ("ok"), etc., up to
    // runawayCap (~24 tokens for a 0.25s clip), finishing in ~5 ms on GPU!
    eval(Array(arrays.values))
    try MLX.save(arrays: arrays, url: dir.appendingPathComponent(weightsFileName))
    return dir
}

// MARK: - Test Suite

@Suite("MLXServiceRuntime Thermal & Streaming Substrate")
struct MLXServiceRuntimeTests {

    @Test("Built-in microphone enforces Mic-Lock and immediately cancels post-Stop soak drain")
    func builtInMicPreCalibrationAutoRestoreAndMicLock() async {
        let env = MutableThermalEnvironment(level: .fair, hwModel: "Mac16,7")
        let daemon = MockThermalForgeDaemon(dieTempC: 79.0, maxRPM: 7800, minRPM: 2300)
        let policy = MLXThermalPolicyConfiguration(
            quietTurnDelaySeconds: 0.0,
            soakTriggerCelsius: 68.0,
            soakReleaseCelsius: 58.0,
            soakHoldCapSeconds: 10.0,
            soakTargetFraction: 0.50,
            soakProbeIntervalSeconds: 0.05
        )
        let controller = MLXSmartThermalController(
            policy: policy, environment: env, fanTransport: daemon)

        // End a prior take while hot (79C > 68C) -> post-Stop soft heat-soak drain engages at 50% (3900 RPM).
        let afterStop = await controller.endCapture()
        #expect(afterStop.heatSoakDrainActive)
        #expect(afterStop.commandedFanRPM == 3900)
        #expect(daemon.currentMode() == "manual")

        // User immediately arms a new built-in mic recording: fans MUST return to "auto"
        // synchronously inside beginCapture BEFORE noise-floor calibration runs!
        let onRecord = await controller.beginCapture(profile: .builtInMicrophone)
        #expect(!onRecord.heatSoakDrainActive)
        #expect(onRecord.commandedFanRPM == nil)
        #expect(onRecord.captureProfile == .builtInMicrophone)
        #expect(daemon.currentMode() == "auto")

        // Even if die rises to 88C mid-recording, built-in Mic-Lock NEVER issues manual fan ramps.
        daemon.setDieTemp(88.0)
        let countBefore = daemon.recordedCommands().filter { $0.hasPrefix("set ") }.count
        _ = await controller.recordStreamingActivity()
        let countAfter = daemon.recordedCommands().filter { $0.hasPrefix("set ") }.count
        #expect(countAfter == countBefore)
        #expect(daemon.currentMode() == "auto")
    }

    @Test("External microphone applies quiet-turn delay and 5C downward hysteresis")
    func externalMicSteppedCoolingAndHysteresis() async throws {
        let env = MutableThermalEnvironment(level: .nominal, hwModel: "Mac16,7")
        let daemon = MockThermalForgeDaemon(dieTempC: 76.0, maxRPM: 7000, minRPM: 2200)
        let policy = MLXThermalPolicyConfiguration(
            quietTurnDelaySeconds: 0.08,
            stepHysteresisCelsius: 5.0
        )
        let controller = MLXSmartThermalController(
            policy: policy, environment: env, fanTransport: daemon)

        _ = await controller.beginCapture(profile: .externalMicrophone)

        // Within quietTurnDelaySeconds (80 ms), even 76C stays on quiet Apple auto.
        _ = await controller.recordStreamingActivity()
        #expect(daemon.currentMode() == "auto")

        try await Task.sleep(for: .milliseconds(100))
        _ = await controller.recordStreamingActivity()
        let snap1 = await controller.snapshot()
        // Level 1 on external laptop mic: 0.42 * 7000 = 2940 RPM.
        #expect(snap1.commandedFanRPM == 2940)
        #expect(daemon.currentMode() == "manual")

        // Cooling slightly to 71C (above 74 - 5 = 69C hysteresis floor) holds Level 1 without flapping.
        daemon.setDieTemp(71.0)
        _ = await controller.recordStreamingActivity()
        #expect(await controller.snapshot().commandedFanRPM == 2940)

        // Cooling to 68.5C (<= 69C) steps cleanly back to Apple auto.
        daemon.setDieTemp(68.5)
        _ = await controller.recordStreamingActivity()
        #expect(await controller.snapshot().commandedFanRPM == nil)
        #expect(daemon.currentMode() == "auto")
    }

    @Test(
        "Post-Stop heat-soak drain cools to release threshold, fails open without sensors, and retries unverified auto ack"
    )
    func postStopHeatSoakDrainAndVerifiedRestoreRetry() async throws {
        let env = MutableThermalEnvironment(level: .fair, hwModel: "Mac16,7")
        // ignoreNextAutoCount: 1 simulates #201 where daemon acknowledges "auto" with "ok"
        // once before actually switching mode back to "auto".
        let daemon = MockThermalForgeDaemon(
            dieTempC: 75.0, maxRPM: 7600, minRPM: 2200, ignoreNextAutoCount: 1)
        let policy = MLXThermalPolicyConfiguration(
            soakTriggerCelsius: 68.0,
            soakReleaseCelsius: 58.0,
            soakHoldCapSeconds: 5.0,
            soakTargetFraction: 0.50,
            soakProbeIntervalSeconds: 0.05
        )
        let controller = MLXSmartThermalController(
            policy: policy, environment: env, fanTransport: daemon)

        let started = await controller.endCapture()
        #expect(started.heatSoakDrainActive)
        #expect(started.commandedFanRPM == 3800)  // 50% soft drain, never 100%

        // Drop die temperature below 58C release threshold -> drain loop triggers restore,
        // detects the first unverified "auto" ack, and retries until mode == "auto"!
        daemon.setDieTemp(56.0)
        var restored = false
        for _ in 0 ..< 30 {
            try await Task.sleep(for: .milliseconds(60))
            if daemon.currentMode() == "auto" {
                restored = true
                break
            }
        }
        #expect(restored)
        #expect(await !controller.snapshot().heatSoakDrainActive)

        // Sensorless fail-open (#227): missing die sensor must never engage soak hold.
        daemon.setDieTemp(nil)
        let sensorless = await controller.endCapture()
        #expect(!sensorless.heatSoakDrainActive)
        #expect(sensorless.commandedFanRPM == nil)
    }

    @Test(
        "MLXServiceRuntime executes streaming Whisper session, attaches thermal budget, and auto-evicts on idle"
    )
    func streamingWhisperSessionAndIdleEviction() async throws {
        let modelDir = try createTinyWhisperModelDirectory(weightsFileName: "custom-q8.safetensors")
        defer { try? FileManager.default.removeItem(at: modelDir) }

        let env = MutableThermalEnvironment(level: .fair, lowPowerMode: false, hwModel: "Mac16,7")
        let daemon = MockThermalForgeDaemon(dieTempC: 72.0, maxRPM: 7800, minRPM: 2300)
        let policy = MLXThermalPolicyConfiguration(
            baseWindowSeconds: 9.0,
            streamingCacheLimitBytes: 48 * 1024 * 1024,
            pressuredCacheLimitBytes: 16 * 1024 * 1024,
            idleBufferReleaseSeconds: 0.08,
            idleModelEvictionSeconds: 0.22,
            pressuredIdleModelEvictionSeconds: 0.14,
            soakTriggerCelsius: 68.0,
            soakReleaseCelsius: 58.0,
            soakHoldCapSeconds: 1.0,
            soakProbeIntervalSeconds: 0.05
        )
        let runtime = MLXServiceRuntime(
            configuration: MLXServiceRuntimeConfiguration(
                allowsDownloads: false,
                cacheLimitBytes: 64 * 1024 * 1024,
                thermalPolicy: policy,
                thermalEnvironment: env,
                fanTransport: daemon,
                memoryGate: {}
            )
        )

        // 1. Arm built-in mic capture.
        let armSnap = await runtime.beginAudioCapture(profile: .builtInMicrophone)
        #expect(armSnap.captureProfile == .builtInMicrophone)
        #expect(armSnap.budget.recommendedStepSeconds == 4.5)

        // 2. Warmup explicit weightsFile inside modelDir.
        let readyBox = OSAllocatedUnfairLock<MLXModelReadyInfo?>(initialState: nil)
        try await runtime.run(
            MLXRequest(
                operation: .warmup(weightsFile: "custom-q8.safetensors"),
                model: modelDir.path,
                residencyHint: .streamingSession,
                executionProfile: .sustainedStreaming
            )
        ) { event in
            if case .modelReady(let info) = event {
                readyBox.withLock { $0 = info }
            }
        }
        let ready = try #require(readyBox.withLock { $0 })
        #expect(ready.vocabSize == 34)
        #expect(ready.numMelBins == 80)
        #expect(ready.decoderLayers == 1)
        #expect(await runtime.hasResidentModel)

        // 3. Run two sustained-streaming Whisper windows (verifying .fair 250 ms inter-window cooldown
        // and embedded thermalBudget on MLXTranscriptionMetrics).
        let pcm = [Float](repeating: 0.01, count: 4_000)  // 0.25 s @ 16 kHz
        let transcribeReq = MLXRequest(
            operation: .transcribe(
                pcm16kMono: pcm,
                language: .polish,
                hotwords: [],
                options: MLXTranscribeOptions(
                    weightsFile: "custom-q8.safetensors",
                    withTimestamps: true,
                    alignWords: true,
                    hotwordBoosts: [MLXHotword(term: "ok", boost: 1.5)],
                    includeSegments: true,
                    includeAlignment: true
                )
            ),
            model: modelDir.path,
            residencyHint: .streamingSession,
            executionProfile: .sustainedStreaming
        )

        let metricsBox = OSAllocatedUnfairLock<MLXTranscriptionMetrics?>(initialState: nil)
        let firstEndedBox = OSAllocatedUnfairLock<ContinuousClock.Instant?>(initialState: nil)
        try await runtime.run(transcribeReq) { event in
            if case .transcription(_, _, _, let metrics, _, _) = event {
                metricsBox.withLock { $0 = metrics }
                firstEndedBox.withLock { $0 = ContinuousClock.now }
            }
        }
        let firstMetrics = try #require(metricsBox.withLock { $0 })
        #expect(firstMetrics.thermalBudget?.thermalLevel == .fair)
        #expect(firstMetrics.thermalBudget?.recommendedStepSeconds == 4.5)
        #expect(firstMetrics.thermalBudget?.deferInlineFormatting == true)

        let t0 = ContinuousClock.now
        try await runtime.run(transcribeReq) { _ in }
        let cooldownElapsed = ContinuousClock.now - t0
        // .fair enforces minimumInterWindowCooldownMs == 250 ms between back-to-back windows.
        #expect(cooldownElapsed >= .milliseconds(200))
        #expect(await runtime.hasResidentModel)

        // 4. Wait past idleModelEvictionSeconds (220 ms) -> automatic idle weight eviction!
        var evicted = false
        for _ in 0 ..< 25 {
            try await Task.sleep(for: .milliseconds(40))
            if await !runtime.hasResidentModel {
                evicted = true
                break
            }
        }
        #expect(evicted)

        // 5. End capture -> triggers post-Stop soft drain at 50% (3900 RPM), then restoreAuto cleans up.
        let stopSnap = await runtime.endAudioCapture()
        #expect(stopSnap.heatSoakDrainActive)
        #expect(stopSnap.commandedFanRPM == 3900)
        await runtime.evict()
    }

    @Test("MLXGenerateOptions propagates into UserInput, GenerateParameters, and GrammarConstraint")
    func generateOptionsPropagationAndValidation() async throws {
        let png = Self.oneByOnePNGData()
        let options = MLXGenerateOptions(
            systemPrompt: "Answer strictly in JSON.",
            repetitionPenalty: 1.15,
            repetitionContextSize: 64,
            additionalContext: [
                "enable_thinking": .bool(false),
                "nested": .object(["retries": .int(2)]),
            ],
            imageLabels: ["image 1", "image 2"],
            fastForward: true,
            maxFastForwardTokens: 2
        )

        let userInput = try MLXServiceRuntime.makeGenerateUserInput(
            prompt: "Compare both captures.",
            imageData: [png, png],
            options: options
        )
        guard case .chat(let messages) = userInput.prompt else {
            Issue.record("expected chat prompt")
            return
        }
        #expect(messages.count == 2)
        #expect(messages[0].role == .system)
        #expect(messages[0].content == "Answer strictly in JSON.")
        #expect(messages[1].role == .user)
        #expect(messages[1].content == "Compare both captures.")
        #expect(userInput.images.count == 2)
        #expect(userInput.images.map(\.label) == ["image 1", "image 2"])
        #expect(userInput.additionalContext?["enable_thinking"] as? Bool == false)
        let nested = userInput.additionalContext?["nested"] as? [String: any Sendable]
        #expect(nested?["retries"] as? Int == 2)

        // Vision message generator renders each label right before its image.
        let rendered = Qwen3VLMessageGenerator().generate(message: messages[1])
        let content = try #require(rendered["content"] as? [[String: String]])
        #expect(
            content == [
                ["type": "text", "text": "[image 1]"],
                ["type": "image"],
                ["type": "text", "text": "[image 2]"],
                ["type": "image"],
                ["type": "text", "text": "Compare both captures."],
            ]
        )

        // Default nil options keeps v1 shape: user message only, no labels, nil additionalContext.
        let defaultInput = try MLXServiceRuntime.makeGenerateUserInput(
            prompt: "Plain prompt",
            imageData: [png],
            options: nil
        )
        guard case .chat(let defaultMessages) = defaultInput.prompt else {
            Issue.record("expected chat prompt")
            return
        }
        #expect(defaultMessages.count == 1)
        #expect(defaultMessages[0].role == .user)
        #expect(defaultInput.images.map(\.label) == [nil])
        #expect(defaultInput.additionalContext == nil)

        // GenerateParameters propagation.
        let params = try MLXServiceRuntime.makeGenerateParameters(maxTokens: 256, options: options)
        #expect(params.maxTokens == 256)
        #expect(params.temperature == 0)
        #expect(params.kvBits == 8)
        #expect(params.repetitionPenalty == 1.15)
        #expect(params.repetitionContextSize == 64)

        let defaultParams = try MLXServiceRuntime.makeGenerateParameters(
            maxTokens: 128, options: nil)
        #expect(defaultParams.repetitionPenalty == nil)
        #expect(defaultParams.repetitionContextSize == 20)

        // Grammar fast-forward options propagation and GrammarConstraint maxFastForwardTokens cap.
        let schema =
            #"{"type":"object","properties":{"status":{"const":"ok"}},"required":["status"]}"#
        let grammarOptions = try #require(
            try MLXServiceRuntime.makeGrammarGenerationOptions(jsonSchema: schema, options: options)
        )
        #expect(grammarOptions.fastForward == true)
        #expect(grammarOptions.maxFastForwardTokens == 2)
        let defaultGrammarOptions = try #require(
            try MLXServiceRuntime.makeGrammarGenerationOptions(jsonSchema: schema, options: nil))
        #expect(defaultGrammarOptions.fastForward == false)
        #expect(defaultGrammarOptions.maxFastForwardTokens == nil)
        #expect(
            try MLXServiceRuntime.makeGrammarGenerationOptions(jsonSchema: nil, options: options)
                == nil)

        let asciiTokenizer = ByteASCIITokenizer()
        let vocab = (0 ..< 256).map { String(format: "<0x%02X>", $0) }
        let grammarTokenizer = try GrammarTokenizer(
            vocab: vocab, vocabType: .byteFallback, eosTokenId: 255)

        let uncapped = try GrammarConstraint(
            tokenizer: grammarTokenizer,
            jsonSchema: schema,
            anyWhitespace: false,
            fastForward: true,
            hostTokenizer: asciiTokenizer
        )
        _ = try uncapped.computeMask()
        let uncappedCommit = try uncapped.commitToken(Int32(Character("{").asciiValue!))
        #expect(uncappedCommit.tokens.count > 2)

        let capped = try GrammarConstraint(
            tokenizer: grammarTokenizer,
            jsonSchema: schema,
            anyWhitespace: false,
            fastForward: grammarOptions.fastForward,
            hostTokenizer: asciiTokenizer,
            maxFastForwardTokens: grammarOptions.maxFastForwardTokens
        )
        _ = try capped.computeMask()
        let cappedCommit = try capped.commitToken(Int32(Character("{").asciiValue!))
        #expect(cappedCommit.tokens.count == 2)
        #expect(cappedCommit.tokens == Array(uncappedCommit.tokens.prefix(2)))

        let zeroCapped = try GrammarConstraint(
            tokenizer: grammarTokenizer,
            jsonSchema: schema,
            anyWhitespace: false,
            fastForward: true,
            hostTokenizer: asciiTokenizer,
            maxFastForwardTokens: 0
        )
        _ = try zeroCapped.computeMask()
        let zeroCommit = try zeroCapped.commitToken(Int32(Character("{").asciiValue!))
        #expect(zeroCommit.tokens.isEmpty)

        // Invalid options fail fast with .invalidRequest before touching any model loader.
        let runtime = MLXServiceRuntime(
            configuration: MLXServiceRuntimeConfiguration(allowsDownloads: false, memoryGate: {}))
        let badRequests: [MLXGenerateOptions] = [
            MLXGenerateOptions(repetitionPenalty: 0),
            MLXGenerateOptions(repetitionPenalty: .nan),
            MLXGenerateOptions(repetitionContextSize: -1),
            MLXGenerateOptions(imageLabels: ["only label, no image"]),
            MLXGenerateOptions(maxFastForwardTokens: -1),
        ]
        for bad in badRequests {
            let req = MLXRequest(
                operation: .generate(
                    prompt: "Hi", images: [], maxTokens: 16, jsonSchema: schema, options: bad),
                model: "org/nonexistent-model"
            )
            await #expect(throws: MLXServiceError.invalidRequest) {
                try await runtime.run(req) { _ in }
            }
        }
    }

    @Test(
        "MLXTranscribeOptions.disableNoSpeechSuppression propagates into Whisper and runs offline")
    func transcribeDisableNoSpeechSuppressionPropagation() async throws {
        let defaultOpts = try MLXServiceRuntime.makeWhisperTranscriptionOptions(
            language: .english,
            hotwords: [],
            extraOptions: nil,
            isSustainedStreaming: false
        )
        #expect(!defaultOpts.disableNoSpeechSuppression)
        #expect(defaultOpts.noSpeechThreshold == 0.6)

        let explicitFalse = try MLXServiceRuntime.makeWhisperTranscriptionOptions(
            language: .english,
            hotwords: [],
            extraOptions: MLXTranscribeOptions(
                noSpeechThreshold: 0.45, disableNoSpeechSuppression: false),
            isSustainedStreaming: false
        )
        #expect(!explicitFalse.disableNoSpeechSuppression)
        #expect(explicitFalse.noSpeechThreshold == 0.45)

        let disabled = try MLXServiceRuntime.makeWhisperTranscriptionOptions(
            language: .english,
            hotwords: [],
            extraOptions: MLXTranscribeOptions(
                noSpeechThreshold: 0.45, disableNoSpeechSuppression: true),
            isSustainedStreaming: false
        )
        #expect(disabled.disableNoSpeechSuppression)
        #expect(disabled.noSpeechThreshold == nil)

        #expect(throws: MLXServiceError.invalidRequest) {
            _ = try MLXServiceRuntime.makeWhisperTranscriptionOptions(
                language: .english,
                hotwords: [],
                extraOptions: MLXTranscribeOptions(
                    noSpeechThreshold: 1.5, disableNoSpeechSuppression: true),
                isSustainedStreaming: false
            )
        }

        // End-to-end offline execution on Metal GPU with disableNoSpeechSuppression: true.
        let modelDir = try createTinyWhisperModelDirectory()
        defer { try? FileManager.default.removeItem(at: modelDir) }
        let runtime = MLXServiceRuntime(
            configuration: MLXServiceRuntimeConfiguration(allowsDownloads: false, memoryGate: {}))
        let receivedBox = OSAllocatedUnfairLock<Bool>(initialState: false)
        try await runtime.run(
            MLXRequest(
                operation: .transcribe(
                    pcm16kMono: [Float](repeating: 0.01, count: 4_000),
                    language: .english,
                    hotwords: [],
                    options: MLXTranscribeOptions(
                        noSpeechThreshold: 0.6,
                        disableNoSpeechSuppression: true,
                        singlePassGreedy: true
                    )
                ),
                model: modelDir.path,
                residencyHint: .evictAfter
            )
        ) { event in
            if case .transcription(_, _, _, let metrics, _, _) = event {
                #expect(metrics?.noSpeechProbability == nil)
                receivedBox.withLock { $0 = true }
            }
        }
        #expect(receivedBox.withLock { $0 })
    }

    private static func oneByOnePNGData() -> Data {
        // Valid 1x1 RGB PNG fixture (no external file or network dependency).
        Data([
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
            0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
            0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
            0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41,
            0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
            0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
            0x44, 0xAE, 0x42, 0x60, 0x82,
        ])
    }
}

private struct ByteASCIITokenizer: Tokenizer {
    var bosToken: String? { nil }
    var eosToken: String? { "<0xFF>" }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        Array(text.utf8).map(Int.init)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let bytes = tokenIds.compactMap { id -> UInt8? in
            guard id >= 0, id < 255 else { return nil }
            return UInt8(id)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        token == "<0xFF>" ? 255 : nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        guard (0 ..< 256).contains(id) else { return nil }
        return String(format: "<0x%02X>", id)
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        throw TokenizerError.missingChatTemplate
    }
}
