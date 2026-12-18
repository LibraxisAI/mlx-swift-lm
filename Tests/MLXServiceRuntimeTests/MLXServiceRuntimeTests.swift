import Foundation
import MLX
import MLXNN
import MLXServiceContract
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
}
