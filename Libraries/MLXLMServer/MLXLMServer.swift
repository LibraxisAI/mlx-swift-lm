// Copyright © 2026 Eigen Labs Inc.

import CoreFoundation
import Foundation

/// Token limits read directly from a model checkpoint's `config.json` and
/// optional `generation_config.json` technical cards.
public struct MLXModelCardLimits: Sendable, Equatable {
    public let contextWindow: Int?
    public let maxOutputTokens: Int?

    public init(contextWindow: Int? = nil, maxOutputTokens: Int? = nil) {
        self.contextWindow = contextWindow.flatMap { $0 > 0 ? $0 : nil }
        self.maxOutputTokens = maxOutputTokens.flatMap { $0 > 0 ? $0 : nil }
    }

    public static func load(from modelDirectory: URL?) -> MLXModelCardLimits {
        guard let modelDirectory else { return .init() }
        let configObj = readJSONObject(at: modelDirectory.appendingPathComponent("config.json"))
        let genObj = readJSONObject(
            at: modelDirectory.appendingPathComponent("generation_config.json"))
        let textConfig = configObj?["text_config"] as? [String: Any]
        let llmConfig = configObj?["llm_config"] as? [String: Any]

        let contextWindow = firstPositiveInt(
            in: [textConfig, llmConfig, configObj],
            keys: [
                "max_position_embeddings",
                "max_sequence_length",
                "seq_length",
                "n_positions",
                "context_length",
            ]
        )
        let maxOutputTokens = firstPositiveInt(
            in: [genObj, textConfig, llmConfig, configObj],
            keys: [
                "max_output_tokens",
                "max_new_tokens",
            ]
        )
        return .init(contextWindow: contextWindow, maxOutputTokens: maxOutputTokens)
    }

    private static func readJSONObject(at url: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: url),
            let obj = try? JSONSerialization.jsonObject(with: data, options: [.json5Allowed])
                as? [String: Any]
        else { return nil }
        return obj
    }

    private static func firstPositiveInt(
        in dictionaries: [[String: Any]?], keys: [String]
    ) -> Int? {
        for dict in dictionaries {
            guard let dict else { continue }
            for key in keys {
                guard let raw = dict[key] else { continue }
                guard let number = raw as? NSNumber,
                    CFGetTypeID(number) != CFBooleanGetTypeID(),
                    let value = number as? Int, value > 0
                else { continue }
                return value
            }
        }
        return nil
    }
}

/// Namespace for helpers exported by the MLXLM server module.
public enum MLXLMServer {
    public static let defaultServerName = "mlx-server"

    static func resolvedOutputTokenLimit(
        _ requestedLimit: Int?,
        modelLimits: MLXModelCardLimits? = nil,
        promptTokenCount: Int = 0,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int? {
        if let requestedLimit { return requestedLimit }
        let remainingContext = modelLimits?.contextWindow.map {
            max(0, $0 - max(0, promptTokenCount))
        }
        let operatorLimit = environment["MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS"]
            .flatMap { Int($0) }.flatMap { $0 > 0 ? $0 : nil }
        return [remainingContext, modelLimits?.maxOutputTokens, operatorLimit]
            .compactMap { $0 }.min()
    }

    static func validateContext(
        _ modelLimits: MLXModelCardLimits, promptTokens: Int, requestedOutput: Int?
    ) throws {
        guard let contextWindow = modelLimits.contextWindow else { return }
        guard promptTokens < contextWindow,
            (requestedOutput ?? 0) <= contextWindow - promptTokens
        else {
            throw MLXModelContainerEngineError.contextLengthExceeded(
                promptTokens: promptTokens, maxTokens: requestedOutput, contextWindow: contextWindow
            )
        }
    }

    static func logDefaultOutputLimit(
        engine: String, promptTokens: Int, contextWindow: Int?, maxTokens: Int?
    ) {
        guard ProcessInfo.processInfo.environment["MLX_SERVER_LOG_TOKEN_LIMITS"] == "1" else {
            return
        }
        let window = contextWindow.map(String.init) ?? "unknown"
        let limit = maxTokens.map(String.init) ?? "none"
        let line =
            "mlx-server: output_token_default engine=\(engine) prompt_tokens=\(promptTokens) context_window=\(window) max_tokens=\(limit)\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    static func resolvedGenerationDeadline(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Duration {
        guard let raw = environment["MLX_SERVER_MAX_GENERATION_SECONDS"],
            let seconds = Double(raw), seconds.isFinite, seconds > 0,
            seconds <= Double(Int64.max / 1_000_000_000)
        else { return .seconds(180) }
        return max(.nanoseconds(1), .seconds(seconds))
    }
}
