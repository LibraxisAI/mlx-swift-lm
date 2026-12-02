// Copyright © 2026 Eigen Labs Inc.

import Foundation

public struct MLXServerConfiguration: Sendable, Equatable {
    public var model: String
    public var revision: String
    public var host: String
    public var port: Int
    public var modelType: String?
    public var toolCallParser: String?
    public var reasoningParser: ReasoningParserFormat?
    public var embeddingModel: String?
    public var whisperModel: String?
    public var servedModelName: String?
    public var batchV2: Bool
    public var maxConcurrency: Int?
    public var kvCacheMB: Int?

    public init(
        model: String,
        revision: String = "main",
        host: String = "127.0.0.1",
        port: Int = 8080,
        modelType: String? = nil,
        toolCallParser: String? = nil,
        reasoningParser: ReasoningParserFormat? = nil,
        embeddingModel: String? = nil,
        whisperModel: String? = nil,
        servedModelName: String? = nil,
        batchV2: Bool = false,
        maxConcurrency: Int? = nil,
        kvCacheMB: Int? = nil
    ) {
        self.model = model
        self.revision = revision
        self.host = host
        self.port = port
        self.modelType = modelType
        self.toolCallParser = toolCallParser
        self.reasoningParser = reasoningParser
        self.embeddingModel = embeddingModel
        self.whisperModel = whisperModel
        self.servedModelName = servedModelName
        self.batchV2 = batchV2
        self.maxConcurrency = maxConcurrency
        self.kvCacheMB = kvCacheMB
    }
}

public enum MLXServerCLICommand: Sendable, Equatable {
    case run(MLXServerConfiguration)
    case help
    case listRoutes
}

public enum MLXServerCLIError: Error, LocalizedError, Equatable {
    case missingValue(String)
    case invalidPort(String)
    case unknownOption(String)
    case invalidEngineKind(String)
    case invalidBoolean(String, String)
    case invalidPositiveInteger(String, String)
    case emptyServedModelName

    public var errorDescription: String? {
        switch self {
        case .missingValue(let option):
            return "Missing value for \(option)"
        case .invalidPort(let value):
            return "Invalid port '\(value)'"
        case .unknownOption(let option):
            return "Unknown option '\(option)'"
        case .invalidEngineKind(let value):
            return "Invalid engine kind '\(value)'"
        case .invalidBoolean(let option, let value):
            return "\(option) requires 1, true, 0, or false (got '\(value)')"
        case .invalidPositiveInteger(let option, let value):
            return "\(option) requires a positive integer (got '\(value)')"
        case .emptyServedModelName:
            return "The served model name must not be empty"
        }
    }
}

public enum MLXServerCLI {
    public static func parse(
        arguments: [String] = CommandLine.arguments,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> MLXServerCLICommand {
        var model = environment["MLX_SERVER_MODEL"] ?? "mlx-community/Qwen3-0.6B-4bit"
        var revision = environment["MLX_SERVER_REVISION"] ?? "main"
        var host = environment["MLX_SERVER_HOST"] ?? "127.0.0.1"
        var port = Int(environment["MLX_SERVER_PORT"] ?? "") ?? 8080
        var modelType = environment["MLX_SERVER_MODEL_TYPE"]
        var toolCallParser = environment["MLX_SERVER_TOOL_CALL_PARSER"]
        var embeddingModel = environment["MLX_SERVER_EMBEDDING_MODEL"]
        var whisperModel = environment["MLX_SERVER_WHISPER_MODEL"]
        var servedModelName = environment["MLX_SERVER_SERVED_MODEL_NAME"]
        var batchV2 = environment["MLX_SERVER_BATCH_V2"]
        var maxConcurrency = environment["MLX_SERVER_MAX_CONCURRENCY"]
        var kvCacheMB = environment["MLX_SERVER_KV_CACHE_MB"]
        var reasoningParser: ReasoningParserFormat?
        if let raw = environment["MLX_SERVER_REASONING_PARSER"] {
            reasoningParser = try decodeReasoningParser(raw)
        }
        var index = 1
        while index < arguments.count {
            let option = arguments[index]
            switch option {
            case "-h", "--help":
                return .help
            case "--list-routes":
                return .listRoutes
            case "--model", "-m":
                model = try value(after: option, arguments: arguments, index: &index)
            case "--revision":
                revision = try value(after: option, arguments: arguments, index: &index)
            case "--host":
                host = try value(after: option, arguments: arguments, index: &index)
            case "--port":
                let raw = try value(after: option, arguments: arguments, index: &index)
                guard let parsed = Int(raw) else {
                    throw MLXServerCLIError.invalidPort(raw)
                }
                port = parsed
            case "--model-type":
                modelType = try value(after: option, arguments: arguments, index: &index)
            case "--tool-call-parser":
                toolCallParser = try value(after: option, arguments: arguments, index: &index)
            case "--reasoning-parser":
                reasoningParser = try decodeReasoningParser(
                    try value(after: option, arguments: arguments, index: &index)
                )
            case "--embedding-model":
                embeddingModel = try value(after: option, arguments: arguments, index: &index)
            case "--whisper-model":
                whisperModel = try value(after: option, arguments: arguments, index: &index)
            case "--served-model-name":
                servedModelName = try value(after: option, arguments: arguments, index: &index)
            case "--batch-v2":
                batchV2 = "true"
            case "--max-concurrency":
                maxConcurrency = try value(after: option, arguments: arguments, index: &index)
            case "--kv-cache-mb":
                kvCacheMB = try value(after: option, arguments: arguments, index: &index)
            default:
                if option.hasPrefix("-") {
                    throw MLXServerCLIError.unknownOption(option)
                }
                model = option
            }
            index += 1
        }

        if let servedModelName,
            servedModelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            throw MLXServerCLIError.emptyServedModelName
        }
        let enableBatchV2: Bool
        switch batchV2?.lowercased() {
        case nil, "0", "false":
            enableBatchV2 = false
        case "1", "true":
            enableBatchV2 = true
        case .some(let raw):
            throw MLXServerCLIError.invalidBoolean("MLX_SERVER_BATCH_V2", raw)
        }

        return .run(
            .init(
                model: model,
                revision: revision,
                host: host,
                port: port,
                modelType: modelType,
                toolCallParser: toolCallParser,
                reasoningParser: reasoningParser,
                embeddingModel: embeddingModel,
                whisperModel: whisperModel,
                servedModelName: servedModelName,
                batchV2: enableBatchV2,
                maxConcurrency: try positiveInteger(maxConcurrency, option: "--max-concurrency"),
                kvCacheMB: try positiveInteger(kvCacheMB, option: "--kv-cache-mb")
            )
        )
    }

    public static let help = """
        Usage: mlx-server [options] [model-id]

        Options:
          -m, --model <id-or-path>         Hugging Face model id or local snapshot
              --served-model-name <name>   Advertised name for the generation model
              --revision <revision>        Model revision (default: main)
              --host <host>                Bind host (default: 127.0.0.1)
              --port <port>                Bind port (default: 8080)
              --model-type <type>          Hint for automatic tool-call parser selection
              --tool-call-parser <parser>  auto, json, lfm2, xml_function, glm4, gemma, gemma4, kimi_k2, minimax_m2, mistral, llama3_json, harmony
              --reasoning-parser <parser>  none, deepseek_r1, qwen3, harmony
              --embedding-model <id>       Optional embedding model id for /v1/embeddings
              --whisper-model <id-or-path> Optional Whisper model for /v1/audio/transcriptions
              --batch-v2                   Enable continuous batching on supported text models
              --max-concurrency <N>        Maximum active continuous-batching requests
              --kv-cache-mb <N>            Continuous-batching KV budget in MiB
              --list-routes                Print the server route manifest
          -h, --help                       Print this help

        Environment:
          MLX_SERVER_MODEL, MLX_SERVER_REVISION, MLX_SERVER_HOST, MLX_SERVER_PORT,
          MLX_SERVER_MODEL_TYPE, MLX_SERVER_TOOL_CALL_PARSER, MLX_SERVER_REASONING_PARSER,
          MLX_SERVER_EMBEDDING_MODEL, MLX_SERVER_WHISPER_MODEL, MLX_SERVER_SERVED_MODEL_NAME,
          MLX_SERVER_BATCH_V2, MLX_SERVER_MAX_CONCURRENCY, MLX_SERVER_KV_CACHE_MB
        """

    private static func value(
        after option: String,
        arguments: [String],
        index: inout Int
    ) throws -> String {
        let valueIndex = index + 1
        guard valueIndex < arguments.count else {
            throw MLXServerCLIError.missingValue(option)
        }
        index = valueIndex
        return arguments[valueIndex]
    }

    private static func decodeReasoningParser(_ raw: String) throws -> ReasoningParserFormat {
        let data = try JSONEncoder().encode(raw)
        return try JSONDecoder().decode(ReasoningParserFormat.self, from: data)
    }

    private static func positiveInteger(_ raw: String?, option: String) throws -> Int? {
        guard let raw else { return nil }
        guard let value = Int(raw), value > 0 else {
            throw MLXServerCLIError.invalidPositiveInteger(option, raw)
        }
        return value
    }

}
