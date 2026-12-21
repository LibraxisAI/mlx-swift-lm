// Copyright © 2026 Eigen Labs Inc.

import Foundation

public enum MLXServerMTPMode: Sendable, Equatable {
    case fixed(Int)
    case adaptive

    public static let supportedDepthRange = 1 ... 5

    public init?(cliValue raw: String) {
        let normalized = raw.lowercased()
        if normalized == "adaptive" {
            self = .adaptive
            return
        }
        if normalized.hasPrefix("fixed:") {
            let suffix = normalized.dropFirst("fixed:".count)
            guard let depth = Int(suffix),
                Self.supportedDepthRange.contains(depth),
                String(depth) == suffix
            else {
                return nil
            }
            self = .fixed(depth)
            return
        }
        return nil
    }
}

public struct MLXServerConfiguration: Sendable, Equatable {
    /// Primary generation model id or path; `nil` in whisper-only mode.
    public var model: String?
    public var revision: String
    public var host: String
    public var port: Int
    public var modelType: String?
    public var toolCallParser: String?
    public var reasoningParser: ReasoningParserFormat?
    public var embeddingModel: String?
    public var whisperModel: String?
    public var sortformerModelDirectory: String?
    public var servedModelName: String?
    public var batchV2: Bool
    public var maxConcurrency: Int?
    public var kvCacheMB: Int?
    public var mtpMode: MLXServerMTPMode?
    public var mtpMaxDraft: Int?
    public var qwen4BatchedQSA: Bool
    /// Required bearer / x-api-key secret. Never logged.
    public var apiKey: String?
    /// Extra model names accepted and listed for the primary model. Non-empty
    /// turns on strict model validation.
    public var modelAliases: [String]
    /// Path to a Jinja chat template overriding the model's embedded template.
    public var chatTemplatePath: String?

    public init(
        model: String?,
        revision: String = "main",
        host: String = "127.0.0.1",
        port: Int = 8080,
        modelType: String? = nil,
        toolCallParser: String? = nil,
        reasoningParser: ReasoningParserFormat? = nil,
        embeddingModel: String? = nil,
        whisperModel: String? = nil,
        sortformerModelDirectory: String? = nil,
        servedModelName: String? = nil,
        batchV2: Bool = false,
        maxConcurrency: Int? = nil,
        kvCacheMB: Int? = nil,
        mtpMode: MLXServerMTPMode? = nil,
        mtpMaxDraft: Int? = nil,
        qwen4BatchedQSA: Bool = false,
        apiKey: String? = nil,
        modelAliases: [String] = [],
        chatTemplatePath: String? = nil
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
        self.sortformerModelDirectory = sortformerModelDirectory
        self.servedModelName = servedModelName
        self.batchV2 = batchV2
        self.maxConcurrency = maxConcurrency
        self.kvCacheMB = kvCacheMB
        self.mtpMode = mtpMode
        self.mtpMaxDraft = mtpMaxDraft
        self.qwen4BatchedQSA = qwen4BatchedQSA
        self.apiKey = apiKey.flatMap { $0.isEmpty ? nil : $0 }
        self.modelAliases = MLXServerCLI.parseModelAliases(modelAliases.joined(separator: ","))
        self.chatTemplatePath = chatTemplatePath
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
    case invalidMTPMode(String, String)
    case invalidMTPMaxDraft(String, String)
    case emptyServedModelName
    case sortformerRequiresWhisper
    case invalidChatTemplate(String, String)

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
        case .invalidMTPMode(let option, let value):
            return "\(option) requires fixed:<1..5> or adaptive (got '\(value)')"
        case .invalidMTPMaxDraft(let option, let value):
            return "\(option) requires an integer in 1...5 (got '\(value)')"
        case .emptyServedModelName:
            return "The served model name must not be empty"
        case .sortformerRequiresWhisper:
            return "Sortformer requires a configured Whisper model"
        case .invalidChatTemplate(let path, let reason):
            return "Invalid --chat-template '\(path)': \(reason)"
        }
    }
}

public enum MLXServerCLI {
    public static func parse(
        arguments: [String] = CommandLine.arguments,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> MLXServerCLICommand {
        var explicitModel = environment["MLX_SERVER_MODEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if explicitModel?.isEmpty == true {
            explicitModel = nil
        }
        var revision = environment["MLX_SERVER_REVISION"] ?? "main"
        var host = environment["MLX_SERVER_HOST"] ?? "127.0.0.1"
        var port = Int(environment["MLX_SERVER_PORT"] ?? "") ?? 8080
        var modelType = environment["MLX_SERVER_MODEL_TYPE"]
        var toolCallParser = environment["MLX_SERVER_TOOL_CALL_PARSER"]
        var embeddingModel = environment["MLX_SERVER_EMBEDDING_MODEL"]
        var sortformerModelDirectory = environment["MLX_SERVER_SORTFORMER_MODEL_DIR"]
        var whisperModel = environment["MLX_SERVER_WHISPER_MODEL"]
        var servedModelName = environment["MLX_SERVER_SERVED_MODEL_NAME"]
        var batchV2 = environment["MLX_SERVER_BATCH_V2"]
        var maxConcurrency = environment["MLX_SERVER_MAX_CONCURRENCY"]
        var kvCacheMB = environment["MLX_SERVER_KV_CACHE_MB"]
        var mtpMode = environment["MLX_SERVER_MTP_MODE"]
        var mtpModeOption = "MLX_SERVER_MTP_MODE"
        var mtpMaxDraft = environment["MLX_SERVER_MTP_MAX_DRAFT"]
        var mtpMaxDraftOption = "MLX_SERVER_MTP_MAX_DRAFT"
        var qwen4BatchedQSA = environment["MLX_SERVER_QWEN4_BATCHED_QSA"]
        var apiKey = environment["MLX_SERVER_API_KEY"]
        var modelAliases = environment["MLX_SERVER_MODEL_ALIASES"]
        var chatTemplatePath = environment["MLX_SERVER_CHAT_TEMPLATE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if chatTemplatePath?.isEmpty == true {
            chatTemplatePath = nil
        }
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
                explicitModel = try value(after: option, arguments: arguments, index: &index)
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
            case "--sortformer-model-dir":
                sortformerModelDirectory = try value(
                    after: option, arguments: arguments, index: &index)
            case "--served-model-name":
                servedModelName = try value(after: option, arguments: arguments, index: &index)
            case "--batch-v2":
                batchV2 = "true"
            case "--max-concurrency":
                maxConcurrency = try value(after: option, arguments: arguments, index: &index)
            case "--kv-cache-mb":
                kvCacheMB = try value(after: option, arguments: arguments, index: &index)
            case "--mtp-mode":
                mtpMode = try value(after: option, arguments: arguments, index: &index)
                mtpModeOption = option
            case "--mtp-max-draft":
                mtpMaxDraft = try value(after: option, arguments: arguments, index: &index)
                mtpMaxDraftOption = option
            case "--qwen4-batched-qsa":
                qwen4BatchedQSA = "true"
            case "--api-key":
                apiKey = try value(after: option, arguments: arguments, index: &index)
            case let flag where flag.hasPrefix("--api-key="):
                apiKey = String(flag.dropFirst("--api-key=".count))
            case "--model-aliases":
                modelAliases = try value(after: option, arguments: arguments, index: &index)
            case let flag where flag.hasPrefix("--model-aliases="):
                modelAliases = String(flag.dropFirst("--model-aliases=".count))
            case "--chat-template":
                chatTemplatePath = try value(after: option, arguments: arguments, index: &index)
            case let flag where flag.hasPrefix("--chat-template="):
                chatTemplatePath = String(flag.dropFirst("--chat-template=".count))
            default:
                if option.hasPrefix("-") {
                    throw MLXServerCLIError.unknownOption(option)
                }
                explicitModel = option
            }
            index += 1
        }

        if let servedModelName,
            servedModelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            throw MLXServerCLIError.emptyServedModelName
        }
        let enableBatchV2 = try parseBoolean(batchV2, option: "MLX_SERVER_BATCH_V2")
        let enableQwen4BatchedQSA = try parseBoolean(
            qwen4BatchedQSA, option: "MLX_SERVER_QWEN4_BATCHED_QSA")
        let parsedMTPMode = try parseMTPMode(mtpMode, option: mtpModeOption)
        let parsedMTPMaxDraft = try parseMTPMaxDraft(mtpMaxDraft, option: mtpMaxDraftOption)

        let hasWhisperModel =
            whisperModel.map { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            ?? false
        let model: String?
        if let explicitModel {
            model = explicitModel
        } else if hasWhisperModel {
            model = nil
        } else {
            model = "mlx-community/Qwen3-0.6B-4bit"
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
                sortformerModelDirectory: sortformerModelDirectory,
                servedModelName: servedModelName,
                batchV2: enableBatchV2,
                maxConcurrency: try positiveInteger(maxConcurrency, option: "--max-concurrency"),
                kvCacheMB: try positiveInteger(kvCacheMB, option: "--kv-cache-mb"),
                mtpMode: parsedMTPMode,
                mtpMaxDraft: parsedMTPMaxDraft,
                qwen4BatchedQSA: enableQwen4BatchedQSA,
                apiKey: apiKey?.trimmingCharacters(in: .whitespacesAndNewlines),
                modelAliases: parseModelAliases(modelAliases),
                chatTemplatePath: chatTemplatePath
            )
        )
    }

    /// Comma-separated aliases, trimmed, empty entries dropped, first occurrence kept.
    public static func parseModelAliases(_ raw: String?) -> [String] {
        guard let raw else { return [] }
        var seen = Set<String>()
        var aliases: [String] = []
        for part in raw.split(separator: ",") {
            let alias = part.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !alias.isEmpty, seen.insert(alias).inserted else { continue }
            aliases.append(alias)
        }
        return aliases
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
              --whisper-model <id-or-path> Whisper model for /v1/audio/transcriptions
              --sortformer-model-dir <path> Local Sortformer weights for optional diarization
                                           (omit --model to run whisper-only mode)
              --batch-v2                   Enable continuous batching on supported text models
              --max-concurrency <N>        Maximum active continuous-batching requests
              --kv-cache-mb <N>            Continuous-batching KV budget in MiB
              --mtp-mode <fixed:N|adaptive> Inline MTP draft mode (fixed:1..5 or adaptive)
              --mtp-max-draft <1..5>       Maximum inline MTP draft tokens per round
              --qwen4-batched-qsa          Enable batched QSA on Qwen4 models for B=2..4
              --api-key <secret>           Require Authorization: Bearer <secret> or x-api-key
                                           (health and OPTIONS stay open)
              --model-aliases <a,b,...>    Extra model names listed and accepted for the
                                           primary model; unknown names return 404
              --chat-template <path>       Path to a Jinja chat template that overrides the model's embedded template.
              --list-routes                Print the server route manifest
          -h, --help                       Print this help

        Environment:
          MLX_SERVER_MODEL, MLX_SERVER_REVISION, MLX_SERVER_HOST, MLX_SERVER_PORT,
          MLX_SERVER_MODEL_TYPE, MLX_SERVER_TOOL_CALL_PARSER, MLX_SERVER_REASONING_PARSER,
          MLX_SERVER_EMBEDDING_MODEL, MLX_SERVER_WHISPER_MODEL, MLX_SERVER_SERVED_MODEL_NAME,
          MLX_SERVER_BATCH_V2, MLX_SERVER_MAX_CONCURRENCY, MLX_SERVER_KV_CACHE_MB,
          MLX_SERVER_MTP_MODE, MLX_SERVER_MTP_MAX_DRAFT, MLX_SERVER_QWEN4_BATCHED_QSA,
          MLX_SERVER_API_KEY, MLX_SERVER_MODEL_ALIASES, MLX_SERVER_CHAT_TEMPLATE,
          MLX_SERVER_STALL_WATCHDOG_SECONDS
        """

    static func parseBoolean(_ raw: String?, option: String) throws -> Bool {
        switch raw?.lowercased() {
        case nil, "0", "false":
            return false
        case "1", "true":
            return true
        case .some(let value):
            throw MLXServerCLIError.invalidBoolean(option, value)
        }
    }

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

    private static func parseMTPMode(_ raw: String?, option: String) throws -> MLXServerMTPMode? {
        guard let raw else { return nil }
        guard let parsed = MLXServerMTPMode(cliValue: raw) else {
            throw MLXServerCLIError.invalidMTPMode(option, raw)
        }
        return parsed
    }

    private static func parseMTPMaxDraft(_ raw: String?, option: String) throws -> Int? {
        guard let raw else { return nil }
        guard let value = Int(raw),
            MLXServerMTPMode.supportedDepthRange.contains(value),
            String(value) == raw
        else {
            throw MLXServerCLIError.invalidMTPMaxDraft(option, raw)
        }
        return value
    }

}
