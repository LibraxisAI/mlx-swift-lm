// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

public enum OpenAIRole: String, Codable, Sendable {
    case system
    case user
    case assistant
    case tool

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let role = try container.decode(String.self)
        if role == "developer" {
            self = .system
        } else if let knownRole = Self(rawValue: role) {
            self = knownRole
        } else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "Unsupported chat message role")
        }
    }
}

/// Inline encoded input only. Decoding/admission belongs to the actual loaded
/// model path; this DTO does not fetch URLs, decode bytes or advertise support.
public struct OpenAIInputAudio: Codable, Sendable, Equatable {
    public enum Format: String, Codable, Sendable { case wav, mp3 }
    public let data: String
    public let format: Format
    public init(data: String, format: Format) {
        self.data = data
        self.format = format
    }
}

public enum OpenAIContentPart: Codable, Sendable, Equatable {
    case text(String)
    case imageURL(String)
    case imageURLDetail(String, detail: String)
    case videoURL(String)
    case inputAudio(OpenAIInputAudio)
    case unsupported(type: String)

    private enum CodingKeys: String, CodingKey {
        case type
        case text
        case imageURL = "image_url"
        case fileID = "file_id"
        case videoURL = "video_url"
        case inputAudio = "input_audio"
        case url
        case detail
    }

    private enum PartType: String, Codable {
        case text
        case inputText = "input_text"
        case inputImage = "input_image"
        case imageURL = "image_url"
        case videoURL = "video_url"
        case inputAudio = "input_audio"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let type = try container.decode(String.self, forKey: .type)
        switch type {
        case PartType.text.rawValue, PartType.inputText.rawValue, "output_text":
            self = .text(try container.decode(String.self, forKey: .text))
        case PartType.imageURL.rawValue:
            let image = try container.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageURL)
            let url = try image.decode(String.self, forKey: .url)
            self = Self.decodedImagePart(
                url: url,
                detail: try image.decodeIfPresent(String.self, forKey: .detail))
        case PartType.inputImage.rawValue:
            // Responses uses a direct URL string; Chat uses {"url": ...}.
            // Preserve the media in the canonical Chat translation instead of
            // dropping it as an unknown part. File IDs need a separate resolver.
            guard try container.decodeIfPresent(String.self, forKey: .fileID) == nil else {
                throw DecodingError.dataCorruptedError(
                    forKey: .fileID, in: container,
                    debugDescription: "Uploaded image file IDs are unsupported; supply image_url")
            }
            let url = try container.decode(String.self, forKey: .imageURL)
            self = Self.decodedImagePart(
                url: url,
                detail: try container.decodeIfPresent(String.self, forKey: .detail))
        case PartType.videoURL.rawValue:
            let video = try container.nestedContainer(keyedBy: CodingKeys.self, forKey: .videoURL)
            self = .videoURL(try video.decode(String.self, forKey: .url))
        case PartType.inputAudio.rawValue:
            self = .inputAudio(try container.decode(OpenAIInputAudio.self, forKey: .inputAudio))
        default:
            self = .unsupported(type: type)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .text(let text):
            try container.encode(PartType.text.rawValue, forKey: .type)
            try container.encode(text, forKey: .text)
        case .imageURL(let url):
            try container.encode(PartType.imageURL.rawValue, forKey: .type)
            var image = container.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageURL)
            try image.encode(url, forKey: .url)
        case .imageURLDetail(let url, let detail):
            try container.encode(PartType.imageURL.rawValue, forKey: .type)
            var image = container.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageURL)
            try image.encode(url, forKey: .url)
            try image.encode(detail, forKey: .detail)
        case .videoURL(let url):
            try container.encode(PartType.videoURL.rawValue, forKey: .type)
            var video = container.nestedContainer(keyedBy: CodingKeys.self, forKey: .videoURL)
            try video.encode(url, forKey: .url)
        case .inputAudio(let audio):
            try container.encode(PartType.inputAudio.rawValue, forKey: .type)
            try container.encode(audio, forKey: .inputAudio)
        case .unsupported(let type):
            try container.encode(type, forKey: .type)
        }
    }
    private static func decodedImagePart(url: String, detail: String?) -> Self {
        guard
            let normalized = detail?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased(),
            !normalized.isEmpty,
            normalized != "auto"
        else {
            return .imageURL(url)
        }
        return .imageURLDetail(url, detail: normalized)
    }
}

public enum OpenAIMessageContent: Codable, Sendable, Equatable {
    case text(String)
    case parts([OpenAIContentPart])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let text = try? container.decode(String.self) {
            self = .text(text)
        } else {
            self = .parts(try container.decode([OpenAIContentPart].self))
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .text(let text):
            try container.encode(text)
        case .parts(let parts):
            try container.encode(parts)
        case .null:
            try container.encodeNil()
        }
    }

    public var text: String {
        switch self {
        case .text(let text):
            return text
        case .parts(let parts):
            return parts.compactMap {
                if case .text(let text) = $0 { return text }
                return nil
            }.joined()
        case .null:
            return ""
        }
    }

    /// The `type` of the first part this server does not serve
    /// (``OpenAIContentPart/unsupported(type:)``), nil when it serves every
    /// part. ``text`` keeps only text parts, so request preparation refuses
    /// such content instead of answering from what is left of it
    /// (`OpenAIRequestValidation`).
    public var unsupportedPartType: String? {
        guard case .parts(let parts) = self else { return nil }
        for part in parts {
            if case .unsupported(let type) = part { return type }
        }
        return nil
    }

    /// True if any content part carries image, video or audio media (which the
    /// text-only ``MLXModelContainerEngine`` cannot serve). ``text`` flattens
    /// content to its text parts only, so media would otherwise be silently
    /// dropped; engines use this to reject such requests instead.
    public var hasMedia: Bool {
        if case .parts(let parts) = self {
            return parts.contains { part in
                switch part {
                case .imageURL, .imageURLDetail, .videoURL, .inputAudio: return true
                case .text, .unsupported: return false
                }
            }
        }
        return false
    }
}

public struct OpenAIChatMessage: Codable, Sendable, Equatable {
    public var role: OpenAIRole
    public var content: OpenAIMessageContent
    public var name: String?
    public var toolCallID: String?
    public var toolCalls: [OpenAIToolCall]?
    public var reasoningContent: String?

    private enum CodingKeys: String, CodingKey {
        case role
        case content
        case name
        case toolCallID = "tool_call_id"
        case toolCalls = "tool_calls"
        case reasoningContent = "reasoning_content"
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        role = try values.decode(OpenAIRole.self, forKey: .role)
        toolCalls = try values.decodeIfPresent([OpenAIToolCall].self, forKey: .toolCalls)
        if values.contains(.content) {
            content = try values.decode(OpenAIMessageContent.self, forKey: .content)
        } else if role == .assistant, toolCalls?.isEmpty == false {
            // A tool-only assistant message may omit content. Do not broaden
            // that allowance to missing user/system/tool payloads or empty calls.
            content = .null
        } else {
            content = try values.decode(OpenAIMessageContent.self, forKey: .content)
        }
        name = try values.decodeIfPresent(String.self, forKey: .name)
        toolCallID = try values.decodeIfPresent(String.self, forKey: .toolCallID)
        reasoningContent = try values.decodeIfPresent(String.self, forKey: .reasoningContent)
    }

    public init(
        role: OpenAIRole,
        content: OpenAIMessageContent,
        name: String? = nil,
        toolCallID: String? = nil,
        toolCalls: [OpenAIToolCall]? = nil,
        reasoningContent: String? = nil
    ) {
        self.role = role
        self.content = content
        self.name = name
        self.toolCallID = toolCallID
        self.toolCalls = toolCalls
        self.reasoningContent = reasoningContent
    }

    public var textContent: String {
        content.text
    }

    public func chatMessage() -> Chat.Message {
        switch role {
        case .system:
            return .system(textContent)
        case .user:
            return .user(textContent)
        case .assistant:
            return .assistant(textContent)
        case .tool:
            return .tool(textContent)
        }
    }
}

extension Array where Element == OpenAIChatMessage {
    func hoistingSystemMessages() -> Self {
        var history: Self = []
        var leadingSystem: OpenAIChatMessage?
        var systemParts: [OpenAIContentPart] = []
        var seenText: Set<String> = []
        var hasNonTextParts = false

        for message in self {
            guard message.role == .system else {
                history.append(message)
                continue
            }

            let text = message.textContent.trimmingCharacters(in: .whitespacesAndNewlines)
            let keepText = !text.isEmpty && seenText.insert(text).inserted
            let parts: [OpenAIContentPart]
            if case .parts(let original) = message.content,
                message.content.hasMedia || message.content.unsupportedPartType != nil
            {
                // Preserve media and unsupported parts for the usual validation.
                hasNonTextParts = true
                parts = original.filter {
                    if case .text = $0 { return keepText }
                    return true
                }
            } else {
                guard keepText else { continue }
                parts = [.text(text)]
            }

            if keepText, seenText.count > 1 { systemParts.append(.text("\n\n")) }
            systemParts.append(contentsOf: parts)
            if leadingSystem == nil { leadingSystem = message }
        }

        if var leadingSystem {
            let content = OpenAIMessageContent.parts(systemParts)
            leadingSystem.content = hasNonTextParts ? content : .text(content.text)
            history.insert(leadingSystem, at: 0)
        }
        return history
    }
}

public struct OpenAIFunctionDefinition: Codable, Sendable, Equatable {
    public var name: String
    public var description: String?
    public var parameters: JSONValue?
    public var strict: Bool?

    public init(
        name: String,
        description: String? = nil,
        parameters: JSONValue? = nil,
        strict: Bool? = nil
    ) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.strict = strict
    }
}

public struct OpenAITool: Codable, Sendable, Equatable {
    public var type: String
    public var function: OpenAIFunctionDefinition

    private enum CodingKeys: String, CodingKey {
        case type
        case function
        case name
        case description
        case parameters
        case strict
        case inputSchema = "input_schema"
    }

    public init(type: String = "function", function: OpenAIFunctionDefinition) {
        self.type = type
        self.function = function
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.type = (try? container.decode(String.self, forKey: .type)) ?? "function"

        if let function = try? container.decode(OpenAIFunctionDefinition.self, forKey: .function) {
            self.function = function
            return
        }

        let parameters =
            try container.decodeIfPresent(JSONValue.self, forKey: .parameters)
            ?? container.decodeIfPresent(JSONValue.self, forKey: .inputSchema)
        self.function = OpenAIFunctionDefinition(
            name: try container.decode(String.self, forKey: .name),
            description: try container.decodeIfPresent(String.self, forKey: .description),
            parameters: parameters,
            strict: try container.decodeIfPresent(Bool.self, forKey: .strict)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(type, forKey: .type)
        try container.encode(function, forKey: .function)
    }

    public func toolSpec() -> ToolSpec {
        var functionObject: [String: any Sendable] = ["name": function.name]
        if let description = function.description {
            functionObject["description"] = description
        }
        if let parameters = function.parameters {
            functionObject["parameters"] =
                parameters.sanitizedToolSchema(isRoot: true).sendableValue
        }
        if let strict = function.strict {
            functionObject["strict"] = strict
        }
        return [
            "type": type,
            "function": functionObject,
        ]
    }
}

extension JSONValue {
    /// Normalize JSON Schema nodes so strict chat templates (such as Gemma-4's
    /// `format_parameters` macro, which evaluates `value['type'] | upper` on
    /// every property and recurses on `object` entries lacking `properties`)
    /// never fail with a template runtime error on valid MCP/OpenAI tool specs.
    func sanitizedToolSchema(isRoot: Bool = false) -> JSONValue {
        guard case .object(var dict) = self else { return self }

        if case .array(let types) = dict["type"] {
            let stringTypes = types.compactMap { entry -> String? in
                if case .string(let s) = entry { return s }
                return nil
            }
            let nonNull = stringTypes.filter { $0.lowercased() != "null" }
            dict["type"] = .string(nonNull.first ?? "string")
            if stringTypes.contains(where: { $0.lowercased() == "null" }) {
                dict["nullable"] = .bool(true)
            }
        } else if case .string(let existingType) = dict["type"], !existingType.isEmpty {
            // Keep explicit non-empty string type verbatim.
        } else {
            var resolvedBranch: [String: JSONValue]? = nil
            var hasNullBranch = false
            for unionKey in ["anyOf", "oneOf"] {
                if case .array(let branches) = dict[unionKey] {
                    for branch in branches {
                        guard case .object(let branchObj) = branch else { continue }
                        if case .string(let btype) = branchObj["type"] {
                            if btype.lowercased() == "null" {
                                hasNullBranch = true
                            } else if resolvedBranch == nil && !btype.isEmpty {
                                resolvedBranch = branchObj
                            }
                        }
                    }
                }
            }
            if let branch = resolvedBranch, let branchType = branch["type"] {
                dict["type"] = branchType
                for key in ["properties", "required", "items", "enum"] {
                    if dict[key] == nil, let inherited = branch[key] {
                        dict[key] = inherited
                    }
                }
                if hasNullBranch {
                    dict["nullable"] = .bool(true)
                }
            } else if isRoot || dict["properties"] != nil {
                dict["type"] = .string("object")
            } else if dict["items"] != nil {
                dict["type"] = .string("array")
            } else if dict["enum"] != nil {
                dict["type"] = .string("string")
            } else {
                dict["type"] = .string("object")
            }
        }

        if case .string(let normType) = dict["type"] {
            switch normType.lowercased() {
            case "object":
                if case .object(let props) = dict["properties"] {
                    var sanitizedProps: [String: JSONValue] = [:]
                    for (key, value) in props {
                        if case .object = value {
                            sanitizedProps[key] = value.sanitizedToolSchema(isRoot: false)
                        } else {
                            sanitizedProps[key] = .object(["type": .string("string")])
                        }
                    }
                    dict["properties"] = .object(sanitizedProps)
                } else {
                    dict["properties"] = .object([:])
                }
            case "array":
                if case .object = dict["items"] {
                    dict["items"] = dict["items"]?.sanitizedToolSchema(isRoot: false)
                }
            default:
                break
            }
        }

        return .object(dict)
    }

    fileprivate var sendableValue: any Sendable {
        switch self {
        case .null:
            return JSONNull()
        case .bool(let value):
            return value
        case .int(let value):
            return value
        case .double(let value):
            return value
        case .string(let value):
            return value
        case .array(let values):
            return values.map(\.sendableValue)
        case .object(let object):
            return object.mapValues(\.sendableValue)
        }
    }
}

private struct JSONNull: Sendable, Hashable {}

public struct OpenAIToolCall: Codable, Sendable, Equatable {
    public struct Function: Codable, Sendable, Equatable {
        public var name: String
        public var arguments: String

        public init(name: String, arguments: String) {
            self.name = name
            self.arguments = arguments
        }
    }

    public var id: String
    public var type: String
    public var function: Function
    public var index: Int?

    public init(id: String, type: String = "function", function: Function, index: Int? = nil) {
        self.id = id
        self.type = type
        self.function = function
        self.index = index
    }
}

/// A streamed `tool_calls` entry in the OpenAI chunk shape: a call's first
/// fragment carries `id`, `type` and `function.name`; later fragments carry
/// only `index` and an `arguments` fragment. A complete call is one entry
/// and encodes exactly like `OpenAIToolCall`.
public struct OpenAIToolCallDelta: Codable, Sendable, Equatable {
    public struct Function: Codable, Sendable, Equatable {
        public var name: String?
        public var arguments: String?

        public init(name: String? = nil, arguments: String? = nil) {
            self.name = name
            self.arguments = arguments
        }
    }

    public var index: Int?
    public var id: String?
    public var type: String?
    public var function: Function?

    public init(index: Int?, id: String? = nil, type: String? = nil, function: Function? = nil) {
        self.index = index
        self.id = id
        self.type = type
        self.function = function
    }

    public init(_ call: OpenAIToolCall) {
        self.init(
            index: call.index, id: call.id, type: call.type,
            function: .init(name: call.function.name, arguments: call.function.arguments))
    }
}

public enum OpenAIToolChoice: Codable, Sendable, Equatable {
    public enum Mode: String, Codable, Sendable {
        case none
        case auto
        case required
    }

    case mode(Mode)
    case function(name: String)

    private enum CodingKeys: String, CodingKey {
        case type
        case function
        case name
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let raw = try? container.decode(String.self),
            let mode = Mode(rawValue: raw)
        {
            self = .mode(mode)
            return
        }

        let object = try decoder.container(keyedBy: CodingKeys.self)
        if let mode = try? object.decode(Mode.self, forKey: .type) {
            self = .mode(mode)
            return
        }
        let type = try object.decode(String.self, forKey: .type)
        guard type == "function" else {
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: object,
                debugDescription:
                    "named tool_choice type must be 'function'")
        }
        let topLevelName = try object.decodeIfPresent(String.self, forKey: .name)
        var nestedName: String?
        if object.contains(.function) {
            let function = try object.nestedContainer(
                keyedBy: CodingKeys.self, forKey: .function)
            nestedName = try function.decodeIfPresent(String.self, forKey: .name)
        }
        if let topLevelName, let nestedName, topLevelName != nestedName {
            throw DecodingError.dataCorruptedError(
                forKey: .name,
                in: object,
                debugDescription: "tool_choice contains conflicting function names")
        }
        guard let name = topLevelName ?? nestedName else {
            throw DecodingError.keyNotFound(
                CodingKeys.name,
                .init(
                    codingPath: decoder.codingPath,
                    debugDescription: "named tool_choice requires a function name"))
        }
        self = .function(name: name)
    }

    public func encode(to encoder: Encoder) throws {
        switch self {
        case .mode(let mode):
            var container = encoder.singleValueContainer()
            try container.encode(mode.rawValue)
        case .function(let name):
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode("function", forKey: .type)
            var function = container.nestedContainer(keyedBy: CodingKeys.self, forKey: .function)
            try function.encode(name, forKey: .name)
        }
    }
}

public struct OpenAIReasoningConfig: Codable, Sendable, Equatable {
    public var enabled: Bool?
    public var effort: String?

    public init(enabled: Bool? = nil, effort: String? = nil) {
        self.enabled = enabled
        self.effort = effort
    }
}

/// The `chat_template_kwargs` subset the server honors. Other keys are ignored
/// so a request cannot inject arbitrary template variables.
public struct OpenAIChatTemplateKwargs: Codable, Sendable, Equatable {
    public var enableThinking: Bool?

    private enum CodingKeys: String, CodingKey {
        case enableThinking = "enable_thinking"
    }

    public init(enableThinking: Bool? = nil) {
        self.enableThinking = enableThinking
    }
}

public struct OpenAIChatCompletionRequest: Codable, Sendable, Equatable {
    public var model: String
    public var messages: [OpenAIChatMessage]
    public var tools: [OpenAITool]?
    public var toolChoice: OpenAIToolChoice?
    public var parallelToolCalls: Bool?
    public var toolCallParser: String?
    public var reasoningParser: ReasoningParserFormat?
    public var reasoning: OpenAIReasoningConfig?
    public var chatTemplateKwargs: OpenAIChatTemplateKwargs?
    public var responseFormat: OpenAIResponseFormat?
    public var stream: Bool?
    public var temperature: Float?
    public var topP: Float?
    public var topK: Int?
    public var minP: Float?
    private var legacyMaxTokens: Int?
    private var maxCompletionTokens: Int?
    public var maxTokens: Int? {
        get { maxCompletionTokens ?? legacyMaxTokens }
        set {
            maxCompletionTokens = nil
            legacyMaxTokens = newValue
        }
    }
    public var presencePenalty: Float?
    public var frequencyPenalty: Float?
    public var repetitionPenalty: Float?
    public var stop: [String]?
    public var seed: UInt64?
    public var logitBias: [String: Float]?
    public var streamOptions: OpenAIStreamOptions?
    /// Set by `MLXOpenAIService.streamChatCompletionFrames`: the engine may
    /// expose tool calls as `.toolCallDelta` while they are generated. Never
    /// read from or written to the wire.
    public var streamToolCallDeltas = false

    private enum CodingKeys: String, CodingKey {
        case model
        case messages
        case tools
        case toolChoice = "tool_choice"
        case parallelToolCalls = "parallel_tool_calls"
        case toolCallParser = "tool_call_parser"
        case reasoningParser = "reasoning_parser"
        case reasoning
        case chatTemplateKwargs = "chat_template_kwargs"
        case responseFormat = "response_format"
        case stream
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case legacyMaxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case presencePenalty = "presence_penalty"
        case frequencyPenalty = "frequency_penalty"
        case repetitionPenalty = "repetition_penalty"
        case stop
        case seed
        case logitBias = "logit_bias"
        case streamOptions = "stream_options"
    }

    public init(
        model: String,
        messages: [OpenAIChatMessage],
        tools: [OpenAITool]? = nil,
        toolChoice: OpenAIToolChoice? = nil,
        parallelToolCalls: Bool? = nil,
        toolCallParser: String? = nil,
        reasoningParser: ReasoningParserFormat? = nil,
        reasoning: OpenAIReasoningConfig? = nil,
        responseFormat: OpenAIResponseFormat? = nil,
        stream: Bool? = nil,
        temperature: Float? = nil,
        topP: Float? = nil,
        topK: Int? = nil,
        minP: Float? = nil,
        maxTokens: Int? = nil,
        presencePenalty: Float? = nil,
        frequencyPenalty: Float? = nil,
        repetitionPenalty: Float? = nil,
        stop: [String]? = nil,
        seed: UInt64? = nil,
        logitBias: [String: Float]? = nil,
        streamOptions: OpenAIStreamOptions? = nil,
        chatTemplateKwargs: OpenAIChatTemplateKwargs? = nil
    ) {
        self.model = model
        self.messages = messages
        self.tools = tools
        self.toolChoice = toolChoice
        self.parallelToolCalls = parallelToolCalls
        self.toolCallParser = toolCallParser
        self.reasoningParser = reasoningParser
        self.reasoning = reasoning
        self.responseFormat = responseFormat
        self.stream = stream
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.legacyMaxTokens = maxTokens
        self.presencePenalty = presencePenalty
        self.frequencyPenalty = frequencyPenalty
        self.repetitionPenalty = repetitionPenalty
        self.stop = stop
        self.seed = seed
        self.logitBias = logitBias
        self.streamOptions = streamOptions
        self.chatTemplateKwargs = chatTemplateKwargs
    }

    /// The first unsupported content part type across the messages
    /// (``OpenAIMessageContent/unsupportedPartType``), in message order.
    public var unsupportedContentPartType: String? {
        messages.lazy.compactMap(\.content.unsupportedPartType).first
    }

    public var generationParameters: GenerateParameters {
        generationParameters(defaults: nil)
    }

    func generationParameters(
        defaults: GenerationConfigFile.SamplingDefaults?,
        modelLimits: MLXModelCardLimits? = nil,
        promptTokenCount: Int = 0
    ) -> GenerateParameters {
        GenerateParameters(
            maxTokens: MLXLMServer.resolvedOutputTokenLimit(
                maxTokens, modelLimits: modelLimits, promptTokenCount: promptTokenCount),
            temperature: temperature ?? defaults?.temperature ?? 0.6,
            topP: topP ?? defaults?.topP ?? 1.0,
            topK: topK ?? defaults?.topK ?? 0,
            minP: minP ?? 0,
            repetitionPenalty: repetitionPenalty ?? defaults?.repetitionPenalty,
            presencePenalty: presencePenalty ?? defaults?.presencePenalty,
            frequencyPenalty: frequencyPenalty
        )
    }
}

public struct OpenAIStreamOptions: Codable, Sendable, Equatable {
    public var includeUsage: Bool?
    public var continuousUsageStats: Bool?

    private enum CodingKeys: String, CodingKey {
        case includeUsage = "include_usage"
        case continuousUsageStats = "continuous_usage_stats"
    }

    public init(includeUsage: Bool? = nil, continuousUsageStats: Bool? = nil) {
        self.includeUsage = includeUsage
        self.continuousUsageStats = continuousUsageStats
    }
}

public struct OpenAICachedTokenDetails: Codable, Sendable, Equatable {
    public var cachedTokens: Int

    private enum CodingKeys: String, CodingKey {
        case cachedTokens = "cached_tokens"
    }

    public init(cachedTokens: Int) { self.cachedTokens = cachedTokens }
}

/// Emitted only when a soft reasoning window finished the thought, so
/// ordinary responses keep their exact wire shape.
public struct OpenAICompletionTokensDetails: Codable, Sendable, Equatable {
    public var reasoningTokens: Int
    public var reasoningFinisherTriggered: Bool?

    private enum CodingKeys: String, CodingKey {
        case reasoningTokens = "reasoning_tokens"
        case reasoningFinisherTriggered = "reasoning_finisher_triggered"
    }

    public init(reasoningTokens: Int = 0, reasoningFinisherTriggered: Bool? = nil) {
        self.reasoningTokens = max(0, reasoningTokens)
        self.reasoningFinisherTriggered = reasoningFinisherTriggered == true ? true : nil
    }
}

public struct OpenAIUsage: Codable, Sendable, Equatable {
    public var promptTokens: Int
    public var completionTokens: Int
    public var totalTokens: Int
    public var promptTokensDetails: OpenAICachedTokenDetails?
    public var completionTokensDetails: OpenAICompletionTokensDetails?
    /// Header-only soft reasoning window; never encoded.
    public var reasoningWindowTokens: Int? = nil

    private enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
        case promptTokensDetails = "prompt_tokens_details"
        case completionTokensDetails = "completion_tokens_details"
    }

    public init(
        promptTokens: Int, completionTokens: Int, cachedPromptTokens: Int? = nil,
        reasoningTokens: Int? = nil, reasoningFinisherTriggered: Bool = false
    ) {
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.totalTokens = promptTokens + completionTokens
        self.promptTokensDetails = cachedPromptTokens.map {
            .init(cachedTokens: min(max(0, $0), max(0, promptTokens)))
        }
        self.completionTokensDetails =
            reasoningFinisherTriggered
            ? .init(
                reasoningTokens: min(reasoningTokens ?? 0, max(0, completionTokens)),
                reasoningFinisherTriggered: true)
            : nil
    }

    var reasoningFinisherTriggered: Bool {
        completionTokensDetails?.reasoningFinisherTriggered == true
    }
}

public struct OpenAIChatCompletionChunk: Codable, Sendable, Equatable {
    public struct Choice: Codable, Sendable, Equatable {
        public var index: Int
        public var delta: Delta
        public var finishReason: String?
        public var logprobs: OpenAIChatLogprobs?

        private enum CodingKeys: String, CodingKey {
            case index
            case delta
            case finishReason = "finish_reason"
            case logprobs
        }

        public init(
            index: Int, delta: Delta, finishReason: String?, logprobs: OpenAIChatLogprobs? = nil
        ) {
            self.index = index
            self.delta = delta
            self.finishReason = finishReason
            self.logprobs = logprobs
        }
    }

    public struct Delta: Codable, Sendable, Equatable {
        public var role: String?
        public var content: String?
        /// AI SDK reads `reasoning_content`; ForgeCode/other clients read
        /// `reasoning`.  Both are emitted whenever reasoning tokens are
        /// present so the coordinator can relay chunks without a JSON
        /// round-trip to duplicate the field.
        public var reasoning: String?
        public var reasoningContent: String?
        public var toolCalls: [OpenAIToolCallDelta]?

        private enum CodingKeys: String, CodingKey {
            case role
            case content
            case reasoning
            case reasoningContent = "reasoning_content"
            case toolCalls = "tool_calls"
        }

        public init(
            role: String?,
            content: String?,
            reasoningContent: String?,
            toolCalls: [OpenAIToolCallDelta]?
        ) {
            self.role = role
            self.content = content
            // Emit both fields so the coordinator can pass chunks through
            // without a JSON unmarshal → re-marshal round-trip.
            self.reasoning = reasoningContent
            self.reasoningContent = reasoningContent
            self.toolCalls = toolCalls
        }
    }

    public var id: String
    public var object: String
    public var created: Int
    public var model: String
    public var choices: [Choice]
    public var usage: OpenAIUsage?

    public init(
        id: String,
        model: String,
        choices: [Choice],
        usage: OpenAIUsage?,
        created: Int = Int(Date().timeIntervalSince1970)
    ) {
        self.id = id
        self.object = "chat.completion.chunk"
        self.created = created
        self.model = model
        self.choices = choices
        self.usage = usage
    }
}
