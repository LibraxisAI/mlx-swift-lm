import Foundation
import Hummingbird

/// One named part of a `multipart/form-data` body.
public struct MultipartFormPart: Sendable, Equatable {
    public var name: String
    public var filename: String?
    public var contentType: String?
    /// The part's raw bytes. Never decoded as text by the parser.
    public var data: Data

    public init(name: String, filename: String? = nil, contentType: String? = nil, data: Data) {
        self.name = name
        self.filename = filename
        self.contentType = contentType
        self.data = data
    }
}

public enum MultipartFormError: Error, LocalizedError, Equatable, HTTPResponseError {
    case unsupportedContentType
    case missingBoundary
    case malformedBody(String)
    case bodyTooLarge(limit: Int)
    case missingFile
    case invalidField(name: String, reason: String)

    public var status: HTTPResponse.Status {
        switch self {
        case .bodyTooLarge: .contentTooLarge
        default: .badRequest
        }
    }

    public var errorDescription: String? {
        switch self {
        case .unsupportedContentType:
            return "The request body must be multipart/form-data."
        case .missingBoundary:
            return "The multipart/form-data Content-Type has no valid boundary parameter."
        case .malformedBody(let reason):
            return "The multipart/form-data body is malformed: \(reason)."
        case .bodyTooLarge(let limit):
            return "The request body is larger than the \(limit / (1024 * 1024)) MiB limit."
        case .missingFile:
            return "The request needs a non-empty 'file' part with the audio to transcribe."
        case .invalidField(let name, let reason):
            return "Invalid value for '\(name)': \(reason)."
        }
    }

    public func response(from request: Request, context: some RequestContext) throws -> Response {
        var response = try context.responseEncoder.encode(
            OpenAIErrorResponse(message: localizedDescription, type: "invalid_request_error"),
            from: request, context: context)
        response.status = status
        return response
    }
}

/// Strict RFC 2046 `multipart/form-data` parser. Part bodies stay raw bytes.
public enum MultipartFormParser {
    /// Largest request body the server reads: 100 MiB.
    public static let maxBytes = 100 * 1024 * 1024

    private static let crlf = Data([0x0D, 0x0A])
    private static let headerEnd = Data([0x0D, 0x0A, 0x0D, 0x0A])
    private static let dashes = Data([0x2D, 0x2D])

    /// The `boundary` parameter of a `multipart/form-data` Content-Type value.
    public static func boundary(fromContentType contentType: String?) throws -> String {
        guard let contentType else { throw MultipartFormError.unsupportedContentType }
        let (mediaType, parameters) = headerValueAndParameters(contentType)
        guard mediaType.lowercased() == "multipart/form-data" else {
            throw MultipartFormError.unsupportedContentType
        }
        // RFC 2046: 1 to 70 characters, not ending in a space.
        guard let boundary = parameters["boundary"],
            (1 ... 70).contains(boundary.utf8.count),
            boundary.utf8.allSatisfy({ $0 >= 0x20 && $0 < 0x7F }),
            !boundary.hasSuffix(" ")
        else {
            throw MultipartFormError.missingBoundary
        }
        return boundary
    }

    /// Splits `body` into its named parts.
    public static func parse(body: Data, boundary: String) throws -> [MultipartFormPart] {
        guard body.count <= maxBytes else {
            throw MultipartFormError.bodyTooLarge(limit: maxBytes)
        }
        let delimiter = dashes + Data(boundary.utf8)
        let end = body.endIndex

        // The first delimiter opens the body or follows a preamble line.
        var searchStart = body.startIndex
        var cursor: Data.Index? = nil
        while let found = body.range(of: delimiter, in: searchStart ..< end) {
            let atLineStart =
                found.lowerBound == body.startIndex
                || (found.lowerBound - body.startIndex >= 2
                    && body[(found.lowerBound - 2) ..< found.lowerBound] == crlf)
            if atLineStart {
                cursor = found.upperBound
                break
            }
            searchStart = found.lowerBound + 1
        }
        guard var position = cursor else {
            throw MultipartFormError.malformedBody("the opening boundary is missing")
        }

        let partDelimiter = crlf + delimiter
        var parts: [MultipartFormPart] = []
        while true {
            if body[position...].starts(with: dashes) {
                return parts
            }
            // Transport padding after a boundary is spaces or tabs, then CRLF.
            while position < end, body[position] == 0x20 || body[position] == 0x09 {
                position += 1
            }
            guard body[position...].starts(with: crlf) else {
                throw MultipartFormError.malformedBody("a boundary line does not end in CRLF")
            }
            position += 2

            guard let headerEndRange = body.range(of: headerEnd, in: position ..< end) else {
                throw MultipartFormError.malformedBody("a part has no header block")
            }
            let headers = try parseHeaders(body[position ..< headerEndRange.lowerBound])
            let contentStart = headerEndRange.upperBound
            guard let closing = body.range(of: partDelimiter, in: contentStart ..< end) else {
                throw MultipartFormError.malformedBody("the closing boundary is missing")
            }

            guard let disposition = headers["content-disposition"] else {
                throw MultipartFormError.malformedBody("a part has no Content-Disposition header")
            }
            let (kind, parameters) = headerValueAndParameters(disposition)
            guard kind.lowercased() == "form-data", let name = parameters["name"] else {
                throw MultipartFormError.malformedBody(
                    "a part's Content-Disposition is not form-data with a name")
            }
            parts.append(
                .init(
                    name: name,
                    filename: parameters["filename"],
                    contentType: headers["content-type"],
                    data: Data(body[contentStart ..< closing.lowerBound])
                ))
            position = closing.upperBound
        }
    }

    /// Builds a transcription request from parsed parts. The audio is the `file`
    /// part, or the `audio` part when there is no `file` part.
    public static func transcriptionRequest(
        from parts: [MultipartFormPart]
    ) throws -> OpenAITranscriptionRequest {
        guard
            let file = parts.first(where: { $0.name == "file" })
                ?? parts.first(where: { $0.name == "audio" }),
            !file.data.isEmpty
        else {
            throw MultipartFormError.missingFile
        }

        var request = OpenAITranscriptionRequest(fileData: file.data)
        if let filename = file.filename, !filename.isEmpty {
            request.filename = filename
        }
        request.model = try textField("model", in: parts)
        request.language = try textField("language", in: parts)
        request.prompt = try textField("prompt", in: parts)

        if let raw = try textField("response_format", in: parts) {
            guard let format = OpenAITranscriptionResponseFormat(rawValue: raw) else {
                throw MultipartFormError.invalidField(
                    name: "response_format", reason: "use json, verbose_json, diarized_json or text"
                )
            }
            request.responseFormat = format
        }
        if let raw = try textField("temperature", in: parts) {
            guard let temperature = Float(raw), temperature.isFinite,
                (0 ... 1).contains(temperature)
            else {
                throw MultipartFormError.invalidField(
                    name: "temperature", reason: "use a number from 0 to 1")
            }
            request.temperature = temperature
        }
        if let raw = try textField("stream", in: parts), raw.lowercased() == "true" {
            throw MultipartFormError.invalidField(
                name: "stream", reason: "streaming transcriptions are not supported")
        }
        if let raw = try textField("diarize", in: parts) {
            switch raw.lowercased() {
            case "true", "1":
                request.diarize = true
            case "false", "0":
                break
            default:
                throw MultipartFormError.invalidField(
                    name: "diarize", reason: "use true or false")
            }
        }
        for field in [
            "num_speakers", "min_speakers", "max_speakers",
            "known_speaker_names", "known_speaker_references",
        ] where parts.contains(where: { $0.name == field }) {
            throw MultipartFormError.invalidField(
                name: field, reason: "Sortformer supports automatic anonymous speaker detection")
        }
        request.timestampGranularities = try timestampGranularitiesField(in: parts)
        request.hotwords = try hotwordsField(in: parts)
        return request
    }

    private static func timestampGranularitiesField(
        in parts: [MultipartFormPart]
    ) throws -> [String] {
        var values: [String] = []
        for part in parts
        where part.name == "timestamp_granularities[]" || part.name == "timestamp_granularities" {
            guard let text = String(data: part.data, encoding: .utf8) else {
                throw MultipartFormError.invalidField(
                    name: "timestamp_granularities[]", reason: "the value is not UTF-8 text")
            }
            for item in text.split(separator: ",") {
                let normalized = item.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                guard !normalized.isEmpty else { continue }
                guard normalized == "segment" || normalized == "word" else {
                    throw MultipartFormError.invalidField(
                        name: "timestamp_granularities[]", reason: "use segment or word")
                }
                if !values.contains(normalized) {
                    values.append(normalized)
                }
            }
        }
        return values
    }

    private static func hotwordsField(in parts: [MultipartFormPart]) throws -> [String] {
        var terms: [String] = []
        for part in parts where part.name == "hotwords" || part.name == "hotwords[]" {
            guard let text = String(data: part.data, encoding: .utf8) else {
                throw MultipartFormError.invalidField(
                    name: "hotwords", reason: "the value is not UTF-8 text")
            }
            for piece in text.split(whereSeparator: { $0 == "," || $0.isNewline }) {
                let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty, !terms.contains(trimmed) {
                    terms.append(trimmed)
                }
            }
        }
        return terms
    }

    /// A text field's trimmed value, or `nil` when the field is absent or empty.
    private static func textField(_ name: String, in parts: [MultipartFormPart]) throws -> String? {
        guard let part = parts.first(where: { $0.name == name }) else { return nil }
        guard let text = String(data: part.data, encoding: .utf8) else {
            throw MultipartFormError.invalidField(name: name, reason: "the value is not UTF-8 text")
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Header fields of one part, keyed by lowercased name.
    private static func parseHeaders(_ block: Data) throws -> [String: String] {
        guard let text = String(data: block, encoding: .utf8) else {
            throw MultipartFormError.malformedBody("a part header is not UTF-8 text")
        }
        var headers: [String: String] = [:]
        for line in text.components(separatedBy: "\r\n") where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else {
                throw MultipartFormError.malformedBody("a part header line has no colon")
            }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            headers[name] = value
        }
        return headers
    }

    /// Splits `value; key=token; key="quoted"` into the value and its parameters.
    /// Parameter names are lowercased. Quoted values keep `;` and unescape `\"`.
    private static func headerValueAndParameters(
        _ header: String
    ) -> (value: String, parameters: [String: String]) {
        var segments: [String] = []
        var current = ""
        var inQuotes = false
        var escaped = false
        for character in header {
            if escaped {
                current.append(character)
                escaped = false
            } else if inQuotes, character == "\\" {
                escaped = true
            } else if character == "\"" {
                inQuotes.toggle()
                current.append(character)
            } else if character == ";", !inQuotes {
                segments.append(current)
                current = ""
            } else {
                current.append(character)
            }
        }
        segments.append(current)

        var parameters: [String: String] = [:]
        for segment in segments.dropFirst() {
            guard let equals = segment.firstIndex(of: "=") else { continue }
            let key = segment[..<equals].trimmingCharacters(in: .whitespaces).lowercased()
            var value = segment[segment.index(after: equals)...].trimmingCharacters(
                in: .whitespaces)
            if value.count >= 2, value.hasPrefix("\""), value.hasSuffix("\"") {
                value = String(value.dropFirst().dropLast())
            }
            parameters[key] = value
        }
        let value = (segments.first ?? "").trimmingCharacters(in: .whitespaces)
        return (value, parameters)
    }
}
