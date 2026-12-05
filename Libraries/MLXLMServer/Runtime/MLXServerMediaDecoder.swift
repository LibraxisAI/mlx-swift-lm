// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Hummingbird
import MLXLMCommon

#if canImport(CoreImage)
import CoreImage
#endif

extension MLXModelContainerEngineError {
    struct InvalidMedia: LocalizedError, HTTPResponseError {
        let message: String

        var errorDescription: String? { message }
        var status: HTTPResponse.Status { .badRequest }

        func response(from request: Request, context: some RequestContext) throws -> Response {
            var response = try context.responseEncoder.encode(
                OpenAIErrorResponse(message: message, type: "invalid_request_error"),
                from: request, context: context)
            response.status = status
            return response
        }
    }
}

enum MLXServerMediaDecoder {
    static var maxImageCount: Int {
        ProcessInfo.processInfo.environment["MLX_SERVER_MAX_IMAGE_COUNT"]
            .flatMap(Int.init)
            .map { max(1, $0) } ?? 64
    }
    private static let maxImageBytes = 25 * 1024 * 1024
    private static let maxBase64Bytes = ((maxImageBytes + 2) / 3) * 4
    private static let imageTypes: Set<String> = ["png", "jpeg", "jpg", "webp", "gif"]

    static func imagesByMessage(_ messages: [OpenAIChatMessage]) throws -> [[UserInput.Image]] {
        let imageLimit = maxImageCount
        var count = 0
        let specsByMessage = try messages.map { message in
            guard case .parts(let parts) = message.content else {
                return [(url: String, detail: String?)]()
            }
            return try parts.compactMap { part -> (url: String, detail: String?)? in
                switch part {
                case .imageURL(let url):
                    count += 1
                    guard count <= imageLimit else {
                        throw invalid("A request may contain at most \(imageLimit) images.")
                    }
                    return (url, nil)
                case .imageURLDetail(let url, let detail):
                    count += 1
                    guard count <= imageLimit else {
                        throw invalid("A request may contain at most \(imageLimit) images.")
                    }
                    return (url, detail)
                case .videoURL, .inputAudio:
                    throw invalid("Send inline images. Video and audio content are unsupported.")
                case .text, .unsupported:
                    return nil
                }
            }
        }
        return try specsByMessage.map { try $0.map { try decodeImage($0.url, detail: $0.detail) } }
    }

    private static func decodeImage(_ url: String, detail: String? = nil) throws -> UserInput.Image
    {
        let bytes = url.utf8
        guard let comma = bytes.prefix(32).firstIndex(of: 0x2C) else {
            throw invalidDataURI
        }
        let header = String(decoding: bytes[..<comma], as: UTF8.self).lowercased()
        guard header.hasPrefix("data:image/"), header.hasSuffix(";base64") else {
            throw invalidDataURI
        }
        let type = String(header.dropFirst("data:image/".count).dropLast(";base64".count))
        guard imageTypes.contains(type) else { throw invalidDataURI }

        let payload = bytes[bytes.index(after: comma)...]
        guard payload.count <= maxBase64Bytes else { throw oversizedImage }
        guard !payload.isEmpty,
            let data = Data(base64Encoded: String(decoding: payload, as: UTF8.self))
        else {
            throw invalidDataURI
        }
        guard data.count <= maxImageBytes else { throw oversizedImage }
        guard matchesImageType(data, type: type) else {
            throw invalid("The image bytes do not match the declared data URI image type.")
        }

        #if canImport(CoreImage)
        guard let image = CIImage(data: data), !image.extent.isEmpty, !image.extent.isInfinite
        else {
            throw invalid("The inline image could not be decoded.")
        }
        return .init(source: .ciImage(image), detail: detail)
        #else
        throw invalid("Inline image decoding requires Core Image on this server.")
        #endif
    }

    private static func matchesImageType(_ data: Data, type: String) -> Bool {
        switch type {
        case "png":
            return data.starts(with: [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        case "jpeg", "jpg":
            return data.starts(with: [0xFF, 0xD8, 0xFF])
        case "webp":
            return data.starts(with: "RIFF".utf8) && data.dropFirst(8).starts(with: "WEBP".utf8)
        case "gif":
            return data.starts(with: "GIF87a".utf8) || data.starts(with: "GIF89a".utf8)
        default:
            return false
        }
    }

    private static var invalidDataURI: MLXModelContainerEngineError.InvalidMedia {
        invalid("Image URLs must be inline base64 data URIs for PNG, JPEG, WebP, or GIF.")
    }

    private static var oversizedImage: MLXModelContainerEngineError.InvalidMedia {
        invalid("Each inline image must decode to at most 25 MiB.")
    }

    private static func invalid(_ message: String) -> MLXModelContainerEngineError.InvalidMedia {
        .init(message: message)
    }
}
