// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation

/// RFC 8259–compliant UTF-8 byte scanner that extracts and compacts JSON values
/// while preserving exact object key insertion order at every nesting depth.
enum JSONSchemaSourceExtractor {
    private static let chatSchemaPath = ["response_format", "json_schema", "schema"]
    private static let responsesSchemaPath = ["text", "format", "schema"]
    private static let maxDepth = 256
    private static let trueLiteral: [UInt8] = [0x74, 0x72, 0x75, 0x65]
    private static let falseLiteral: [UInt8] = [0x66, 0x61, 0x6C, 0x73, 0x65]
    private static let nullLiteral: [UInt8] = [0x6E, 0x75, 0x6C, 0x6C]

    static func extractChatResponseSchema(from data: Data) -> String? {
        extractJSONValue(at: chatSchemaPath, from: data)
    }

    static func extractBatchChatResponseSchemas(from data: Data) -> [String?]? {
        let bytes = Array(data)
        var scanner = Scanner(bytes: bytes)
        scanner.skipBOM()
        scanner.skipWhitespace()
        guard scanner.consumeByte(0x5B) else { return nil }
        scanner.skipWhitespace()

        var schemas: [String?] = []
        if scanner.consumeByte(0x5D) {
            scanner.skipWhitespace()
            return scanner.isAtEnd ? schemas : nil
        }

        while true {
            let result = scanner.findValue(at: chatSchemaPath[...], depth: 1)
            guard result.valid else { return nil }
            if let range = result.range {
                guard let compacted = compact(bytes: bytes, range: range) else { return nil }
                schemas.append(compacted)
            } else {
                schemas.append(nil)
            }
            scanner.skipWhitespace()
            if scanner.consumeByte(0x2C) {
                continue
            }
            if scanner.consumeByte(0x5D) {
                scanner.skipWhitespace()
                return scanner.isAtEnd ? schemas : nil
            }
            return nil
        }
    }

    static func extractResponsesTextSchema(from data: Data) -> String? {
        extractJSONValue(at: responsesSchemaPath, from: data)
    }

    static func extractJSONValue(at path: [String], from data: Data) -> String? {
        let bytes = Array(data)
        var scanner = Scanner(bytes: bytes)
        scanner.skipBOM()
        scanner.skipWhitespace()
        let result = scanner.findValue(at: path[...], depth: 0)
        guard result.valid else { return nil }
        scanner.skipWhitespace()
        guard scanner.isAtEnd, let range = result.range else { return nil }
        return compact(bytes: bytes, range: range)
    }

    static func compactPreservingKeyOrder(_ rawJSON: String) -> String? {
        let bytes = Array(rawJSON.utf8)
        var scanner = Scanner(bytes: bytes)
        scanner.skipBOM()
        scanner.skipWhitespace()
        var output: [UInt8]? = []
        output?.reserveCapacity(bytes.count)
        guard scanner.scanValue(output: &output, depth: 0) else { return nil }
        scanner.skipWhitespace()
        guard scanner.isAtEnd, let compacted = output else { return nil }
        return String(bytes: compacted, encoding: .utf8)
    }

    static func logFallbackToSortedKeys(endpoint: String) {
        let line =
            "mlx-server: could not extract raw json_schema order for \(endpoint); falling back to sorted keys\n"
        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
    }

    private static func compact(bytes: [UInt8], range: Range<Int>) -> String? {
        var scanner = Scanner(bytes: bytes, startIndex: range.lowerBound, endIndex: range.upperBound)
        scanner.skipWhitespace()
        var output: [UInt8]? = []
        output?.reserveCapacity(range.count)
        guard scanner.scanValue(output: &output, depth: 0) else { return nil }
        scanner.skipWhitespace()
        guard scanner.isAtEnd, let compacted = output else { return nil }
        return String(bytes: compacted, encoding: .utf8)
    }

    private struct StringToken {
        let range: Range<Int>
        let hasEscape: Bool
    }

    private struct Scanner {
        private let bytes: [UInt8]
        private var index: Int
        private let endIndex: Int

        init(bytes: [UInt8], startIndex: Int = 0, endIndex: Int? = nil) {
            self.bytes = bytes
            self.index = startIndex
            self.endIndex = endIndex ?? bytes.count
        }

        var isAtEnd: Bool {
            index >= endIndex
        }

        mutating func skipBOM() {
            if endIndex - index >= 3,
                bytes[index] == 0xEF,
                bytes[index + 1] == 0xBB,
                bytes[index + 2] == 0xBF
            {
                index += 3
            }
        }

        mutating func skipWhitespace() {
            while index < endIndex {
                switch bytes[index] {
                case 0x20, 0x09, 0x0A, 0x0D:
                    index += 1
                default:
                    return
                }
            }
        }

        mutating func consumeByte(_ expected: UInt8) -> Bool {
            guard index < endIndex, bytes[index] == expected else { return false }
            index += 1
            return true
        }

        mutating func findValue(
            at path: ArraySlice<String>,
            depth: Int
        ) -> (valid: Bool, range: Range<Int>?) {
            skipWhitespace()
            guard index < endIndex else { return (false, nil) }

            guard let targetKey = path.first else {
                let start = index
                var noOutput: [UInt8]? = nil
                guard scanValue(output: &noOutput, depth: depth) else { return (false, nil) }
                return (true, start ..< index)
            }

            guard bytes[index] == 0x7B else {
                var noOutput: [UInt8]? = nil
                guard scanValue(output: &noOutput, depth: depth) else { return (false, nil) }
                return (true, nil)
            }

            guard depth < JSONSchemaSourceExtractor.maxDepth else { return (false, nil) }
            index += 1
            skipWhitespace()
            if consumeByte(0x7D) {
                return (true, nil)
            }

            let remainingPath = path.dropFirst()
            var keySeen = false
            var matched: Range<Int>?
            while true {
                skipWhitespace()
                guard let keyToken = scanStringToken() else { return (false, nil) }
                skipWhitespace()
                guard consumeByte(0x3A) else { return (false, nil) }
                skipWhitespace()
                if !keySeen, keyMatches(keyToken, target: targetKey) {
                    // Foundation.JSONDecoder uses first-key-wins semantics:
                    // only descend into the first occurrence of targetKey, while
                    // still validating subsequent duplicates and trailing members.
                    keySeen = true
                    let sub = findValue(at: remainingPath, depth: depth + 1)
                    guard sub.valid else { return (false, nil) }
                    matched = sub.range
                } else {
                    var noOutput: [UInt8]? = nil
                    guard scanValue(output: &noOutput, depth: depth + 1) else {
                        return (false, nil)
                    }
                }
                skipWhitespace()
                if consumeByte(0x2C) {
                    continue
                }
                if consumeByte(0x7D) {
                    return (true, matched)
                }
                return (false, nil)
            }
        }

        mutating func scanValue(output: inout [UInt8]?, depth: Int) -> Bool {
            skipWhitespace()
            guard index < endIndex else { return false }

            switch bytes[index] {
            case 0x7B:  // '{'
                guard depth < JSONSchemaSourceExtractor.maxDepth else { return false }
                index += 1
                output?.append(0x7B)
                skipWhitespace()
                if consumeByte(0x7D) {
                    output?.append(0x7D)
                    return true
                }
                while true {
                    skipWhitespace()
                    guard let keyToken = scanStringToken() else { return false }
                    output?.append(contentsOf: bytes[keyToken.range])
                    skipWhitespace()
                    guard consumeByte(0x3A) else { return false }
                    output?.append(0x3A)
                    guard scanValue(output: &output, depth: depth + 1) else { return false }
                    skipWhitespace()
                    if consumeByte(0x2C) {
                        output?.append(0x2C)
                        continue
                    }
                    if consumeByte(0x7D) {
                        output?.append(0x7D)
                        return true
                    }
                    return false
                }
            case 0x5B:  // '['
                guard depth < JSONSchemaSourceExtractor.maxDepth else { return false }
                index += 1
                output?.append(0x5B)
                skipWhitespace()
                if consumeByte(0x5D) {
                    output?.append(0x5D)
                    return true
                }
                while true {
                    guard scanValue(output: &output, depth: depth + 1) else { return false }
                    skipWhitespace()
                    if consumeByte(0x2C) {
                        output?.append(0x2C)
                        continue
                    }
                    if consumeByte(0x5D) {
                        output?.append(0x5D)
                        return true
                    }
                    return false
                }
            case 0x22:  // '"'
                guard let token = scanStringToken() else { return false }
                output?.append(contentsOf: bytes[token.range])
                return true
            case 0x74:  // 't'
                guard consumeLiteral(JSONSchemaSourceExtractor.trueLiteral) else { return false }
                output?.append(contentsOf: JSONSchemaSourceExtractor.trueLiteral)
                return true
            case 0x66:  // 'f'
                guard consumeLiteral(JSONSchemaSourceExtractor.falseLiteral) else { return false }
                output?.append(contentsOf: JSONSchemaSourceExtractor.falseLiteral)
                return true
            case 0x6E:  // 'n'
                guard consumeLiteral(JSONSchemaSourceExtractor.nullLiteral) else { return false }
                output?.append(contentsOf: JSONSchemaSourceExtractor.nullLiteral)
                return true
            case 0x2D, 0x30 ... 0x39:  // '-', '0'...'9'
                let start = index
                guard scanNumber() else { return false }
                output?.append(contentsOf: bytes[start ..< index])
                return true
            default:
                return false
            }
        }

        private mutating func consumeLiteral(_ literal: [UInt8]) -> Bool {
            guard endIndex - index >= literal.count else { return false }
            for offset in 0 ..< literal.count where bytes[index + offset] != literal[offset] {
                return false
            }
            index += literal.count
            return true
        }

        private mutating func scanStringToken() -> StringToken? {
            guard index < endIndex, bytes[index] == 0x22 else { return nil }
            let start = index
            index += 1
            var hasEscape = false

            while index < endIndex {
                let byte = bytes[index]
                if byte == 0x22 {
                    index += 1
                    return StringToken(range: start ..< index, hasEscape: hasEscape)
                }
                if byte < 0x20 {
                    return nil
                }
                if byte == 0x5C {
                    hasEscape = true
                    index += 1
                    guard index < endIndex else { return nil }
                    switch bytes[index] {
                    case 0x22, 0x5C, 0x2F, 0x62, 0x66, 0x6E, 0x72, 0x74:
                        index += 1
                    case 0x75:
                        guard endIndex - index > 4 else { return nil }
                        for offset in 1 ... 4 where !Self.isHexDigit(bytes[index + offset]) {
                            return nil
                        }
                        index += 5
                    default:
                        return nil
                    }
                } else {
                    index += 1
                }
            }
            return nil
        }

        private mutating func scanNumber() -> Bool {
            if index < endIndex, bytes[index] == 0x2D {
                index += 1
            }
            guard index < endIndex else { return false }
            if bytes[index] == 0x30 {
                index += 1
            } else if bytes[index] >= 0x31, bytes[index] <= 0x39 {
                index += 1
                while index < endIndex, Self.isDigit(bytes[index]) {
                    index += 1
                }
            } else {
                return false
            }

            if index < endIndex, bytes[index] == 0x2E {
                index += 1
                guard index < endIndex, Self.isDigit(bytes[index]) else { return false }
                index += 1
                while index < endIndex, Self.isDigit(bytes[index]) {
                    index += 1
                }
            }

            if index < endIndex, bytes[index] == 0x65 || bytes[index] == 0x45 {
                index += 1
                if index < endIndex, bytes[index] == 0x2B || bytes[index] == 0x2D {
                    index += 1
                }
                guard index < endIndex, Self.isDigit(bytes[index]) else { return false }
                index += 1
                while index < endIndex, Self.isDigit(bytes[index]) {
                    index += 1
                }
            }
            return true
        }

        private func keyMatches(_ token: StringToken, target: String) -> Bool {
            if !token.hasEscape {
                let contentRange = (token.range.lowerBound + 1) ..< (token.range.upperBound - 1)
                return bytes[contentRange].elementsEqual(target.utf8)
            }
            guard
                let decoded = try? JSONDecoder().decode(
                    String.self, from: Data(bytes[token.range]))
            else {
                return false
            }
            return decoded == target
        }

        private static func isDigit(_ byte: UInt8) -> Bool {
            byte >= 0x30 && byte <= 0x39
        }

        private static func isHexDigit(_ byte: UInt8) -> Bool {
            (byte >= 0x30 && byte <= 0x39)
                || (byte >= 0x41 && byte <= 0x46)
                || (byte >= 0x61 && byte <= 0x66)
        }
    }
}
