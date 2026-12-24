// Copyright © 2026 Apple Inc.
//
// Direct C-API tests for `xg_compile_json_schema_with_whitespace`.

import Foundation
import MLXCXGrammar
import Testing

@Suite
struct WhitespaceTests {

    /// After `{`, the default grammar admits a newline; with
    /// `any_whitespace` off it admits only the opening quote of a key.
    @Test(arguments: [(Int32(1), true), (Int32(0), false)])
    func testNewlineAfterOpenBrace(anyWhitespace: Int32, acceptsNewline: Bool) throws {
        let fixture = try Self.loadGemmaFixture()
        let vocabSize = fixture.vocabSize
        let eosId = fixture.eosTokenId
        let openBraceTokenId = 2
        let newlineTokenId = 3
        let quoteTokenId = 4
        #expect(![openBraceTokenId, newlineTokenId, quoteTokenId].contains(eosId))

        var vocabStrings = Array(repeating: "<|tok|>", count: vocabSize)
        vocabStrings[eosId] = fixture.eosTokenString
        vocabStrings[openBraceTokenId] = "{"
        vocabStrings[newlineTokenId] = "\n"
        vocabStrings[quoteTokenId] = "\""

        let cStrings = vocabStrings.map { $0.utf8CString }
        var vocabPtrs: [UnsafePointer<CChar>?] = cStrings.map { arr in
            arr.withUnsafeBufferPointer { buf in buf.baseAddress }
        }
        var info: OpaquePointer?
        let stopTokens: [Int32] = [Int32(eosId)]
        let tokenizerStatus: XGStatus = vocabPtrs.withUnsafeMutableBufferPointer { vocabBuf in
            stopTokens.withUnsafeBufferPointer { stopBuf in
                xg_tokenizer_info_new(
                    vocabBuf.baseAddress, vocabBuf.count, XG_VOCAB_TYPE_RAW,
                    stopBuf.baseAddress, stopBuf.count, &info)
            }
        }
        #expect(tokenizerStatus == XG_OK)
        defer { xg_tokenizer_info_free(info) }

        var compiler: OpaquePointer?
        #expect(xg_grammar_compiler_new(info, &compiler) == XG_OK)
        defer { xg_grammar_compiler_free(compiler) }

        let schema =
            #"{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}"#
        var compiled: OpaquePointer?
        let compileStatus = schema.withCString { schemaPtr in
            xg_compile_json_schema_with_whitespace(compiler, schemaPtr, anyWhitespace, &compiled)
        }
        #expect(
            compileStatus == XG_OK,
            "xg_compile_json_schema_with_whitespace returned \(compileStatus); last error: \(xg_last_error_message().map { String(cString: $0) } ?? "<nil>")"
        )
        defer { xg_compiled_grammar_free(compiled) }

        var matcher: OpaquePointer?
        #expect(xg_matcher_new(compiled, &matcher) == XG_OK)
        defer { xg_matcher_free(matcher) }

        #expect(xg_matcher_accept_token(matcher, Int32(openBraceTokenId)) == XG_OK)
        let newlineStatus = xg_matcher_accept_token(matcher, Int32(newlineTokenId))
        if acceptsNewline {
            #expect(newlineStatus == XG_OK, "a newline after `{` must be accepted by default")
        } else {
            #expect(newlineStatus == XG_ERR_INVALID_ARG, "a newline after `{` must be refused")
            #expect(xg_matcher_accept_token(matcher, Int32(quoteTokenId)) == XG_OK)
        }
        _ = cStrings.count
    }

    @Test(arguments: [
        ("json_object", #"{"additionalProperties":true,"type":"object"}"#),
        (
            "json_schema",
            #"{"type":"object","properties":{"name":{"type":"string"},"items":{"type":"array","items":{"type":"integer"}},"nested":{"type":"object","properties":{"flag":{"type":"boolean"}},"required":["flag"],"additionalProperties":false}},"required":["name","items","nested"],"additionalProperties":false}"#
        ),
    ])
    func testBoundedWhitespaceAcceptsMultilineFormatsAndRejectsOverLimit(
        label: String, schema: String
    ) throws {
        let fixture = try Self.loadGemmaFixture()
        let vocab = Self.makeASCIIVocab(fixture: fixture)
        let info = try Self.makeTokenizerInfo(vocab: vocab, eosId: Int32(fixture.eosTokenId))
        defer { xg_tokenizer_info_free(info) }

        var compiler: OpaquePointer?
        #expect(xg_grammar_compiler_new(info, &compiler) == XG_OK)
        defer { xg_grammar_compiler_free(compiler) }

        var compiled: OpaquePointer?
        let status = schema.withCString { schemaPtr in
            xg_compile_json_schema_with_options(compiler, schemaPtr, 1, 32, &compiled)
        }
        #expect(
            status == XG_OK,
            "\(label): xg_compile_json_schema_with_options failed (\(status)): \(Self.lastError())"
        )
        defer { xg_compiled_grammar_free(compiled) }

        let twoSpace = """
            {
              "name": "ok",
              "items": [
                1,
                2
              ],
              "nested": {
                "flag": true
              }
            }
            """
        let fourSpaceDeep =
            label == "json_object"
            ? """
            {
                "name": "ok",
                "items": [
                    1,
                    2
                ],
                "nested": {
                    "l2": {
                        "l3": {
                            "l4": {
                                "flag": true
                            }
                        }
                    }
                }
            }
            """
            : """
            {
                "name": "ok",
                "items": [
                    1,
                    2
                ],
                "nested": {
                    "flag": true
                }
            }
            """
        let tabs = "{\n\t\"name\"\t:\t\"ok\",\n\t\"items\":\n\t[\n\t\t1,\n\t\t2\n\t],\n\t\"nested\":\n\t{\n\t\t\"flag\":\ttrue\n\t}\n}"

        for (caseName, json) in [
            ("2-space", twoSpace),
            ("4-space", fourSpaceDeep),
            ("tabs", tabs),
        ] {
            var matcher: OpaquePointer?
            #expect(xg_matcher_new(compiled, &matcher) == XG_OK)
            defer { xg_matcher_free(matcher) }
            try Self.expectAccepts(json, matcher: matcher, label: "\(label)/\(caseName)")
            #expect(
                xg_matcher_accept_token(matcher, Int32(fixture.eosTokenId)) == XG_OK,
                "\(label)/\(caseName): EOS must be accepted after complete JSON"
            )
        }

        // Verify the exact FSM cap: 32 consecutive whitespace chars accepted, 33rd rejected.
        var capMatcher: OpaquePointer?
        #expect(xg_matcher_new(compiled, &capMatcher) == XG_OK)
        defer { xg_matcher_free(capMatcher) }
        #expect(xg_matcher_accept_token(capMatcher, Int32(Character("{").asciiValue!)) == XG_OK)
        let wsPrefix = "\n" + String(repeating: " ", count: 31)
        #expect(wsPrefix.utf8.count == 32)
        try Self.expectAccepts(wsPrefix, matcher: capMatcher, label: "\(label)/32-ws")
        #expect(
            xg_matcher_accept_token(capMatcher, Int32(Character(" ").asciiValue!))
                == XG_ERR_INVALID_ARG,
            "\(label): 33rd consecutive whitespace char must be rejected"
        )
        #expect(
            xg_matcher_accept_token(capMatcher, Int32(Character("\"").asciiValue!)) == XG_OK,
            "\(label): key quote after 32 whitespace chars must still be accepted"
        )
    }

    @Test
    func testBoundedOptionsDisabledWhitespaceAndUnboundedFallback() throws {
        let fixture = try Self.loadGemmaFixture()
        let vocab = Self.makeASCIIVocab(fixture: fixture)
        let info = try Self.makeTokenizerInfo(vocab: vocab, eosId: Int32(fixture.eosTokenId))
        defer { xg_tokenizer_info_free(info) }

        let schema = #"{"additionalProperties":true,"type":"object"}"#

        // any_whitespace=0 must still reject newline after `{`.
        var strictCompiler: OpaquePointer?
        #expect(xg_grammar_compiler_new(info, &strictCompiler) == XG_OK)
        defer { xg_grammar_compiler_free(strictCompiler) }
        var strictCompiled: OpaquePointer?
        #expect(
            schema.withCString {
                xg_compile_json_schema_with_options(strictCompiler, $0, 0, 32, &strictCompiled)
            } == XG_OK
        )
        defer { xg_compiled_grammar_free(strictCompiled) }
        var strictMatcher: OpaquePointer?
        #expect(xg_matcher_new(strictCompiled, &strictMatcher) == XG_OK)
        defer { xg_matcher_free(strictMatcher) }
        #expect(xg_matcher_accept_token(strictMatcher, Int32(Character("{").asciiValue!)) == XG_OK)
        #expect(
            xg_matcher_accept_token(strictMatcher, Int32(Character("\n").asciiValue!))
                == XG_ERR_INVALID_ARG
        )

        // max_whitespace_cnt <= 0 must map to std::nullopt (unbounded), accepting 40 spaces.
        var unboundedCompiler: OpaquePointer?
        #expect(xg_grammar_compiler_new(info, &unboundedCompiler) == XG_OK)
        defer { xg_grammar_compiler_free(unboundedCompiler) }
        var unboundedCompiled: OpaquePointer?
        #expect(
            schema.withCString {
                xg_compile_json_schema_with_options(unboundedCompiler, $0, 1, 0, &unboundedCompiled)
            } == XG_OK
        )
        defer { xg_compiled_grammar_free(unboundedCompiled) }
        var unboundedMatcher: OpaquePointer?
        #expect(xg_matcher_new(unboundedCompiled, &unboundedMatcher) == XG_OK)
        defer { xg_matcher_free(unboundedMatcher) }
        try Self.expectAccepts(
            "{" + String(repeating: " ", count: 40) + "\"a\":1}",
            matcher: unboundedMatcher,
            label: "unbounded-40-spaces"
        )
    }

    @Test
    func testCompileLatencyComparison() throws {
        let fixture = try Self.loadGemmaFixture()
        let vocab = Self.makeASCIIVocab(fixture: fixture)
        let info = try Self.makeTokenizerInfo(vocab: vocab, eosId: Int32(fixture.eosTokenId))
        defer { xg_tokenizer_info_free(info) }

        let schemas: [(String, String)] = [
            ("json_object", #"{"additionalProperties":true,"type":"object"}"#),
            (
                "strict_schema",
                #"{"type":"object","properties":{"name":{"type":"string"},"items":{"type":"array","items":{"type":"integer"}},"nested":{"type":"object","properties":{"flag":{"type":"boolean"}},"required":["flag"],"additionalProperties":false}},"required":["name","items","nested"],"additionalProperties":false}"#
            ),
        ]
        let clock = ContinuousClock()
        for (schemaLabel, schema) in schemas {
            for limit: Int32 in [16, 32, 0] {
                var samplesMs: [Double] = []
                for _ in 0 ..< 3 {
                    var compiler: OpaquePointer?
                    #expect(xg_grammar_compiler_new(info, &compiler) == XG_OK)
                    var compiled: OpaquePointer?
                    let start = clock.now
                    let status = schema.withCString { schemaPtr in
                        xg_compile_json_schema_with_options(
                            compiler, schemaPtr, 1, limit, &compiled)
                    }
                    let elapsed = start.duration(to: clock.now)
                    #expect(status == XG_OK, "\(Self.lastError())")
                    xg_compiled_grammar_free(compiled)
                    xg_grammar_compiler_free(compiler)
                    let ms =
                        Double(elapsed.components.seconds) * 1000.0
                        + Double(elapsed.components.attoseconds) / 1e15
                    samplesMs.append(ms)
                }
                let avgMs = samplesMs.reduce(0, +) / Double(samplesMs.count)
                let label = limit == 0 ? "unbounded" : "\(limit)"
                print(
                    "COMPILE_LATENCY schema=\(schemaLabel) max_ws=\(label) "
                        + "samples_ms=\(samplesMs.map { String(format: "%.2f", $0) }) "
                        + "avg_ms=\(String(format: "%.2f", avgMs))"
                )
            }
        }
    }

    // MARK: - Helpers

    private static func makeASCIIVocab(fixture: GemmaFixture) -> [String] {
        var vocab = Array(repeating: "<|tok|>", count: fixture.vocabSize)
        for byte in 1 ... 127 {
            if byte == fixture.eosTokenId { continue }
            vocab[byte] = String(UnicodeScalar(byte)!)
        }
        vocab[fixture.eosTokenId] = fixture.eosTokenString
        return vocab
    }

    private static func makeTokenizerInfo(vocab: [String], eosId: Int32) throws -> OpaquePointer? {
        var offsets: [Int] = []
        offsets.reserveCapacity(vocab.count)
        var bytes: [CChar] = []
        for entry in vocab {
            offsets.append(bytes.count)
            for codeUnit in entry.utf8 {
                bytes.append(CChar(bitPattern: codeUnit))
            }
            bytes.append(0)
        }

        var info: OpaquePointer?
        let stopTokens: [Int32] = [eosId]
        let status: XGStatus = bytes.withUnsafeBufferPointer { bytesBuf in
            var vocabPtrs: [UnsafePointer<CChar>?] = []
            vocabPtrs.reserveCapacity(offsets.count)
            if let base = bytesBuf.baseAddress {
                for off in offsets {
                    vocabPtrs.append(base.advanced(by: off))
                }
            }
            return vocabPtrs.withUnsafeBufferPointer { vocabBuf in
                stopTokens.withUnsafeBufferPointer { stopBuf in
                    xg_tokenizer_info_new(
                        vocabBuf.baseAddress, vocabBuf.count, XG_VOCAB_TYPE_RAW,
                        stopBuf.baseAddress, stopBuf.count, &info)
                }
            }
        }
        #expect(status == XG_OK, "\(Self.lastError())")
        return info
    }

    private static func expectAccepts(
        _ text: String,
        matcher: OpaquePointer?,
        label: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        for (idx, byte) in text.utf8.enumerated() {
            let status = xg_matcher_accept_token(matcher, Int32(byte))
            #expect(
                status == XG_OK,
                "\(label): rejected byte \(byte) at index \(idx): \(Self.lastError())",
                sourceLocation: sourceLocation
            )
        }
    }

    private static func lastError() -> String {
        xg_last_error_message().map { String(cString: $0) } ?? "<nil>"
    }

    // MARK: - Fixture loading

    private struct GemmaFixture {
        let vocabSize: Int
        let eosTokenId: Int
        let eosTokenString: String
    }

    private static func loadGemmaFixture() throws -> GemmaFixture {
        let url = Self.goldensDirectory.appendingPathComponent("tokenizer_gemma3.json")
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
            let vocabSize = json["vocabSize"] as? Int,
            let eosTokenId = json["eosTokenId"] as? Int,
            let eosTokenString = json["eosTokenString"] as? String
        else {
            throw FixtureError.malformed("tokenizer_gemma3.json")
        }
        return GemmaFixture(
            vocabSize: vocabSize, eosTokenId: eosTokenId, eosTokenString: eosTokenString)
    }

    private static let goldensDirectory: URL = {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures", isDirectory: true)
            .appendingPathComponent("goldens", isDirectory: true)
    }()

    private enum FixtureError: Error {
        case malformed(String)
    }
}
