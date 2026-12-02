import Foundation
import Hub
import Tokenizers

/// Offline, `Sendable` Whisper tokenizer.
///
/// Fixes three upstream `mlx-audio-swift` defects:
/// 1. Loads directly from `tokenizer.json` even when `tokenizer_config.json` is absent (no Hub network call).
/// 2. Parses `added_tokens` from BOTH `tokenizer.json` and `tokenizer_config.json` so language tokens
///    (e.g. `<|pl|>`) and special tokens are always populated.
/// 3. Resolves `noTimestampsId`, `noSpeechId`, and `timestampBeginId` (`<|0.00|>`) by exact token name
///    first, and fixes the fallback offset for `vocabSize == 51866` (Whisper large-v3 / turbo).
public final class WhisperTokenizer: Sendable {
    let inner: any Tokenizer
    public let isMultilingual: Bool

    public let startOfTranscriptId: Int
    public let endOfTextId: Int
    public let noTimestampsId: Int
    public let noSpeechId: Int?
    public let prevSotId: Int?
    public let startOfLmId: Int?
    public let transcribeId: Int?
    public let translateId: Int?
    public let timestampBeginId: Int

    public let languageToId: [String: Int]
    public let idToLanguage: [Int: String]
    public let specialTokenIds: Set<Int>

    public init(
        modelDirectory: URL,
        baseConfig: WhisperConfig,
        generationConfig: WhisperGenerationConfig?
    ) throws {
        let tokenizerJSONURL = modelDirectory.appendingPathComponent("tokenizer.json")
        guard FileManager.default.fileExists(atPath: tokenizerJSONURL.path) else {
            throw WhisperError.missingTokenizer(modelDirectory)
        }

        let tokenizerDataBytes = try Data(contentsOf: tokenizerJSONURL)
        let tokenizerData = try JSONDecoder().decode(Config.self, from: tokenizerDataBytes)

        let tokenizerConfigURL = modelDirectory.appendingPathComponent("tokenizer_config.json")
        let tokenizerConfig: Config
        if FileManager.default.fileExists(atPath: tokenizerConfigURL.path),
            let cfgBytes = try? Data(contentsOf: tokenizerConfigURL),
            let decoded = try? JSONDecoder().decode(Config.self, from: cfgBytes)
        {
            tokenizerConfig = decoded
        } else {
            // Synthetic WhisperTokenizer config for tokenizer.json-only bundles
            // (e.g. LibraxisAI/whisper-large-v3-turbo-mlx-q8 / q4).
            tokenizerConfig = Config([
                "tokenizer_class": Config("WhisperTokenizer"),
                "bos_token": Config("<|endoftext|>"),
                "eos_token": Config("<|endoftext|>"),
                "unk_token": Config("<|endoftext|>"),
            ])
        }

        self.inner = try AutoTokenizer.from(
            tokenizerConfig: tokenizerConfig,
            tokenizerData: tokenizerData,
            strict: true
        )

        // Merge added tokens from tokenizer.json (`added_tokens`) and tokenizer_config.json (`added_tokens_decoder`).
        var addedTokens = Self.loadAddedTokensFromTokenizerJSON(data: tokenizerDataBytes)
        let configAdded = Self.loadAddedTokensDecoder(modelDirectory: modelDirectory)
        for (id, content) in configAdded where addedTokens[id] == nil {
            addedTokens[id] = content
        }

        if let id = generationConfig?.decoderStartTokenId {
            self.startOfTranscriptId = id
        } else if let id = Self.tokenId(in: addedTokens, name: "<|startoftranscript|>") {
            self.startOfTranscriptId = id
        } else {
            self.startOfTranscriptId = baseConfig.decoderStartTokenId
        }

        if let id = generationConfig?.eosTokenId {
            self.endOfTextId = id
        } else if let id = Self.tokenId(in: addedTokens, name: "<|endoftext|>") {
            self.endOfTextId = id
        } else {
            self.endOfTextId = baseConfig.eosTokenId
        }

        let defaultNoTimestampsOffset: Int
        switch baseConfig.vocabSize {
        case 51866...: defaultNoTimestampsOffset = 106  // large-v3 / turbo (100 languages -> 50364)
        case 51865: defaultNoTimestampsOffset = 105  // multilingual v1/v2 (99 languages -> 50363)
        default: defaultNoTimestampsOffset = 104  // English-only (.en -> 50362)
        }

        if let id = generationConfig?.noTimestampsTokenId {
            self.noTimestampsId = id
        } else if let id = Self.tokenId(in: addedTokens, name: "<|notimestamps|>") {
            self.noTimestampsId = id
        } else {
            self.noTimestampsId = self.startOfTranscriptId + defaultNoTimestampsOffset
        }

        self.noSpeechId =
            Self.tokenId(in: addedTokens, name: "<|nospeech|>")
            ?? (self.noTimestampsId - 1)
        self.prevSotId =
            generationConfig?.prevSotTokenId
            ?? Self.tokenId(in: addedTokens, name: "<|startofprev|>")
        self.startOfLmId = Self.tokenId(in: addedTokens, name: "<|startoflm|>")

        self.transcribeId =
            generationConfig?.taskToId?["transcribe"]
            ?? Self.tokenId(in: addedTokens, name: "<|transcribe|>")
        self.translateId =
            generationConfig?.taskToId?["translate"]
            ?? Self.tokenId(in: addedTokens, name: "<|translate|>")

        // Resolve `<|0.00|>` explicitly first; fall back to `noTimestampsId + 1`.
        self.timestampBeginId =
            Self.tokenId(in: addedTokens, name: "<|0.00|>")
            ?? (self.noTimestampsId + 1)

        var langMap: [String: Int] = [:]
        if let supplied = generationConfig?.langToId {
            for (key, id) in supplied {
                langMap[Self.normalizeLanguageKey(key)] = id
            }
        }
        for (id, name) in addedTokens {
            guard let code = Self.extractLanguageCode(name) else { continue }
            langMap[code] = id
        }
        self.languageToId = langMap

        var reverseLang: [Int: String] = [:]
        reverseLang.reserveCapacity(langMap.count)
        for (code, id) in langMap {
            reverseLang[id] = code
        }
        self.idToLanguage = reverseLang

        if let flag = generationConfig?.isMultilingual {
            self.isMultilingual = flag
        } else {
            self.isMultilingual = !langMap.isEmpty
        }

        var allSpecials = Set<Int>(addedTokens.keys)
        allSpecials.insert(startOfTranscriptId)
        allSpecials.insert(endOfTextId)
        allSpecials.insert(noTimestampsId)
        if let id = noSpeechId { allSpecials.insert(id) }
        if let id = prevSotId { allSpecials.insert(id) }
        if let id = startOfLmId { allSpecials.insert(id) }
        if let id = transcribeId { allSpecials.insert(id) }
        if let id = translateId { allSpecials.insert(id) }
        for id in langMap.values { allSpecials.insert(id) }
        self.specialTokenIds = allSpecials
    }

    /// Encode free text (e.g. `initialPrompt`) without special tokens.
    public func encodePromptText(_ text: String) -> [Int] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        return inner.encode(text: " " + trimmed, addSpecialTokens: false)
    }

    /// Build the decoder prompt prefix for a transcription window.
    /// `resolvedLanguageId` should be resolved upfront (either from caller or auto-detection).
    public func buildPromptTokens(
        resolvedLanguageId: Int?,
        task: WhisperTask = .transcribe,
        withTimestamps: Bool = true,
        initialPromptTokens: [Int] = [],
        maxPromptPrefix: Int = 223
    ) -> [Int] {
        var tokens: [Int] = []

        if let prevId = prevSotId, !initialPromptTokens.isEmpty {
            let suffix = initialPromptTokens.suffix(max(0, maxPromptPrefix))
            if !suffix.isEmpty {
                tokens.append(prevId)
                tokens.append(contentsOf: suffix)
            }
        }

        tokens.append(startOfTranscriptId)
        if isMultilingual {
            if let langId = resolvedLanguageId {
                tokens.append(langId)
            }
            switch task {
            case .translate:
                if let id = translateId { tokens.append(id) }
            case .transcribe:
                if let id = transcribeId { tokens.append(id) }
            }
        }
        if !withTimestamps {
            tokens.append(noTimestampsId)
        }
        return tokens
    }

    /// Resolve an ISO language code ("pl", "en") or full name ("Polish", "English") to its token ID.
    public func resolveLanguage(_ language: String?) -> Int? {
        guard let raw = language?.trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else { return nil }
        let normalized = Self.normalizeLanguageKey(raw)
        if let direct = languageToId[normalized] {
            return direct
        }
        if let mapped = Self.fullNameToCode[normalized],
            let id = languageToId[mapped]
        {
            return id
        }
        return nil
    }

    /// Default Whisper non-speech special token suppress list when `generation_config.json` is absent.
    /// Suppresses control tokens (`<|startoftranscript|> ..< <|0.00|>`, including `<|nospeech|>`,
    /// language tokens, task tokens, and `<|notimestamps|>`) without suppressing `<|endoftext|>`.
    public var defaultSuppressTokens: [Int] {
        var ids = Array(startOfTranscriptId ..< timestampBeginId)
        ids.removeAll { $0 == endOfTextId }
        return ids
    }

    /// Default step-0 suppress tokens when `generation_config.json` is absent:
    /// space token (`220` = `Ġ`) and `<|endoftext|>`.
    public var defaultBeginSuppressTokens: [Int] {
        [220, endOfTextId]
    }

    /// Decode token IDs to text, stripping every Whisper special / timestamp token.
    public func decode(tokens: [Int]) -> String {
        let filtered = tokens.filter { id in
            id >= 0 && id < timestampBeginId && !specialTokenIds.contains(id)
        }
        guard !filtered.isEmpty else { return "" }
        return inner.decode(tokens: filtered, skipSpecialTokens: true)
    }

    // MARK: - Added Token Loaders

    static func loadAddedTokensFromTokenizerJSON(data: Data) -> [Int: String] {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let added = json["added_tokens"] as? [[String: Any]]
        else {
            return [:]
        }
        var result: [Int: String] = [:]
        result.reserveCapacity(added.count)
        for entry in added {
            guard let id = entry["id"] as? Int,
                let content = entry["content"] as? String
            else { continue }
            result[id] = content
        }
        return result
    }

    private static func loadAddedTokensDecoder(modelDirectory: URL) -> [Int: String] {
        let configURL = modelDirectory.appendingPathComponent("tokenizer_config.json")
        guard let data = try? Data(contentsOf: configURL),
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let added = json["added_tokens_decoder"] as? [String: Any]
        else {
            return [:]
        }
        var result: [Int: String] = [:]
        for (idString, entry) in added {
            guard let id = Int(idString) else { continue }
            if let dict = entry as? [String: Any], let content = dict["content"] as? String {
                result[id] = content
            } else if let str = entry as? String {
                result[id] = str
            }
        }
        return result
    }

    private static func tokenId(in added: [Int: String], name: String) -> Int? {
        for (id, content) in added where content == name { return id }
        return nil
    }

    private static func extractLanguageCode(_ token: String) -> String? {
        guard token.hasPrefix("<|"), token.hasSuffix("|>") else { return nil }
        let body = token.dropFirst(2).dropLast(2)
        guard !body.isEmpty, body.count <= 3 else { return nil }
        for scalar in body.unicodeScalars where !(scalar.value >= 97 && scalar.value <= 122) {
            return nil
        }
        return String(body)
    }

    private static func normalizeLanguageKey(_ key: String) -> String {
        var k = key.lowercased()
        if k.hasPrefix("<|"), k.hasSuffix("|>") {
            k = String(k.dropFirst(2).dropLast(2))
        }
        return k
    }

    private static let fullNameToCode: [String: String] = [
        "english": "en", "chinese": "zh", "mandarin": "zh", "cantonese": "yue",
        "japanese": "ja", "korean": "ko", "french": "fr", "german": "de",
        "spanish": "es", "italian": "it", "portuguese": "pt", "russian": "ru",
        "polish": "pl", "turkish": "tr", "dutch": "nl", "arabic": "ar",
        "hindi": "hi", "indonesian": "id", "vietnamese": "vi", "thai": "th",
        "ukrainian": "uk", "swedish": "sv", "czech": "cs", "romanian": "ro",
        "hungarian": "hu", "danish": "da", "finnish": "fi", "norwegian": "no",
        "hebrew": "he", "greek": "el", "tagalog": "tl", "filipino": "tl",
        "malay": "ms", "tamil": "ta", "telugu": "te", "bengali": "bn",
        "urdu": "ur",
    ]
}
