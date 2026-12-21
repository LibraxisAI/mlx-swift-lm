// Copyright © 2026 Eigen Labs Inc.

import CryptoKit
import Foundation
import Hummingbird
import MLX
import MLXLMCommon
import MLXWhisper

public enum MLXServer {
    public static func run(configuration: MLXServerConfiguration) async throws {
        let memoryGuardConfig = MLXServerMemoryGuard.applyAllocatorLimits()
        let wiredMemoryTicket = await MLXServerMemoryGuard.startWiredMemoryTicket(
            config: memoryGuardConfig
        )
        let loopbackPrefixCache = prefixCacheAllowed(
            host: configuration.host, apiKeyConfigured: configuration.apiKey != nil)
        let containerPrefixCacheBytes =
            configuration.kvCacheMB.map { max(1, $0) * (1 << 20) / 2 }
            ?? MLXModelContainerEngine.defaultPromptCacheMaxBytes

        let chatTemplateOverride: String?
        if let chatTemplatePath = configuration.chatTemplatePath {
            let loadedTemplate = try loadChatTemplateOverride(path: chatTemplatePath)
            chatTemplateOverride = loadedTemplate.template
            let msg =
                "mlx-server: chat_template_override path=\(loadedTemplate.resolvedPath) sha256=\(loadedTemplate.sha256Prefix)\n"
            FileHandle.standardError.write(Data(msg.utf8))
        } else {
            chatTemplateOverride = nil
        }

        let containerEngine: MLXModelContainerEngine?
        if let primaryModel = configuration.model {
            let primaryModelConfiguration = modelConfiguration(
                for: primaryModel,
                revision: configuration.revision
            )
            let loaded = try await MLXServerModelLoader.load(
                configuration: primaryModelConfiguration,
                toolCallParser: configuration.toolCallParser,
                modelType: configuration.modelType,
                preferCBv2Text: configuration.batchV2,
                chatTemplateOverride: chatTemplateOverride
            )
            containerEngine = MLXModelContainerEngine(
                modelID: configuration.servedModelName ?? advertisedModelID(for: primaryModel),
                model: loaded.model,
                modelType: configuration.modelType,
                supportsVision: loaded.supportsVision,
                modelDirectory: loaded.modelDirectory,
                enablePrefixCache: loopbackPrefixCache,
                promptCacheMaxBytes: containerPrefixCacheBytes
            )
        } else {
            containerEngine = nil
            FileHandle.standardError.write(
                Data("mlx-server: whisper-only mode (no primary LLM loaded).\n".utf8))
        }

        let embeddingEngine: MLXEmbedderContainerEngine?
        if let embeddingModelID = configuration.embeddingModel {
            let embeddingModel = try await MLXServerEmbedderLoader.load(
                configuration: modelConfiguration(for: embeddingModelID)
            )
            embeddingEngine = MLXEmbedderContainerEngine(
                modelID: advertisedModelID(for: embeddingModelID),
                model: embeddingModel
            )
        } else {
            embeddingEngine = nil
        }

        let metrics = ServerMetrics()
        let batchEngine: MLXCBv2ServerEngine?
        if configuration.batchV2, let containerEngine {
            let batch = try await MLXCBv2ServerEngine(
                fallback: containerEngine,
                maxConcurrency: configuration.maxConcurrency,
                kvCacheMB: configuration.kvCacheMB,
                enablePrefixCache: loopbackPrefixCache,
                mtpMode: configuration.mtpMode,
                mtpMaxDraft: configuration.mtpMaxDraft,
                qwen4BatchedQSA: configuration.qwen4BatchedQSA,
                metrics: metrics)
            batchEngine = batch
            if !batch.usesBatching {
                let message =
                    "mlx-server: --batch-v2 is unavailable for this model. Using container serving.\n"
                FileHandle.standardError.write(Data(message.utf8))
            }
        } else {
            batchEngine = nil
        }
        if containerEngine != nil,
            (batchEngine == nil || batchEngine?.usesBatching == false) && loopbackPrefixCache
        {
            let msg =
                "mlx-server: container prefix cache active (maxMB=\(containerPrefixCacheBytes / (1 << 20)), maxEntries=\(MLXModelContainerEngine.defaultPromptCacheMaxSize)).\n"
            FileHandle.standardError.write(Data(msg.utf8))
        }
        let engine: (any MLXServerEngine)? =
            batchEngine.map { $0 as any MLXServerEngine } ?? containerEngine

        let sortformer = try configuration.sortformerModelDirectory.map { directory in
            guard
                configuration.whisperModel?.trimmingCharacters(in: .whitespacesAndNewlines)
                    .isEmpty == false
            else {
                throw MLXServerCLIError.sortformerRequiresWhisper
            }
            guard !directory.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw MLXServerCLIError.missingValue("--sortformer-model-dir")
            }
            return try MLXSortformerDiarizer(
                directory: URL(fileURLWithPath: directory, isDirectory: true),
                sampleRate: WhisperAudioConfig.sampleRate)
        }
        let whisperEngine: MLXWhisperContainerEngine?
        if let whisperModelID = configuration.whisperModel {
            let whisperModel = try await MLXServerWhisperLoader.load(
                configuration: modelConfiguration(for: whisperModelID)
            )
            let whisperAdvertisedID =
                configuration.model == nil
                ? (configuration.servedModelName ?? advertisedModelID(for: whisperModelID))
                : advertisedModelID(for: whisperModelID)
            whisperEngine = MLXWhisperContainerEngine(
                modelID: whisperAdvertisedID,
                engine: whisperModel,
                diarizer: sortformer
            )
        } else {
            whisperEngine = nil
        }

        let memoryGuard = MLXServerMemoryGuard(
            config: memoryGuardConfig,
            onWarn: { reason in
                let msg =
                    "mlx-server: memory_guard WARN (\(reason)) — clearing prefix & Metal buffer cache.\n"
                FileHandle.standardError.write(Data(msg.utf8))
                containerEngine?.clearPromptCache()
                if let released = batchEngine?.clearPromptCache(reason: "memory_guard_warn") {
                    let purged =
                        "mlx-server: memory_guard purged CBv2 prefix caches "
                        + "releasedMB=\(released / (1 << 20)).\n"
                    FileHandle.standardError.write(Data(purged.utf8))
                }
                MLX.Memory.clearCache()
            }
        )
        memoryGuard.start()
        defer { memoryGuard.stop() }

        let service = MLXOpenAIService(
            engine: engine,
            embeddingEngine: embeddingEngine,
            whisperEngine: whisperEngine,
            metrics: metrics,
            defaultReasoningParser: configuration.reasoningParser,
            servedModelName: configuration.servedModelName,
            modelAliases: configuration.modelAliases,
            canonicalModelID: configuration.model.map(advertisedModelID)
        )
        let telemetryServedModel =
            configuration.servedModelName
            ?? configuration.model.map(advertisedModelID)
            ?? configuration.whisperModel.map(advertisedModelID)
            ?? "mlx-server"
        let telemetry = MLXServerTelemetrySampler(
            servedModel: telemetryServedModel,
            modelAliases: configuration.modelAliases,
            provider: service.telemetryProvider,
            memoryGuard: memoryGuard,
            stallThresholdSeconds: MLXServerTelemetrySampler.stallThresholdSeconds()
        )
        let app = MLXServerApplication.buildApplication(
            service: service,
            host: configuration.host,
            port: configuration.port,
            engineCapabilities: batchEngine?.engineCapabilities,
            telemetry: telemetry,
            apiKey: configuration.apiKey
        )

        do {
            try await app.runService()
        } catch {
            await batchEngine?.shutdown()
            if let wiredMemoryTicket {
                _ = await wiredMemoryTicket.end()
            }
            throw error
        }
        await batchEngine?.shutdown()
        if let wiredMemoryTicket {
            _ = await wiredMemoryTicket.end()
        }
    }

    /// Prefix caches share KV across requests, so they stay off on hosts other
    /// callers can reach: allowed on loopback, the Tailscale tailnet
    /// (100.64.0.0/10, fd7a:115c:a1e0::/48), or behind `--api-key`.
    static func prefixCacheAllowed(host: String, apiKeyConfigured: Bool) -> Bool {
        if apiKeyConfigured { return true }
        let normalized = host.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
            .lowercased()
        if ["127.0.0.1", "::1", "localhost"].contains(normalized) { return true }
        let parts = normalized.split(separator: ".", omittingEmptySubsequences: false)
        if parts.count == 4 {
            let octets = parts.compactMap { UInt8($0) }
            return octets.count == 4 && octets[0] == 100 && (64 ... 127).contains(octets[1])
        }
        return normalized.hasPrefix("fd7a:115c:a1e0:")
    }

    static func loadChatTemplateOverride(
        path: String
    ) throws -> (template: String, resolvedPath: String, sha256Prefix: String) {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw MLXServerCLIError.invalidChatTemplate(path, "path must not be empty")
        }
        let expandedPath: String
        if trimmed == "~" {
            expandedPath = FileManager.default.homeDirectoryForCurrentUser.path
        } else if trimmed.hasPrefix("~/") {
            expandedPath =
                FileManager.default.homeDirectoryForCurrentUser
                .appending(path: String(trimmed.dropFirst(2)))
                .path
        } else {
            expandedPath = trimmed
        }
        let url = URL(fileURLWithPath: expandedPath).standardizedFileURL
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw MLXServerCLIError.invalidChatTemplate(url.path, "file not found")
        }
        guard !isDirectory.boolValue else {
            throw MLXServerCLIError.invalidChatTemplate(url.path, "path is a directory")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw MLXServerCLIError.invalidChatTemplate(
                url.path, "could not read file (\(error.localizedDescription))")
        }
        guard let template = String(data: data, encoding: .utf8) else {
            throw MLXServerCLIError.invalidChatTemplate(url.path, "file is not valid UTF-8")
        }
        guard !template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw MLXServerCLIError.invalidChatTemplate(url.path, "template file is empty")
        }
        let digest = SHA256.hash(data: data)
        let sha256Prefix = digest.prefix(8).map { String(format: "%02x", $0) }.joined()
        return (template, url.path, sha256Prefix)
    }

    static func modelConfiguration(for idOrPath: String, revision: String = "main")
        -> ModelConfiguration
    {
        let expandedPath: String
        if idOrPath == "~" {
            expandedPath = FileManager.default.homeDirectoryForCurrentUser.path
        } else if idOrPath.hasPrefix("~/") {
            expandedPath =
                FileManager.default.homeDirectoryForCurrentUser
                .appending(path: String(idOrPath.dropFirst(2)))
                .path
        } else {
            expandedPath = idOrPath
        }

        let url = URL(fileURLWithPath: expandedPath)
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: expandedPath, isDirectory: &isDirectory),
            isDirectory.boolValue
        {
            return .init(directory: url)
        }

        return .init(id: idOrPath, revision: revision)
    }

    /// Sanitizes local filesystem paths so `/v1/models` never leaks host directories.
    /// Recognizes Hugging Face hub snapshot layouts (`models--org--repo/snapshots/<rev>`)
    /// and restores `org/repo`; other local paths fall back to their final directory name.
    static func advertisedModelID(for idOrPath: String) -> String {
        let trimmed = idOrPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard
            trimmed.hasPrefix("/") || trimmed.hasPrefix("~/") || trimmed.hasPrefix("./")
                || trimmed.hasPrefix("../")
        else {
            return trimmed
        }
        let components = URL(fileURLWithPath: trimmed).standardized.pathComponents
        if let modelsComponent = components.last(where: { $0.hasPrefix("models--") }) {
            let repoPart = String(modelsComponent.dropFirst("models--".count))
            let segments = repoPart.components(separatedBy: "--").filter { !$0.isEmpty }
            if segments.count >= 2 {
                return segments.joined(separator: "/")
            }
            if let only = segments.first {
                return only
            }
        }
        let base = URL(fileURLWithPath: trimmed).standardized.lastPathComponent
        return base.isEmpty ? trimmed : base
    }
}
