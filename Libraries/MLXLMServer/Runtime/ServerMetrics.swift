// Copyright © 2026 Eigen Labs Inc.

import Foundation
import MLXLMCommon

public struct ServerMetricsSnapshot: Codable, Sendable, Equatable {
    public var requestsTotal: Int
    public var chatCompletionsTotal: Int
    public var responsesTotal: Int
    public var errorsTotal: Int
    public var promptTokensTotal: Int
    public var completionTokensTotal: Int
    public var uptimeSeconds: Double
    public var mtpRoundsTotal: Int?
    public var mtpDraftedTokensTotal: Int?
    public var mtpAcceptedTokensTotal: Int?
    public var mtpSelectedDepth: Int?
    public var mtpDecodeRowBucket: Int?
    public var prefixCacheHitsTotal: Int?
    public var prefixCacheMissesTotal: Int?
    public var prefixCacheSavedTokensTotal: Int?
    public var batchedQSACohortStepsTotal: Int?
    public var activeDecodeRows: Int?
    /// Soft reasoning window finishers; nil until the first one.
    public var reasoningFinisherTriggeredTotal: Int?
    public var engine: ServerEngineCapabilities?

    private enum CodingKeys: String, CodingKey {
        case requestsTotal = "requests_total"
        case chatCompletionsTotal = "chat_completions_total"
        case responsesTotal = "responses_total"
        case errorsTotal = "errors_total"
        case promptTokensTotal = "prompt_tokens_total"
        case completionTokensTotal = "completion_tokens_total"
        case uptimeSeconds = "uptime_seconds"
        case mtpRoundsTotal = "mtp_rounds_total"
        case mtpDraftedTokensTotal = "mtp_drafted_tokens_total"
        case mtpAcceptedTokensTotal = "mtp_accepted_tokens_total"
        case mtpSelectedDepth = "mtp_selected_depth"
        case mtpDecodeRowBucket = "mtp_decode_row_bucket"
        case prefixCacheHitsTotal = "prefix_cache_hits_total"
        case prefixCacheMissesTotal = "prefix_cache_misses_total"
        case prefixCacheSavedTokensTotal = "prefix_cache_saved_tokens_total"
        case batchedQSACohortStepsTotal = "batched_qsa_cohort_steps_total"
        case activeDecodeRows = "active_decode_rows"
        case reasoningFinisherTriggeredTotal = "reasoning_finisher_triggered_total"
        case engine
    }

    public init(
        requestsTotal: Int,
        chatCompletionsTotal: Int,
        responsesTotal: Int,
        errorsTotal: Int,
        promptTokensTotal: Int,
        completionTokensTotal: Int,
        uptimeSeconds: Double,
        mtpRoundsTotal: Int? = nil,
        mtpDraftedTokensTotal: Int? = nil,
        mtpAcceptedTokensTotal: Int? = nil,
        mtpSelectedDepth: Int? = nil,
        mtpDecodeRowBucket: Int? = nil,
        prefixCacheHitsTotal: Int? = nil,
        prefixCacheMissesTotal: Int? = nil,
        prefixCacheSavedTokensTotal: Int? = nil,
        batchedQSACohortStepsTotal: Int? = nil,
        activeDecodeRows: Int? = nil,
        engine: ServerEngineCapabilities? = nil,
        reasoningFinisherTriggeredTotal: Int? = nil
    ) {
        self.requestsTotal = requestsTotal
        self.chatCompletionsTotal = chatCompletionsTotal
        self.responsesTotal = responsesTotal
        self.errorsTotal = errorsTotal
        self.promptTokensTotal = promptTokensTotal
        self.completionTokensTotal = completionTokensTotal
        self.uptimeSeconds = uptimeSeconds
        self.mtpRoundsTotal = mtpRoundsTotal
        self.mtpDraftedTokensTotal = mtpDraftedTokensTotal
        self.mtpAcceptedTokensTotal = mtpAcceptedTokensTotal
        self.mtpSelectedDepth = mtpSelectedDepth
        self.mtpDecodeRowBucket = mtpDecodeRowBucket
        self.prefixCacheHitsTotal = prefixCacheHitsTotal
        self.prefixCacheMissesTotal = prefixCacheMissesTotal
        self.prefixCacheSavedTokensTotal = prefixCacheSavedTokensTotal
        self.batchedQSACohortStepsTotal = batchedQSACohortStepsTotal
        self.activeDecodeRows = activeDecodeRows
        self.engine = engine
        self.reasoningFinisherTriggeredTotal = reasoningFinisherTriggeredTotal
    }
}

public actor ServerMetrics {
    private enum RequestKind {
        case chat
        case response
        case other
    }

    private let startedAt: Date
    private var requestsTotal = 0
    private var chatCompletionsTotal = 0
    private var responsesTotal = 0
    private var errorsTotal = 0
    private var promptTokensTotal = 0
    private var completionTokensTotal = 0
    private var reasoningFinisherTriggeredTotal = 0
    private var runtimeTelemetryProvider: (@Sendable () -> CBv2RuntimeTelemetrySnapshot?)?
    private var recordedRuntimeTelemetry: CBv2RuntimeTelemetrySnapshot?
    private var engineCapabilities: ServerEngineCapabilities?

    public init(
        startedAt: Date = Date(),
        runtimeTelemetryProvider: (@Sendable () -> CBv2RuntimeTelemetrySnapshot?)? = nil,
        engineCapabilities: ServerEngineCapabilities? = nil
    ) {
        self.startedAt = startedAt
        self.runtimeTelemetryProvider = runtimeTelemetryProvider
        self.engineCapabilities = engineCapabilities
    }

    public func attachRuntimeTelemetry(
        capabilities: ServerEngineCapabilities? = nil,
        provider: (@Sendable () -> CBv2RuntimeTelemetrySnapshot?)?
    ) {
        runtimeTelemetryProvider = provider
        if let capabilities {
            engineCapabilities = capabilities
        }
    }

    public func recordRuntimeTelemetry(_ snapshot: CBv2RuntimeTelemetrySnapshot) {
        recordedRuntimeTelemetry = snapshot
    }

    public func setEngineCapabilities(_ capabilities: ServerEngineCapabilities?) {
        engineCapabilities = capabilities
    }

    func recordChatRequest() {
        record(.chat)
    }

    func recordResponseRequest() {
        record(.response)
    }

    func recordOtherRequest() {
        record(.other)
    }

    private func record(_ kind: RequestKind) {
        requestsTotal += 1
        switch kind {
        case .chat:
            chatCompletionsTotal += 1
        case .response:
            responsesTotal += 1
        case .other:
            break
        }
    }

    func recordError() {
        errorsTotal += 1
    }

    func recordUsage(_ usage: OpenAIUsage?) {
        guard let usage else {
            return
        }
        promptTokensTotal += usage.promptTokens
        completionTokensTotal += usage.completionTokens
        if usage.reasoningFinisherTriggered { reasoningFinisherTriggeredTotal += 1 }
    }

    public func snapshot(now: Date = Date()) -> ServerMetricsSnapshot {
        let telemetry = runtimeTelemetryProvider?() ?? recordedRuntimeTelemetry
        return .init(
            requestsTotal: requestsTotal,
            chatCompletionsTotal: chatCompletionsTotal,
            responsesTotal: responsesTotal,
            errorsTotal: errorsTotal,
            promptTokensTotal: promptTokensTotal,
            completionTokensTotal: completionTokensTotal,
            uptimeSeconds: now.timeIntervalSince(startedAt),
            mtpRoundsTotal: telemetry?.mtpRounds,
            mtpDraftedTokensTotal: telemetry?.mtpDraftedTokens,
            mtpAcceptedTokensTotal: telemetry?.mtpAcceptedTokens,
            mtpSelectedDepth: telemetry?.mtpSelectedDepth,
            mtpDecodeRowBucket: telemetry?.mtpDecodeRowBucket,
            prefixCacheHitsTotal: telemetry?.prefixCacheHits,
            prefixCacheMissesTotal: telemetry?.prefixCacheMisses,
            prefixCacheSavedTokensTotal: telemetry?.prefixCacheSavedTokens,
            batchedQSACohortStepsTotal: telemetry?.batchedQSACohortSteps,
            activeDecodeRows: telemetry?.activeDecodeRows,
            engine: engineCapabilities,
            reasoningFinisherTriggeredTotal: reasoningFinisherTriggeredTotal > 0
                ? reasoningFinisherTriggeredTotal : nil
        )
    }

    public func prometheusText(now: Date = Date()) -> String {
        let snapshot = snapshot(now: now)
        var lines = [
            "# TYPE mlx_server_requests_total counter",
            "mlx_server_requests_total \(snapshot.requestsTotal)",
            "# TYPE mlx_server_chat_completions_total counter",
            "mlx_server_chat_completions_total \(snapshot.chatCompletionsTotal)",
            "# TYPE mlx_server_responses_total counter",
            "mlx_server_responses_total \(snapshot.responsesTotal)",
            "# TYPE mlx_server_errors_total counter",
            "mlx_server_errors_total \(snapshot.errorsTotal)",
            "# TYPE mlx_server_prompt_tokens_total counter",
            "mlx_server_prompt_tokens_total \(snapshot.promptTokensTotal)",
            "# TYPE mlx_server_completion_tokens_total counter",
            "mlx_server_completion_tokens_total \(snapshot.completionTokensTotal)",
            "# TYPE mlx_server_uptime_seconds gauge",
            "mlx_server_uptime_seconds \(snapshot.uptimeSeconds)",
        ]

        func appendOptional(_ name: String, type: String, _ value: Int?) {
            guard let value else { return }
            lines.append("# TYPE \(name) \(type)")
            lines.append("\(name) \(value)")
        }

        appendOptional("mlx_server_mtp_rounds_total", type: "counter", snapshot.mtpRoundsTotal)
        appendOptional(
            "mlx_server_mtp_drafted_tokens_total", type: "counter", snapshot.mtpDraftedTokensTotal)
        appendOptional(
            "mlx_server_mtp_accepted_tokens_total", type: "counter",
            snapshot.mtpAcceptedTokensTotal)
        appendOptional("mlx_server_mtp_selected_depth", type: "gauge", snapshot.mtpSelectedDepth)
        appendOptional(
            "mlx_server_mtp_decode_row_bucket", type: "gauge", snapshot.mtpDecodeRowBucket)
        appendOptional(
            "mlx_server_prefix_cache_hits_total", type: "counter", snapshot.prefixCacheHitsTotal)
        appendOptional(
            "mlx_server_prefix_cache_misses_total", type: "counter",
            snapshot.prefixCacheMissesTotal)
        appendOptional(
            "mlx_server_prefix_cache_saved_tokens_total", type: "counter",
            snapshot.prefixCacheSavedTokensTotal)
        appendOptional(
            "mlx_server_batched_qsa_cohort_steps_total", type: "counter",
            snapshot.batchedQSACohortStepsTotal)
        appendOptional("mlx_server_active_decode_rows", type: "gauge", snapshot.activeDecodeRows)
        appendOptional(
            "mlx_server_reasoning_finisher_triggered_total", type: "counter",
            snapshot.reasoningFinisherTriggeredTotal)

        if let capabilities = snapshot.engine {
            lines.append("# TYPE mlx_server_engine_max_concurrency gauge")
            lines.append("mlx_server_engine_max_concurrency \(capabilities.maxConcurrency)")
            lines.append("# TYPE mlx_server_engine_mtp_max_draft gauge")
            lines.append("mlx_server_engine_mtp_max_draft \(capabilities.mtpMaxDraft)")
            lines.append("# TYPE mlx_server_engine_qwen4_batched_qsa gauge")
            lines.append(
                "mlx_server_engine_qwen4_batched_qsa \(capabilities.qwen4BatchedQSA ? 1 : 0)")
            lines.append("# TYPE mlx_server_engine_prefix_cache_bytes gauge")
            lines.append("mlx_server_engine_prefix_cache_bytes \(capabilities.prefixCacheBytes)")
            lines.append("# TYPE mlx_server_engine_mtp_constrained_speculation gauge")
            lines.append(
                "mlx_server_engine_mtp_constrained_speculation \(capabilities.mtpConstrainedSpeculation ? 1 : 0)"
            )
            lines.append("# TYPE mlx_server_engine_info gauge")
            let mtpMode = Self.prometheusEscapedLabel(capabilities.mtpMode)
            let prefixCacheMode = Self.prometheusEscapedLabel(capabilities.prefixCacheMode)
            let batchedQSA = capabilities.qwen4BatchedQSA ? "true" : "false"
            lines.append(
                "mlx_server_engine_info{mtp_mode=\"\(mtpMode)\",prefix_cache_mode=\"\(prefixCacheMode)\",qwen4_batched_qsa=\"\(batchedQSA)\"} 1"
            )
        }

        return lines.joined(separator: "\n") + "\n"
    }

    private static func prometheusEscapedLabel(_ value: String) -> String {
        value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\n", with: "\\n")
    }
}
