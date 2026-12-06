// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Namespace for helpers exported by the MLXLM server module.
public enum MLXLMServer {
    public static let defaultServerName = "mlx-server"

    static func resolvedOutputTokenLimit(
        _ requestedLimit: Int?, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        if let requestedLimit { return requestedLimit }
        if let raw = environment["MLX_SERVER_DEFAULT_MAX_OUTPUT_TOKENS"],
            let limit = Int(raw), limit > 0
        {
            return limit
        }
        return 65_536
    }

    static func resolvedGenerationDeadline(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Duration {
        guard let raw = environment["MLX_SERVER_MAX_GENERATION_SECONDS"],
            let seconds = Double(raw), seconds.isFinite, seconds > 0,
            seconds <= Double(Int64.max / 1_000_000_000)
        else { return .seconds(180) }
        return max(.nanoseconds(1), .seconds(seconds))
    }
}
