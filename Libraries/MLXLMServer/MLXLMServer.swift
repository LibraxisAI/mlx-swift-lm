// Copyright © 2026 Eigen Labs Inc.

import Foundation

/// Namespace for helpers exported by the MLXLM server module.
public enum MLXLMServer {
    public static let defaultServerName = "mlx-server"

    static func resolvedGenerationDeadline(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Duration {
        guard let raw = environment["MLX_SERVER_MAX_GENERATION_SECONDS"],
            let seconds = Int(raw), seconds > 0
        else { return .seconds(180) }
        return .seconds(seconds)
    }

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
}
