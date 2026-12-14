import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXVLM

struct Gemma4RouterGradientTests {
    private let config = Data(
        """
        {
            "model_type": "gemma4_text", "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 0,
            "enable_moe_block": true, "num_experts": 4,
            "top_k_experts": 2, "moe_intermediate_size": 16
        }
        """.utf8)

    private func check(_ route: @escaping (MLXArray) -> (MLXArray, MLXArray)) {
        let input = MLXArray((1 ... 16).map { Float($0) / 16 }).reshaped(1, 1, 16)
        let (indices, weights) = route(input)
        #expect(indices.shape == [1, 1, 2])
        #expect(abs(weights.sum().item(Float.self) - 1) < 1e-5)

        // The sum of both weights is constant. Only differentiate one of them.
        let gradient = MLX.grad { (x: MLXArray) -> MLXArray in
            route(x).1[0, 0, 0]
        }(input)
        let values = gradient.asArray(Float.self)
        #expect(values.allSatisfy { $0.isFinite })
        #expect(values.contains { $0 != 0 })
    }

    @Test func textRouter() throws {
        let router = Gemma4Router(
            try JSONDecoder().decode(MLXLLM.Gemma4TextConfiguration.self, from: config))
        check { router($0) }
    }

    @Test func visionLanguageRouter() throws {
        let router = Gemma4TextRouter(
            config: try JSONDecoder().decode(MLXVLM.Gemma4TextConfiguration.self, from: config))
        check { router($0) }
    }
}
