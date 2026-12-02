// 𝚅𝚒𝚋𝚎𝚌𝚛𝚊𝚏𝚝𝚎𝚍. with AI Agents by Vetcoders (c)2024-2026 LibraxisAI

import Foundation
import Testing

@testable import MLXLLM

@Suite("Qwen35 & Qwen4Exp grant-ai MTPLX Sidecar Contract")
struct QwenMTPSidecarContractTests {
    private static func baseTextConfig() -> [String: Any] {
        [
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "vocab_size": 1024,
            "mtp_num_hidden_layers": 1,
        ]
    }

    private static func validContract() -> [String: Any] {
        [
            "base_hidden_variant": "post_norm",
            "concat_order": "embedding_hidden",
            "hidden_variant": "post_norm",
            "mtp_position_mode": "local",
            "mtp_quant_group_size": 64,
            "mtp_quant_mode": "affine",
        ]
    }

    @Test("Qwen35MTP loads grant-ai sidecar contract including included:false and empty quantization map")
    func qwen35SidecarMetadataAccepted() throws {
        let root: [String: Any] = [
            "model_type": "qwen3_5",
            "text_config": Self.baseTextConfig(),
            "mtplx_mtp": ["included": false],
            "mtplx_mtp_quantization": [:] as [String: Any],
            "mlx_lm_extra_tensors": ["mtp_file": "mtp.safetensors"],
            "mtplx_mtp_contract": Self.validContract(),
        ]
        let data = try JSONSerialization.data(withJSONObject: root)
        let metadata = try Qwen35InlineMTPAssistant.loadMetadata(configurationData: data)
        #expect(metadata.prefix == "mtp.")
        #expect(metadata.sidecar?.file == "mtp.safetensors")
        #expect(metadata.sidecar?.groupSize == 64)
        #expect(metadata.quantization == nil)
    }

    @Test("QwenMTPSidecar rejects path traversal and non-safetensors filenames")
    func sidecarRejectsPathTraversal() {
        for bad in ["../mtp.safetensors", "/tmp/mtp.safetensors", "sub/mtp.safetensors", "mtp.bin", ".safetensors"] {
            let root: [String: Any] = [
                "mlx_lm_extra_tensors": ["mtp_file": bad],
                "mtplx_mtp_contract": Self.validContract(),
            ]
            #expect(throws: Error.self) {
                _ = try QwenMTPSidecar.contract(
                    root: root, invalid: { Qwen35InlineMTPError.invalidConfiguration($0) })
            }
        }
    }
}
