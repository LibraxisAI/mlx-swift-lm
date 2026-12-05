import Foundation
import MLXLMCommon
import Testing

@testable import MLXLMServer

extension UnitTests {
    struct GenerationSamplingDefaultsTests {
        @Test(arguments: [false, true], [false, true])
        func modelDefaultsRespectExplicitOverrides(hasFile: Bool, explicit: Bool) throws {
            let directory = FileManager.default.temporaryDirectory.appending(
                component: UUID().uuidString)
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: false)
            defer { try? FileManager.default.removeItem(at: directory) }
            if hasFile {
                try Data(
                    #"{"eos_token_id":[42],"temperature":1,"top_p":0.95,"top_k":20,"repetition_penalty":1.25,"presence_penalty":0.5}"#
                        .utf8
                )
                .write(to: directory.appending(component: "generation_config.json"))
            }
            let loaded = GenerationConfigFile.load(from: directory)
            #expect(loaded?.eosTokenIds?.values == (hasFile ? [42] : nil))
            let overrides =
                #""temperature":0,"top_p":0.8,"top_k":0,"repetition_penalty":1,"presence_penalty":0"#
            let fields = explicit ? ",\(overrides)" : ""
            let decoder = JSONDecoder()
            let request = try decoder.decode(
                OpenAIResponseRequest.self,
                from: Data(
                    #"{"model":"fixture","input":"hello"\#(fields)}"#.utf8)
            ).chatCompletionRequest
            let legacy = try decoder.decode(
                OpenAICompletionRequest.self,
                from: Data(
                    #"{"model":"fixture","prompt":"hello"\#(fields)}"#.utf8)
            ).chatCompletionRequest

            for chat in [request, legacy] {
                let parameters = chat.generationParameters(defaults: loaded?.sampling)
                let sampling = MLXCBv2ServerEngine.sampling(for: chat, defaults: loaded?.sampling)
                #expect(parameters.temperature == (explicit ? 0 : hasFile ? 1 : 0.6))
                #expect(parameters.topP == (explicit ? 0.8 : hasFile ? 0.95 : 1))
                #expect(parameters.topK == (explicit ? 0 : hasFile ? 20 : 0))
                #expect(parameters.repetitionPenalty == (explicit ? 1 : hasFile ? 1.25 : nil))
                #expect(parameters.presencePenalty == (explicit ? 0 : hasFile ? 0.5 : nil))
                #expect(sampling.temperature == parameters.temperature)
                #expect(sampling.topP == parameters.topP)
                #expect(sampling.topK == parameters.topK)
                #expect(sampling.repetitionPenalty == (parameters.repetitionPenalty ?? 1))
                #expect(sampling.presencePenalty == (parameters.presencePenalty ?? 0))
            }
        }

        @Test func malformedSamplingKeepsOtherDecodedDefaults() throws {
            let json =
                #"{"eos_token_id":42,"suppress_tokens":[3],"temperature":"bad","top_p":0,"top_k":17,"repetition_penalty":-2}"#
            let config = try JSONDecoder().decode(GenerationConfigFile.self, from: Data(json.utf8))
            #expect(config.eosTokenIds?.values == [42])
            #expect(config.suppressTokens?.values == [3])
            #expect(config.sampling.temperature == nil)
            #expect(config.sampling.topP == nil)
            #expect(config.sampling.topK == 17)
            #expect(config.sampling.repetitionPenalty == nil)
            let roundTrip = try JSONDecoder().decode(
                GenerationConfigFile.self, from: JSONEncoder().encode(config))
            #expect(roundTrip.sampling == config.sampling)
        }
    }
}
