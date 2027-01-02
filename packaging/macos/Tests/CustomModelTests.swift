import Foundation
import Testing
@testable import Kukkiri

struct CustomModelTests {
  @Test @MainActor func modelFolders() {
    #expect(ModelPicker.baseModel(for: ["detector.pth"]) == "kiyo-v4")
    #expect(ModelPicker.baseModel(for: ["detector.safetensors", "test.safetensors"]) == "kiyo-ltx-v1.2")
    #expect(ModelPicker.baseModel(for: ["a.safetensors", "b.safetensors"]) == nil)
    #expect(ModelPicker.baseModel(for: ["config.json"]) == nil)
  }

  @Test func customModelSurvivesQueueReload() throws {
    var request = Request()
    request.options.customFolder = "/tmp/My model"
    let saved = try JSONDecoder().decode(Request.self, from: JSONEncoder().encode(request))
    let source = URL(filePath: "/tmp/input.mp4")
    let output = saved.destination(for: source)
    let invocation = RestoreInvocation(request: saved, source: source, output: output, weights: "")
    #expect(invocation.arguments[1] == "/tmp/My model")
    #expect(invocation.arguments.contains("--ltx-backend"))
    #expect(output.deletingLastPathComponent() == source.deletingLastPathComponent())
    #expect(saved.options.modelLabel == "My model · kiyo-ltx-v1.2")
  }
}
