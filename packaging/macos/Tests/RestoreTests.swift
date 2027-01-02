import Foundation
import Testing
@testable import Kukkiri

struct RestoreTests {
  @Test(.enabled(if: !(ProcessInfo.processInfo.environment["KUKKIRI_TEST_RESTORE_WEIGHTS"] ?? "").isEmpty))
  @MainActor func restoreMosaickedSection() async throws {
    let environment = ProcessInfo.processInfo.environment
    let weights = try #require(environment["KUKKIRI_TEST_RESTORE_WEIGHTS"])
    let repo = URL(filePath: #filePath).deletingLastPathComponent()
      .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    let dist = environment["KUKKIRI_DIST"].map { URL(filePath: $0) } ?? repo.appending(path: "dist")
    let resources = dist.appending(path: "Kukkiri MLX.app/Contents/Resources")
    let temp = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: temp) }

    let home: URL
    if let package = try RuntimePackage.load(resources: resources) {
      home = try await package.install(archiveDirectory: dist, cache: temp)
    } else {
      home = resources
    }
    let bin = home.appending(path: "bin")
    let runtime = WorkerRuntime(home: home, python: bin.appending(path: "python3"), tools: bin)
    let input = temp.appending(path: "input.mp4")
    let output = temp.appending(path: "restored.mp4")
    // The demo's middle panel is the mosaicked source.
    try run(bin, "ffmpeg", [
      "-v", "error", "-i", repo.appending(path: "docs/media/strawberry.mp4").path,
      "-vf", "crop=768:768:768:0", "-t", "2", "-c:v", "h264_videotoolbox", input.path,
    ])

    var request = Request()
    request.options.model = "kiyo-v4"
    request.options.skipCheck = true
    request.options.fullRate = true
    request.start = "0.25"
    request.end = "1.25"
    let invocation = RestoreInvocation(request: request, source: input, output: output, weights: weights)
    let worker = Worker(.restore(invocation), runtime: runtime, resources: resources)
    var restored = false
    let status = await worker.run { event in
      switch event {
      case .download:
        worker.send(.stop)
        Issue.record("The restore test requires local kiyo-v4 weights.")
      case .log(let line):
        if line.contains("24 of 24 frames restored") { restored = true }
        if line.hasPrefix("done:") { print(line) }
      default: break
      }
    }
    try #require(status == 0)
    #expect(restored)
    let frames = try run(bin, "ffprobe", [
      "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
      "stream=nb_read_frames", "-of", "default=nw=1:nk=1", output.path,
    ])
    #expect(frames == "24")
    try run(bin, "ffmpeg", ["-v", "error", "-xerror", "-i", output.path, "-f", "null", "-"])
  }

  @discardableResult
  private func run(_ bin: URL, _ tool: String, _ arguments: [String]) throws -> String {
    let process = Process()
    let pipe = Pipe()
    process.executableURL = bin.appending(path: tool)
    process.arguments = arguments
    process.standardOutput = pipe
    try process.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    try #require(process.terminationStatus == 0, "Failed to run \(tool)")
    return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
  }
}
