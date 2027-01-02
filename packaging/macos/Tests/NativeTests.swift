import Foundation

import Testing
@testable import Kukkiri

@MainActor
struct NativeTests {
  @Test func settingsAndRequests() throws {
    let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let manifest = try PropertyListSerialization.data(
      fromPropertyList: ["url": "https://example.com/runtime.zip", "size": 1024,
                         "archive": "runtime.zip", "digest": "test"],
      format: .xml, options: 0)
    let package = try PropertyListDecoder().decode(RuntimePackage.self, from: manifest)
    #expect(package.url == "https://example.com/runtime.zip")
    #expect(VideoPlayer.selection(path: "") == .system)
    let player = folder.appending(path: "Example Player.app")
    #expect(VideoPlayer.selection(path: player.path) == .unavailable)
    try FileManager.default.createDirectory(at: player, withIntermediateDirectories: true)
    #expect(VideoPlayer.selection(path: player.path) == .application(player))
    #expect(VideoPlayer.selection(path: folder.path) == .unavailable)
    let source = folder.appending(path: "sample.mov")
    let output = folder.appending(path: "sample.kukkiri-kiyo-ltx-v1.2.mp4")
    var request = Request()
    #expect(request.destination(for: source) == output)
    try Data().write(to: output)
    #expect(
      request.destination(for: source).lastPathComponent == "sample.kukkiri-kiyo-ltx-v1.2 (2).mp4")
    request.options.patch = true
    #expect(
      RestoreInvocation(request: request, source: source, output: output, weights: "").arguments
        .contains("--patch"))
    request.start = "01:23"
    request.end = "01:25.5"
    #expect(request.valid && !request.allowsPatch)
    #expect(request.destination(for: source).lastPathComponent.hasSuffix(".01-23_2.5.mp4"))
    request.options.vr = .fisheye
    let args = RestoreInvocation(request: request, source: source, output: output, weights: "")
      .arguments
    #expect(args.contains("fisheye") && !args.contains("--patch"))
    #expect(args.suffix(3) == ["--duration", "2.5", "--exact-section"])
    for invalid in ["../invalid", "01:23", "0", "1:60", "1:60:00", "1::00", "-1", "100.0001"] {
      request.end = invalid
      #expect(!request.valid)
    }
    request.start = "1:59:59.999"
    request.end = "2:00:00"
    #expect(request.valid && request.duration == "0.001")
    request.start = "1:"
    #expect(!request.valid)
    request.start = ""
    request.end = "90"
    #expect(request.valid && request.duration == "90")
    request.end = ""
    #expect(request.valid && !request.section)
    var legacy =
      try JSONSerialization.jsonObject(with: JSONEncoder().encode(request)) as! [String: Any]
    legacy.removeValue(forKey: "end")
    legacy["start"] = "1:23"
    legacy["duration"] = "2.5"
    let decoded = try JSONDecoder().decode(
      Request.self, from: JSONSerialization.data(withJSONObject: legacy))
    #expect(decoded.end == "85.5" && decoded.duration == "2.5")
  }

  @Test func legacySettings() throws {
    let suite = UUID().uuidString
    let old = UserDefaults(suiteName: suite)!
    defer { old.removePersistentDomain(forName: suite) }
    old.set("true", forKey: "keep_fps")
    old.set(
      #"[{"src":"/tmp/example.mp4","status":"Stopped","output":"/tmp/earlier.mp4"}]"#,
      forKey: "queue")
    old.set(#"{"Small":{"model":"kiyo-v4","max_1080p":true}}"#, forKey: "profiles")
    let migrated = Library.migrate(old)
    #expect(migrated.jobs.first?.status == .stopped && migrated.defaults.options.fullRate)
    #expect(
      migrated.profiles["Small"]?.model == "kiyo-v4" && migrated.profiles["Small"]?.limit == true)
    #expect(migrated.jobs.first?.output?.lastPathComponent == "earlier.mp4")

    let legacyOptions = Data(
      #"{"model":"kiyo-v4","sensitivity":"high","vr":"sbs-fisheye","codec":"hevc","quality":"smaller","strength":1,"minimum":9,"gpuMemory":"8","ram":"","gpuTime":"75","limit":false,"fullRate":false,"skipCheck":false,"patch":false,"previews":false}"#
        .utf8)
    let options = try JSONDecoder().decode(Options.self, from: legacyOptions)
    #expect(options.vr == .fisheye && options.codec == .hevc && options.gpuTime == .threeQuarters)
    var backend = Options()
    #expect(backend.arguments.contains("mlx"))
    backend.ltxBackend = .mps
    let savedBackend = try JSONDecoder().decode(Options.self, from: JSONEncoder().encode(backend))
    #expect(savedBackend.arguments.contains("mps"))
    backend.model = "kiyo-v4"
    #expect(!backend.arguments.contains("--ltx-backend"))
    var budget = options
    #expect(budget.memoryBudget == 16)
    budget.memoryBudget = 24
    #expect(!budget.arguments.contains("--gpu-memory") && budget.arguments.contains("--ram"))
    budget.memoryBudget = nil
    #expect(!budget.arguments.contains("--ram") && !budget.arguments.contains("--gpu-memory"))
    let encodedOptions = try JSONEncoder().encode(options)
    let savedOptions = try JSONSerialization.jsonObject(with: encodedOptions) as? [String: Any]
    #expect(savedOptions?["vr"] as? String == "sbs-fisheye")
    #expect(savedOptions?["gpuTime"] as? String == "75")
  }

  @Test func workerEvents() throws {
    let downloadEvent = Data(
      #"{"download":{"model":"kiyo-v4","size":"10 GB","directory":"/tmp/weights"}}"#.utf8)
    guard
      case .download(let prompt) = try JSONDecoder().decode(WorkerEvent.self, from: downloadEvent)
    else {
      Issue.record("Expected a download prompt")
      return
    }
    #expect(
      prompt.model == "kiyo-v4" && prompt.size == "10 GB" && prompt.directory == "/tmp/weights")

    let progressEvent = Data(#"{"stage":"Restoring","percent":35.5,"fps":"12","eta":null}"#.utf8)
    guard
      case .progress(let progress) = try JSONDecoder().decode(WorkerEvent.self, from: progressEvent)
    else {
      Issue.record("Expected a progress event")
      return
    }
    #expect(progress.percent == 35.5 && progress.fps == "12")
  }

  @Test func persistedQueue() throws {
    let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let source = folder.appending(path: "sample.mov")
    let store = folder.appending(path: "queue.json")
    try JSONEncoder().encode(Library()).write(to: store)
    let queue = RestoreQueue(store: store)
    queue.files = [source, folder.appending(path: "second.mp4")]
    queue.submit()
    #expect(queue.canStart && queue.files.isEmpty)
    queue.files = [folder.appending(path: "draft.mp4")]
    queue.edit(queue.library.jobs[0])
    #expect(!queue.canStart)
    queue.draft.options.model = "kiyo-v4"
    queue.submit()
    #expect(queue.files.first?.lastPathComponent == "draft.mp4")
    let restored = RestoreQueue(store: store)
    #expect(restored.library.jobs.map(\.request.options.model) == ["kiyo-v4", "kiyo-ltx-v1.2"])
    #expect(restored.library.jobs.map(\.id) == queue.library.jobs.map(\.id))
  }
}
