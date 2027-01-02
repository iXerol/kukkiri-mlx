import Foundation

struct RestoreProgress: Decodable {
  var stage = "Starting"
  var percent: Double?
  var fps: String?
  var eta: String?
}

struct DownloadPrompt: Decodable, Equatable {
  let model: String
  let size: String
  let directory: String
}

enum WorkerEvent: Decodable {
  case source(URL)
  case log(String)
  case progress(RestoreProgress)
  case watch(URL?)
  case download(DownloadPrompt)
  case models([String])

  private enum CodingKeys: String, CodingKey {
    case source, log, stage, watch, download, models
  }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    if let source = try values.decodeIfPresent(String.self, forKey: .source) {
      self = .source(URL(filePath: source))
    } else if let log = try values.decodeIfPresent(String.self, forKey: .log) {
      self = .log(log)
    } else if values.contains(.stage) {
      self = .progress(try RestoreProgress(from: decoder))
    } else if let watch = try values.decodeIfPresent(String.self, forKey: .watch) {
      self = .watch(watch.isEmpty ? nil : URL(filePath: watch))
    } else if let prompt = try values.decodeIfPresent(DownloadPrompt.self, forKey: .download) {
      self = .download(prompt)
    } else {
      self = .models(try values.decode([String].self, forKey: .models))
    }
  }
}

enum WorkerCommand {
  case models
  case collect([URL])
  case check(model: String, weights: String)
  case restore(RestoreInvocation)

  var arguments: [String] {
    switch self {
    case .models: ["models"]
    case .collect(let urls): ["collect"] + urls.map(\.path)
    case .check(let model, let weights): ["check", model, weights]
    case .restore(let invocation): invocation.arguments
    }
  }
}

enum WorkerControl: String {
  case confirmDownload = "y"
  case pause = "p"
  case resume = "r"
  case stop = "x"
}

@MainActor
final class Worker {
  private let process = Process()
  private let input = Pipe()
  private let output = Pipe()

  init(_ command: WorkerCommand, runtime: WorkerRuntime, resources: URL = RuntimePackage.resources) {
    let python = runtime.python
    var env = ProcessInfo.processInfo.environment
    env["PYTHONHOME"] = runtime.home?.path
    env["PYTHONPATH"] = resources.appending(path: "worker").path
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    let search =
      runtime.tools?.path
      ?? (python.deletingLastPathComponent().path + ":/opt/homebrew/bin:/usr/local/bin")
    env["PATH"] = search + ":/usr/bin:/bin:/usr/sbin:/sbin"
    process.environment = env
    process.executableURL = python
    process.arguments = ["-u", "-m", "kukkiri_mac"] + command.arguments
    _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
    process.standardInput = input
    process.standardOutput = output
    process.standardError = output
  }

  func send(_ command: WorkerControl) {
    try? input.fileHandleForWriting.write(contentsOf: Data(command.rawValue.utf8))
  }

  func run(_ receive: (WorkerEvent) -> Void) async -> Int32 {
    do {
      try process.run()
      let decoder = JSONDecoder()
      for try await line in output.fileHandleForReading.bytes.lines {
        receive((try? decoder.decode(WorkerEvent.self, from: Data(line.utf8))) ?? .log(line))
      }
      process.waitUntilExit()
      return process.terminationStatus
    } catch {
      try? input.fileHandleForWriting.close()
      receive(.log(error.localizedDescription))
      return -1
    }
  }
}
