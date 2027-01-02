import CryptoKit
import Darwin
import Foundation

struct RuntimePackage: Decodable, Sendable {
  let digest: String
  let size: Int64
  let archive: String
  let url: String?

  static let resources = Bundle.main.resourceURL!
  static func load(resources: URL = Self.resources) throws -> Self? {
    let file = resources.appending(path: "Runtime.plist")
    guard FileManager.default.fileExists(atPath: file.path) else { return nil }
    return try PropertyListDecoder().decode(Self.self, from: Data(contentsOf: file))
  }

  var adjacent: URL { Bundle.main.bundleURL.deletingLastPathComponent().appending(path: archive) }
  var destination: URL {
    if CommandLine.arguments.contains("--smoke-test"),
      let testRoot = ProcessInfo.processInfo.environment["KUKKIRI_SMOKE_ROOT"]
    {
      return URL(filePath: testRoot).appending(path: digest)
    }
    return URL.applicationSupportDirectory.appending(path: "Kukkiri MLX/Runtimes").appending(
      path: digest)
  }

  func install(archiveDirectory: URL? = nil, cache: URL? = nil) async throws -> URL {
    let adjacent = archiveDirectory?.appending(path: archive) ?? self.adjacent
    let destination = cache?.appending(path: digest) ?? self.destination
    let fm = FileManager.default
    if fm.isExecutableFile(atPath: destination.appending(path: "bin/python3").path) {
      return destination
    }
    let parent = destination.deletingLastPathComponent()
    let staging = parent.appending(path: UUID().uuidString)
    try fm.createDirectory(at: staging, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: staging) }
    let zip = staging.appending(path: archive)
    if fm.fileExists(atPath: adjacent.path) {
      try fm.copyItem(at: adjacent, to: zip)
    } else {
      guard let url, let url = URL(string: url) else {
        throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: adjacent.path])
      }
      let (file, response) = try await URLSession.shared.download(from: url)
      defer { try? fm.removeItem(at: file) }
      guard (response as? HTTPURLResponse)?.statusCode == 200 else {
        throw URLError(.badServerResponse)
      }
      try fm.moveItem(at: file, to: zip)
    }
    let input = try FileHandle(forReadingFrom: zip)
    defer { try? input.close() }
    var hash = SHA256()
    while let data = try input.read(upToCount: 1 << 20), !data.isEmpty {
      try Task.checkCancellation()
      hash.update(data: data)
    }
    guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == digest else {
      throw CocoaError(.fileReadCorruptFile)
    }
    let root = staging.appending(path: "runtime")
    let unpack = Process()
    unpack.executableURL = URL(filePath: "/usr/bin/ditto")
    unpack.arguments = ["-x", "-k", zip.path, root.path]
    try unpack.run()
    unpack.waitUntilExit()
    try Task.checkCancellation()
    guard unpack.terminationStatus == 0,
      fm.isExecutableFile(atPath: root.appending(path: "bin/python3").path)
    else {
      throw CocoaError(.fileReadCorruptFile)
    }
    // Another instance may have installed this digest during the download.
    // Serialize only the final recheck and publication, never the network work.
    let descriptor = open(parent.path, O_RDONLY | O_DIRECTORY)
    guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    defer { close(descriptor) }
    guard flock(descriptor, LOCK_EX) == 0 else {
      throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
    try Task.checkCancellation()
    if fm.isExecutableFile(atPath: destination.appending(path: "bin/python3").path) {
      return destination
    }
    if fm.fileExists(atPath: destination.path) {
      // Keep the old cache in staging until the verified replacement is in place.
      guard renamex_np(root.path, destination.path, UInt32(RENAME_SWAP)) == 0 else {
        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
      }
    } else {
      try fm.moveItem(at: root, to: destination)
    }
    return destination
  }
}

struct WorkerRuntime: Sendable {
  let home: URL?
  let python: URL
  let tools: URL?

  static func prepare(log: @escaping @MainActor (String) -> Void = { _ in }) async throws -> Self {
    let defaults = UserDefaults.standard
    func folder(_ key: String) -> URL? {
      let smoke = CommandLine.arguments.contains("--smoke-test")
      let value =
        smoke
        ? ProcessInfo.processInfo.environment["KUKKIRI_TEST_" + key] : defaults.string(forKey: key)
      guard let path = value, !path.isEmpty else { return nil }
      return URL(filePath: (path as NSString).expandingTildeInPath)
    }
    let venv = folder("pythonEnvironment")
    let home: URL?
    if venv != nil {
      home = nil
    } else if let package = try RuntimePackage.load() {
      home = try await package.install()
    } else {
      home = RuntimePackage.resources
    }
    guard let root = venv ?? home else { throw CocoaError(.fileNoSuchFile) }
    let bin = root.appending(path: "bin")
    var python = bin.appending(path: "python3")
    let fm = FileManager.default
    guard fm.isExecutableFile(atPath: python.path) else {
      throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: python.path])
    }
    if venv != nil && !CommandLine.arguments.contains("--smoke-test") {
      let worker = RuntimePackage.resources.appending(path: "worker")
      let bootstrap = worker.appending(path: "bootstrap_runtime.py")
      let manifest = worker.appending(path: "requirements-macos.json")
      let managed = URL.applicationSupportDirectory.appending(path: "Kukkiri MLX/Python Environments")
      python = try await PythonEnvironment.prepare(
        interpreter: python, bootstrap: bootstrap, manifest: manifest, worker: worker,
        directory: managed, log: log)
    }
    let selectedTools = venv?.appending(path: "bin")
    let detectedTools = selectedTools.flatMap { directory in
      ["ffmpeg", "ffprobe"].allSatisfy {
        fm.isExecutableFile(atPath: directory.appending(path: $0).path)
      } ? directory : nil
    }
    let tools = folder("ffmpegDirectory") ?? home?.appending(path: "bin") ?? detectedTools
    if let tools {
      for name in ["ffmpeg", "ffprobe"] {
        let path = tools.appending(path: name).path
        guard fm.isExecutableFile(atPath: path) else {
          throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: path])
        }
      }
    }
    return Self(home: home, python: python, tools: tools)
  }
}

private final class SetupProcess: @unchecked Sendable {
  let process = Process()
  func cancel() { if process.isRunning { process.terminate() } }
}

enum PythonEnvironment {
  @MainActor static func prepare(
    interpreter: URL, bootstrap: URL, manifest: URL, worker: URL, directory: URL,
    log: @escaping @MainActor (String) -> Void
  ) async throws -> URL {
    let setup = SetupProcess()
    let pipe = Pipe()
    setup.process.executableURL = interpreter
    setup.process.arguments = [
      "-I", "-u", bootstrap.path, "bootstrap", interpreter.path, directory.path,
      manifest.path, worker.path,
    ]
    var environment = ProcessInfo.processInfo.environment
    for key in ["PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "VIRTUAL_ENV"] {
      environment.removeValue(forKey: key)
    }
    environment["PYTHONNOUSERSITE"] = "1"
    setup.process.environment = environment
    setup.process.standardOutput = pipe
    setup.process.standardError = pipe
    var result: URL?
    return try await withTaskCancellationHandler {
      try Task.checkCancellation()
      try setup.process.run()
      if Task.isCancelled { setup.cancel() }
      do {
        for try await line in pipe.fileHandleForReading.bytes.lines {
          if let data = line.data(using: .utf8),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: String],
            let python = object["python"]
          {
            result = URL(filePath: python)
          } else {
            log(line)
          }
        }
      } catch {
        setup.cancel()
        throw error
      }
      setup.process.waitUntilExit()
      try Task.checkCancellation()
      guard setup.process.terminationStatus == 0, let result else {
        throw CocoaError(.executableLoad)
      }
      return result
    } onCancel: {
      setup.cancel()
    }
  }
}

struct VideoCatalog: Decodable, Sendable {
  let models: [String]
  let extensions: Set<String>

  static func load() throws -> Self {
    try JSONDecoder().decode(
      Self.self, from: Data(contentsOf: RuntimePackage.resources.appending(path: "Catalog.json")))
  }

  func collect(_ urls: [URL]) throws -> [URL] {
    let fm = FileManager.default
    func supported(_ file: URL) throws -> Bool {
      try extensions.contains("." + file.pathExtension.lowercased())
        && file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
    }
    var result = [URL]()
    for url in urls {
      if try url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true {
        guard let entries = fm.enumerator(at: url, includingPropertiesForKeys: [.isRegularFileKey])
        else {
          throw CocoaError(.fileReadNoPermission)
        }
        var files = [URL]()
        for case let file as URL in entries {
          if ["kukkiri-job", "kukkiri-resume", "kukkiri-mux"].contains(file.pathExtension) {
            entries.skipDescendants()
          } else if try supported(file),
            !file.deletingPathExtension().lastPathComponent.contains(".kukkiri"),
            file.lastPathComponent.firstMatch(of: /(?i)\.unfinished(?:\.\d+)?\.mp4$/) == nil
          {
            files.append(file)
          }
        }
        result += files.sorted { $0.path < $1.path }
      } else if try supported(url) {
        result.append(url)
      }
    }
    return result
  }
}
