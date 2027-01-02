import Foundation

struct Request: Codable, Equatable {
  var options = Options()
  var directory = ""
  var start = ""
  var end = ""

  var section: Bool { !start.isEmpty || !end.isEmpty }
  var allowsPatch: Bool { !section && options.vr == .flat && !options.limit }
  var startTime: ClipTime? { ClipTime(start.isEmpty ? "0" : start) }
  var endTime: ClipTime? { ClipTime(end) }

  var duration: String {
    guard let startTime, let endTime, startTime < endTime else { return "" }
    return ClipTime.seconds(endTime.milliseconds - startTime.milliseconds)
  }

  var valid: Bool {
    (!options.usesMPS || (options.vr == .flat && ProcessInfo.processInfo.physicalMemory >= 36 * (1 << 30)))
      && Self.validFolder(directory) && startTime != nil && (end.isEmpty || !duration.isEmpty)
  }

  static func validFolder(_ path: String) -> Bool {
    path.isEmpty || (path as NSString).expandingTildeInPath.hasPrefix("/")
  }

  init(options: Options = Options(), directory: String = "") {
    self.options = options
    self.directory = directory
  }

  private enum LegacyKey: CodingKey { case duration }

  init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    options = try values.decode(Options.self, forKey: .options)
    directory = try values.decode(String.self, forKey: .directory)
    start = try values.decode(String.self, forKey: .start)
    if let value = try values.decodeIfPresent(String.self, forKey: .end) {
      end = value
    } else {
      let old = try decoder.container(keyedBy: LegacyKey.self)
      importDuration(try old.decode(String.self, forKey: .duration))
    }
  }

  mutating func importDuration(_ duration: String) {
    guard !duration.isEmpty else { return }
    guard let startTime, let length = ClipTime(duration) else {
      end = duration + "?"
      return
    }
    end = ClipTime.seconds(startTime.milliseconds + length.milliseconds)
  }

  func destination(for source: URL) -> URL {
    let folder =
      directory.isEmpty
      ? source.deletingLastPathComponent()
      : URL(filePath: (directory as NSString).expandingTildeInPath)
    var name = source.deletingPathExtension().lastPathComponent + ".kukkiri-" + options.model
    if section {
      let tag = [start.isEmpty ? "0" : start, duration].filter { !$0.isEmpty }.joined(
        separator: "_")
      name += "." + tag.replacingOccurrences(of: ":", with: "-")
    }
    var output = folder.appending(path: name + ".mp4")
    var n = 2
    while FileManager.default.fileExists(atPath: output.path) {
      output = folder.appending(path: "\(name) (\(n)).mp4")
      n += 1
    }
    return output
  }

}

struct RestoreInvocation {
  let request: Request
  let source: URL
  let output: URL
  let weights: String

  var arguments: [String] {
    let options = request.options
    var args = ["restore", options.modelArgument, weights, source.path, "-o", output.path]
    args += options.arguments
    if !request.start.isEmpty { args += ["--start", request.start] }
    if !request.duration.isEmpty { args += ["--duration", request.duration] }
    if request.section { args.append("--exact-section") }
    if options.patch && request.allowsPatch { args.append("--patch") }
    return args
  }
}
