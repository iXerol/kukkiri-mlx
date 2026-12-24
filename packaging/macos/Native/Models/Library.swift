import Foundation

struct Job: Identifiable, Codable {
  enum Status: String, Codable {
    case waiting = "Waiting"
    case stopped = "Stopped"
    case failed = "Failed"
    case done = "Done"
    case skipped = "Skipped"

    init(exitCode: Int32, stopped: Bool) {
      if exitCode == 0 {
        self = .done
      } else if stopped {
        self = .stopped
      } else {
        self = exitCode == 2 ? .skipped : .failed
      }
    }
  }
  var id = UUID()
  var source: URL
  var request: Request
  var output: URL?
  var status = Status.waiting
  var elapsed: TimeInterval = 0
}

struct Library: Codable {
  var jobs: [Job] = []
  var defaults = Request()
  var weights = ""
  var profiles: [String: Options] = [:]

}

extension Library {
  // Import the last Qt session once. Leave its preferences intact.
  static func migrate(_ old: UserDefaults) -> Library {
    var library = Library()
    var options = Options()
    options.model = old.string(forKey: "model") ?? options.model
    options.sensitivity =
      old.string(forKey: "sensitivity").flatMap(Sensitivity.init(rawValue:)) ?? options.sensitivity
    options.codec = old.string(forKey: "codec").flatMap(Codec.init(rawValue:)) ?? options.codec
    options.quality =
      old.string(forKey: "quality").flatMap(Quality.init(rawValue:)) ?? options.quality
    options.vr = old.string(forKey: "vr").flatMap(VideoFormat.init(rawValue:)) ?? options.vr
    options.strength = Double(old.string(forKey: "ltx_strength") ?? "") ?? options.strength
    options.minimum = Int(old.string(forKey: "ltx_min_size") ?? "") ?? options.minimum
    options.gpuMemory = old.string(forKey: "gpu_memory") ?? ""
    options.ram = old.string(forKey: "ram_limit") ?? ""
    options.gpuTime =
      old.string(forKey: "gpu_time").flatMap(GPUTime.init(rawValue:)) ?? options.gpuTime
    options.limit = old.bool(forKey: "max_1080p")
    options.skipCheck = old.bool(forKey: "skip_check")
    options.fullRate = old.bool(forKey: "keep_fps")
    options.patch = old.bool(forKey: "patch")
    options.previews = old.bool(forKey: "previews")
    library.defaults = Request(options: options, directory: old.string(forKey: "outdir") ?? "")
    library.weights =
      old.string(forKey: "weights_root") ?? old.string(forKey: "weights_single") ?? old.string(
        forKey: "weights") ?? ""
    let profiles = Data((old.string(forKey: "profiles") ?? "{}").utf8)
    if let entries = try? JSONSerialization.jsonObject(with: profiles) as? [String: [String: Any]] {
      for (name, values) in entries {
        var profile = options
        profile.model = values["model"] as? String ?? profile.model
        profile.sensitivity =
          (values["sensitivity"] as? String).flatMap(Sensitivity.init(rawValue:))
          ?? profile.sensitivity
        profile.vr = (values["vr"] as? String).flatMap(VideoFormat.init(rawValue:)) ?? profile.vr
        profile.strength = values["ltx_strength"] as? Double ?? profile.strength
        profile.minimum = values["ltx_min_size"] as? Int ?? profile.minimum
        profile.codec = (values["codec"] as? String).flatMap(Codec.init(rawValue:)) ?? profile.codec
        profile.quality =
          (values["quality"] as? String).flatMap(Quality.init(rawValue:)) ?? profile.quality
        profile.limit = values["max_1080p"] as? Bool ?? profile.limit
        profile.skipCheck = values["skip_check"] as? Bool ?? profile.skipCheck
        profile.fullRate = values["keep_fps"] as? Bool ?? profile.fullRate
        profile.patch = values["patch"] as? Bool ?? profile.patch
        library.profiles[name] = profile
      }
    }
    struct Row: Decodable {
      let src: String
      let output, start, duration, status: String?
    }
    let data = Data((old.string(forKey: "queue") ?? "[]").utf8)
    for row in (try? JSONDecoder().decode([Row].self, from: data)) ?? [] where !row.src.isEmpty {
      var request = library.defaults
      request.start = row.start ?? ""
      request.importDuration(row.duration ?? "")
      let output = row.output.flatMap { $0.isEmpty ? nil : URL(filePath: $0) }
      let status = Job.Status(rawValue: row.status ?? "") ?? .failed
      library.jobs.append(
        Job(source: URL(filePath: row.src), request: request, output: output, status: status))
    }
    return library
  }
}

struct LibraryStore {
  let url: URL

  func load() throws -> Library {
    if FileManager.default.fileExists(atPath: url.path) {
      return try JSONDecoder().decode(Library.self, from: Data(contentsOf: url))
    }
    return UserDefaults(suiteName: "com.kukkiri.kukkiri").map(Library.migrate) ?? Library()
  }

  func save(_ library: Library) throws {
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try JSONEncoder().encode(library).write(to: url, options: .atomic)
  }
}
