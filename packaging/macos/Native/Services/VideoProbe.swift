import Foundation

enum VideoProbe {
  private struct Report: Decodable {
    struct Stream: Decodable {
      let codec_name: String
      let width: Int
      let height: Int
      let avg_frame_rate: String?
      let duration: String?
    }
    struct Container: Decodable { let duration: String? }
    let streams: [Stream]
    let format: Container
  }

  static func read(_ url: URL) -> VideoInfo? {
    let fm = FileManager.default
    let defaults = UserDefaults.standard
    let custom = defaults.string(forKey: "ffmpegDirectory") ?? ""
    var directories = [String]()
    if !custom.isEmpty {
      directories.append((custom as NSString).expandingTildeInPath)
    } else {
      if let package = try? RuntimePackage.load() {
        directories.append(package.destination.appending(path: "bin").path)
      }
      directories += [
        RuntimePackage.resources.appending(path: "bin").path, "/opt/homebrew/bin", "/usr/local/bin",
      ]
    }
    guard let path = directories.map({ $0 + "/ffprobe" }).first(where: fm.isExecutableFile) else {
      return nil
    }
    let process = Process()
    let pipe = Pipe()
    process.executableURL = URL(filePath: path)
    process.arguments = [
      "-v", "error", "-select_streams", "v:0", "-show_entries",
      "stream=codec_name,width,height,avg_frame_rate,duration:format=duration", "-of", "json",
      url.path,
    ]
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice
    do {
      try process.run()
      let data = pipe.fileHandleForReading.readDataToEndOfFile()
      process.waitUntilExit()
      guard process.terminationStatus == 0 else { return nil }
      let report = try JSONDecoder().decode(Report.self, from: data)
      guard let stream = report.streams.first, stream.width > 0, stream.height > 0 else {
        return nil
      }
      let rate = stream.avg_frame_rate?.split(separator: "/").compactMap { Double($0) } ?? []
      let fps = rate.count == 2 && rate[1] > 0 ? rate[0] / rate[1] : 0
      let codec =
        ["h264": "H.264", "hevc": "HEVC"][stream.codec_name] ?? stream.codec_name.uppercased()
      return VideoInfo(
        duration: Double(stream.duration ?? "") ?? Double(report.format.duration ?? "") ?? 0,
        codec: codec, width: stream.width, height: stream.height, fps: fps, maximumFPS: nil)
    } catch { return nil }
  }
}
