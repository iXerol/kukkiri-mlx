import AVFoundation
import Foundation

struct VideoInfo: Sendable {
  let duration: Double
  let codec: String
  let width: Int
  let height: Int
  let fps: Double
  let maximumFPS: Double?

  var needsScaling: Bool { width * height > 1920 * 1088 }
  var canExceed30: Bool { maximumFPS.map { $0 > 30 } ?? true }

  static func load(_ url: URL) async -> Self? {
    let asset = AVURLAsset(url: url)
    guard let track = try? await asset.loadTracks(withMediaType: .video).first,
      let format = try? await track.load(.formatDescriptions).first
    else { return await Task.detached { VideoProbe.read(url) }.value }
    let dimensions = CMVideoFormatDescriptionGetDimensions(format)
    let subtype = CMFormatDescriptionGetMediaSubType(format)
    let codec =
      switch subtype {
      case kCMVideoCodecType_H264: "H.264"
      case kCMVideoCodecType_HEVC: "HEVC"
      default: String(decoding: withUnsafeBytes(of: subtype.bigEndian) { Array($0) }, as: UTF8.self)
      }
    let duration = (try? await asset.load(.duration).seconds) ?? 0
    let fps = Double((try? await track.load(.nominalFrameRate)) ?? 0)
    let shortest = (try? await track.load(.minFrameDuration).seconds) ?? 0
    return Self(
      duration: duration, codec: codec, width: Int(dimensions.width),
      height: Int(dimensions.height), fps: fps,
      maximumFPS: shortest > 0 ? max(fps, 1 / shortest) : nil)
  }
}

struct VideoCapabilities {
  let scale: Bool
  let highRate: Bool

  init(_ infos: [VideoInfo?]) {
    scale = infos.isEmpty || infos.contains { $0?.needsScaling != false }
    highRate = infos.isEmpty || infos.contains { $0?.canExceed30 != false }
  }

  func apply(to request: Request) -> Request {
    var result = request
    if let budget = result.options.memoryBudget, !Hardware.current.budgets.contains(budget) {
      result.options.memoryBudget = nil
    }
    if !scale || request.options.vr != .flat { result.options.limit = false }
    if !highRate { result.options.fullRate = false }
    return result
  }
}
