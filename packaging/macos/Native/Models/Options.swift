import Foundation
import SwiftUI

enum Sensitivity: String, CaseIterable, Codable {
  case low
  case normal
  case high

  var title: LocalizedStringKey {
    switch self {
    case .low: "Low"
    case .normal: "Normal"
    case .high: "High"
    }
  }
}

enum VideoFormat: String, CaseIterable, Codable {
  case flat = ""
  case sideBySide = "sbs"
  case fisheye = "sbs-fisheye"

  var title: LocalizedStringKey {
    switch self {
    case .flat: "Flat"
    case .sideBySide: "Side-by-side 180°"
    case .fisheye: "Side-by-side 180° · Fisheye"
    }
  }
}

enum Codec: String, CaseIterable, Codable {
  case h264
  case hevc

  var title: LocalizedStringKey {
    switch self {
    case .h264: "H.264"
    case .hevc: "HEVC"
    }
  }
}

enum Quality: String, CaseIterable, Codable {
  case same
  case smaller
  case higher

  var title: LocalizedStringKey {
    switch self {
    case .same: "Same as source"
    case .smaller: "Smaller file"
    case .higher: "Higher quality"
    }
  }
}

enum GPUTime: String, CaseIterable, Codable {
  case full = ""
  case threeQuarters = "75"
  case half = "50"
  case quarter = "25"

  var title: LocalizedStringKey {
    switch self {
    case .full: "100%"
    case .threeQuarters: "75%"
    case .half: "50%"
    case .quarter: "25%"
    }
  }
}

enum LTXBackend: String, Codable {
  case mlx, mps
}

struct Options: Codable, Equatable {
  var model = "kiyo-ltx-v1.2"
  var customFolder: String?

  var modelArgument: String { customFolder ?? model }
  var modelLabel: String {
    guard let customFolder else { return model }
    return URL(filePath: customFolder).lastPathComponent + " · " + model
  }

  var sensitivity: Sensitivity = .normal
  var vr: VideoFormat = .flat
  var codec: Codec = .h264
  var quality: Quality = .same
  var ltxBackend: LTXBackend?
  var strength = 1.0
  var minimum = 9
  var gpuMemory: String?
  var ram = ""
  var gpuTime: GPUTime = .full
  var limit = false
  var fullRate = false
  var skipCheck = false
  var patch = false
  var previews = false

  var usesMPS: Bool { usesLTX && ltxBackend == .mps }
  var usesLTX: Bool { model.hasPrefix("kiyo-ltx") }

  // Legacy queues stored a separate Metal cap. Include the system reserve
  // from limits.apple_budget and respect the minimum accepted by --ram.
  var memoryBudget: Int? {
    get {
      let saved = Int(ram)
      guard let gpu = gpuMemory.flatMap(Int.init), gpu > 0, gpu <= Int.max - 6 else { return saved }
      let total = max(16, gpu + 6)
      return min(saved ?? total, total)
    }
    set {
      ram = newValue.map(String.init) ?? ""
      gpuMemory = nil
    }
  }

  var arguments: [String] {
    var args = [
      "--sensitivity", sensitivity.rawValue, "--codec", codec.rawValue, "--quality",
      quality.rawValue,
    ]
    if usesLTX {
      args += [
        "--ltx-backend", (ltxBackend ?? .mlx).rawValue,
        "--ltx-strength", String((strength * 100).rounded() / 100), "--ltx-min-size",
        String(minimum),
      ]
    }
    if vr != .flat { args += ["--vr", "sbs"] }
    if vr == .fisheye { args += ["--vr-lens", "fisheye"] }
    if let memoryBudget { args += ["--ram", String(memoryBudget)] }
    if gpuTime != .full { args += ["--gpu-time", gpuTime.rawValue] }
    if limit { args.append("--max-1080p") }
    if fullRate { args.append("--keep-fps") }
    if skipCheck { args.append("--skip-check") }
    if previews { args.append("--previews") }
    return args
  }
}
