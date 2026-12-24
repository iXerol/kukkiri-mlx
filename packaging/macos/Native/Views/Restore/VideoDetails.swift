import SwiftUI

struct VideoDetails: View {
  let info: VideoInfo
  var body: some View {
    let time =
      info.duration.isFinite && info.duration > 0
      ? Duration.seconds(info.duration).formatted(.time(pattern: .hourMinuteSecond)) : "—"
    let fps = info.fps > 0 ? info.fps.formatted(.number.precision(.fractionLength(0...3))) : "—"
    Text(verbatim: "\(time) · \(info.codec) · \(info.width)×\(info.height) · \(fps) fps")
      .font(.caption)
      .foregroundStyle(.secondary)
      .lineLimit(2)
  }
}

struct HardwareDetails: View {
  private let hardware = Hardware.current
  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(verbatim: "\(hardware.name) · Metal \(hardware.family)")
      Text("Unified memory: \(hardware.memory) GB")
      if hardware.recommended > 0 {
        Text("Recommended Metal working set: \(hardware.recommended) GB")
      }
    }
    .font(.caption)
    .foregroundStyle(.secondary)
    .frame(maxWidth: 400, alignment: .leading)
    .frame(maxWidth: .infinity)
    .padding(.top, 8)
  }
}
