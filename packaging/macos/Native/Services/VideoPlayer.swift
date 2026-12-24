import AppKit
import Foundation

enum VideoPlayer {
  enum Selection: Equatable {
    case system
    case application(URL)
    case unavailable
  }

  static func selection(path: String) -> Selection {
    guard !path.isEmpty else { return .system }
    let url = URL(filePath: (path as NSString).expandingTildeInPath)
    var directory: ObjCBool = false
    guard url.pathExtension.lowercased() == "app",
      FileManager.default.fileExists(atPath: url.path, isDirectory: &directory),
      directory.boolValue
    else { return .unavailable }
    return .application(url)
  }

  @MainActor static func open(_ video: URL, path: String, onError: @escaping @MainActor (String) -> Void) {
    switch selection(path: path) {
    case .system:
      if !NSWorkspace.shared.open(video) {
        onError("Could not open the video. Check the system's default player.")
      }
    case .application(let player):
      NSWorkspace.shared.open([video], withApplicationAt: player, configuration: .init()) { _, error in
        if let message = error?.localizedDescription {
          Task { @MainActor in onError(message) }
        }
      }
    case .unavailable:
      onError("The selected player is unavailable. Choose another player in Settings.")
    }
  }
}
