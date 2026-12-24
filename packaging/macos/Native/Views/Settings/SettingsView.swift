import SwiftUI
import UniformTypeIdentifiers

struct SettingsView: View {
  @Bindable var queue: RestoreQueue
  @AppStorage("language") private var language = ""

  @AppStorage("pythonEnvironment") private var pythonEnvironment = ""
  @AppStorage("ffmpegDirectory") private var ffmpegDirectory = ""
  @AppStorage("videoPlayer") private var videoPlayer = ""

  var body: some View {
    Form {
      Picker("Language", selection: $language) {
        Text("System Default").tag("")
        Text("English").tag("en")
        Text("한국어").tag("ko")
        Text("简体中文").tag("zh_CN")
        Text("繁體中文").tag("zh_TW")
      }
      Section {
        DirectoryField(
          title: "Weights folder", placeholder: "Automatic", path: $queue.library.weights
        )
        .disabled(queue.busy)
      } footer: {
        Text(
          "Choose a folder containing model versions or the weights for a single model. Clear the field to use the default cache."
        )
      }
      Section {
        RuntimePathField(title: "Python environment", path: $pythonEnvironment, kind: .python)
        RuntimePathField(title: "FFmpeg folder", path: $ffmpegDirectory, kind: .ffmpeg)
      } footer: {
        Text(
          "Automatic installs the runtime on first use. A selected Python is used to create an app-managed environment. Missing dependencies are installed automatically. The FFmpeg folder must contain both ffmpeg and ffprobe."
        )
      }
      .disabled(queue.busy)
      Section {
        LabeledContent("Video player") {
          HStack {
            if videoPlayer.isEmpty {
              Text("System Default").foregroundStyle(.secondary)
            } else {
              Text(URL(filePath: videoPlayer).deletingPathExtension().lastPathComponent)
                .lineLimit(1).truncationMode(.middle).help(videoPlayer)
            }
            Button("Choose…") {
              let panel = NSOpenPanel()
              panel.directoryURL = URL(filePath: "/Applications")
              panel.allowedContentTypes = [.applicationBundle]
              if panel.runModal() == .OK, let url = panel.url { videoPlayer = url.path }
            }
            Button("System Default") { videoPlayer = "" }
              .disabled(videoPlayer.isEmpty)
          }
        }
      } footer: {
        Text("Used for queue previews and completed videos. Previews need a player that supports growing MP4 files.")
      }
      Toggle("Show completed restores", isOn: $showCompleted)
      Toggle("Sleep after this queue finishes", isOn: $queue.sleepWhenDone)
        .help("You have 60 seconds to cancel before sleep.")
    }
    .formStyle(.grouped)
    .frame(width: 580, height: 570)
  }

  @AppStorage("showCompleted") private var showCompleted = true
}

private struct RuntimePathField: View {
  enum Kind { case python, ffmpeg }
  let title: LocalizedStringKey
  @Binding var path: String
  let kind: Kind

  private var candidates: [(String, String)] {
    let roots: [String] = kind == .python ? ["/usr", "/opt/homebrew", "/usr/local"] :
      ["/opt/homebrew/bin", "/usr/local/bin"]
    return roots.compactMap { root in
      let bin = kind == .python ? root + "/bin" : root
      let names = kind == .python ? ["python3"] : ["ffmpeg", "ffprobe"]
      guard names.allSatisfy({ FileManager.default.isExecutableFile(atPath: bin + "/" + $0) })
      else { return nil }
      return (root == "/usr" ? "System" : "Homebrew", root)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text(title)
      HStack {
        TextField(title, text: $path, prompt: Text("Automatic"))
          .labelsHidden()
          .textFieldStyle(.roundedBorder)
        Button("Choose…") {
          let panel = NSOpenPanel()
          panel.canChooseDirectories = true
          panel.canChooseFiles = false
          if panel.runModal() == .OK, let url = panel.url { path = url.path }
        }
        Button("Automatic") { path = "" }
          .disabled(path.isEmpty)
      }
      HStack {
        Text(kind == .python ? "Select the environment folder containing bin/python3." :
          "Select the folder containing ffmpeg and ffprobe.")
          .font(.caption).foregroundStyle(.secondary)
        Spacer()
        if !candidates.isEmpty {
          Menu("Use detected path") {
            ForEach(candidates, id: \.1) { label, root in
              Button { path = root } label: {
                Text("\(label) — \(root)")
              }
            }
          }
          .controlSize(.small)
        }
      }
      if !Request.validFolder(path) {
        Text("Enter an absolute folder path or leave blank.")
          .font(.caption).foregroundStyle(.red)
      }
    }
  }
}
