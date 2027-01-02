import SwiftUI

struct ModelPicker: View {
  @Environment(\.locale) private var locale
  @Binding var options: Options
  let models: [String]
  @State private var invalidFolder = false

  var body: some View {
    LabeledContent("Model") {
      Menu {
        ForEach(models, id: \.self) { model in
          Button {
            options.customFolder = nil
            options.model = model
          } label: {
            if options.modelArgument == model {
              Label(model, systemImage: "checkmark")
            } else {
              Text(model)
            }
          }
        }
        Divider()
        Button("Custom model…", action: chooseFolder)
      } label: {
        Text(options.modelLabel).lineLimit(1).truncationMode(.middle)
      }
      .fixedSize(horizontal: false, vertical: true)
      .help("Choose the model that will restore this video.")
    }
    .alert("Invalid model folder", isPresented: $invalidFolder) {} message: {
      Text("Choose a folder with one LoRA (.safetensors), a detector (detector.pth or detector.safetensors), or both.")
    }
  }

  private func chooseFolder() {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.message = String(
      localized: "Choose a folder with one LoRA (.safetensors), a detector (detector.pth or detector.safetensors), or both.",
      bundle: AppLocalization.bundle(for: locale), locale: locale)
    if let path = options.customFolder { panel.directoryURL = URL(filePath: path) }
    guard panel.runModal() == .OK, let folder = panel.url else { return }
    guard let files = try? FileManager.default.contentsOfDirectory(
      at: folder, includingPropertiesForKeys: [.isRegularFileKey]
    ).filter({ (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true }),
      let base = Self.baseModel(for: files.map(\.lastPathComponent)), models.contains(base)
    else {
      invalidFolder = true
      return
    }
    options.model = base
    options.customFolder = folder.path
  }

  // Mirror custom.find for immediate feedback. The worker validates the weights.
  static func baseModel(for files: [String]) -> String? {
    let detectors = ["detector.pth", "detector.safetensors"]
    let adapters = files.filter { $0.lowercased().hasSuffix(".safetensors") && !detectors.contains($0) }
    switch adapters.count {
    case 1: return "kiyo-ltx-v1.2"
    case 0 where files.contains(where: detectors.contains): return "kiyo-v4"
    default: return nil
    }
  }
}
