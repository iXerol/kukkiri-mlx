import SwiftUI

struct DirectoryField: View {
  let title: LocalizedStringKey
  let placeholder: LocalizedStringKey
  @Binding var path: String

  var body: some View {
    LabeledContent(title) {
      VStack(alignment: .trailing) {
        TextField(title, text: $path, prompt: Text(placeholder))
          .labelsHidden()
          .multilineTextAlignment(.trailing)
        if !Request.validFolder(path) {
          Text("Enter an absolute folder path or leave blank.")
            .font(.caption)
            .foregroundStyle(.red)
        }
      }
      Button("Choose…") {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        if panel.runModal() == .OK, let url = panel.url { path = url.path }
      }
    }
  }
}
