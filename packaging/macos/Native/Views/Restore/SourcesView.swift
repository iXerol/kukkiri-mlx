import SwiftUI

struct SourcesView: View {
  let queue: RestoreQueue

  var body: some View {
    Section {
      HStack {
        Image(systemName: "film.stack").font(.title2).foregroundStyle(.tint)
        VStack(alignment: .leading, spacing: 4) {
          if let file = queue.files.first {
            Text(file.lastPathComponent).lineLimit(1).truncationMode(.middle)
            if let info = queue.videoInfo[file] { VideoDetails(info: info) }
          } else {
            Text("Drop videos or folders here")
          }
          if queue.files.count > 1 { Text("\(queue.files.count) videos selected").font(.caption) }
        }
        Spacer()
        if queue.importing {
          ProgressView().controlSize(.small)
        } else if queue.editing == nil {
          if !queue.files.isEmpty {
            Button {
              queue.files.removeAll()
            } label: {
              Label("Clear", systemImage: "xmark.circle.fill")
            }
            .labelStyle(.iconOnly).buttonStyle(.plain)
          }
          Button("Choose…") {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.allowsMultipleSelection = true
            if panel.runModal() == .OK { queue.collect(panel.urls) }
          }.keyboardShortcut("o")
        }
      }
    }
    .task(id: queue.files) { await queue.inspect(queue.files) }
  }
}
