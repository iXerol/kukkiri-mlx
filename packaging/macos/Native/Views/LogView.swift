import SwiftUI

struct LogView: View {
  let queue: RestoreQueue

  var body: some View {
    ScrollViewReader { reader in
      VStack(alignment: .leading, spacing: 8) {
        HStack {
          Text("Activity Log").font(.headline)
          Spacer()
          Button("Jump to Latest") { reader.scrollTo(LogAnchor.latest, anchor: .bottom) }
          Button("Clear") { queue.log = "" }
            .disabled(queue.log.isEmpty)
          Button("Save Log…", action: save)
            .disabled(queue.log.isEmpty)
        }
        .controlSize(.small)
        ScrollView {
          Text(verbatim: queue.log)
            .font(.system(.caption, design: .monospaced))
            .textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
          Color.clear.frame(height: 1).id(LogAnchor.latest)
        }
        .onChange(of: queue.showLog, initial: true) {
          if queue.showLog { reader.scrollTo(LogAnchor.latest, anchor: .bottom) }
        }
        .accessibilityLabel("Activity Log")
      }
      .padding(.horizontal, 16)
      .padding(.vertical, 8)
      .background(.bar)
    }
  }

  private func save() {
    let panel = NSSavePanel()
    panel.nameFieldStringValue = "Kukkiri.log"
    if panel.runModal() == .OK, let url = panel.url {
      do {
        try queue.exportLog().write(to: url, atomically: true, encoding: .utf8)
      } catch {
        queue.error = error.localizedDescription
      }
    }
  }

  private enum LogAnchor { case latest }
}
