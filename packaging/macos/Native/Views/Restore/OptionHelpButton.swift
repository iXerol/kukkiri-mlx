import SwiftUI

struct OptionHelpButton: View {
  let title: LocalizedStringKey
  let detail: LocalizedStringKey

  @Environment(\.locale) private var locale
  @State private var isHovering = false
  @State private var presentation: Presentation?

  var body: some View {
    Button {
      presentation = presentation == .pinned ? nil : .pinned
    } label: {
      Image(systemName: "info.circle")
        .foregroundStyle(.secondary)
        .frame(width: 24, height: 24)
        .contentShape(Rectangle())
    }
    .buttonStyle(.plain)
    .accessibilityLabel(Text(title))
    .accessibilityHint(Text(detail))
    .onHover { hovering in
      isHovering = hovering
      if !hovering && presentation == .hover { presentation = nil }
    }
    .task(id: isHovering) {
      guard isHovering, presentation == nil else { return }
      try? await Task.sleep(for: .milliseconds(450))
      guard !Task.isCancelled, presentation == nil else { return }
      presentation = .hover
    }
    .popover(
      isPresented: Binding(
        get: { presentation != nil },
        set: { if !$0 { presentation = nil } }
      ),
      arrowEdge: .trailing
    ) {
      VStack(alignment: .leading, spacing: 8) {
        Text(title).font(.headline)
        Text(detail).fixedSize(horizontal: false, vertical: true)
      }
      .padding(14)
      .frame(width: 300, alignment: .leading)
      .environment(\.locale, locale)
    }
  }

  private enum Presentation { case hover, pinned }
}
