import SwiftUI

struct QueueSearchField: View {
  @Binding var query: String
  @Binding var isPresented: Bool
  @Binding var focusRequest: Int
  let isActive: Bool
  let close: () -> Void
  @Environment(\.accessibilityReduceMotion) private var reduceMotion
  @ScaledMetric(relativeTo: .body) private var controlHeight: CGFloat = 36

  static let iconWidth: CGFloat = 40
  private let expandedWidth: CGFloat = 278

  var body: some View {
    Color.clear
      // Reserve the expanded width so AppKit does not move the toolbar item's leading edge.
      .frame(width: expandedWidth, height: controlHeight)
      .overlay(alignment: .leading) {
        HStack(spacing: 0) {
          Button {
            guard isActive else { return }
            isPresented = true
            focusRequest += 1
          } label: {
            Label("Search Filenames", systemImage: "magnifyingglass")
              .labelStyle(.iconOnly)
              .font(.title2.weight(.medium))
              .frame(width: Self.iconWidth, height: controlHeight)
              .contentShape(Rectangle())
          }
          .buttonStyle(.plain)
          .keyboardShortcut("f", modifiers: .command)
          .help("Search Filenames")

          HStack(spacing: 8) {
            QueueSearchTextField(
              text: $query, focusRequest: focusRequest,
              isActive: isActive && isPresented, onCancel: close)
            Button(action: close) {
              Label("Close Search", systemImage: "xmark.circle.fill")
                .labelStyle(.iconOnly)
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .help("Close Search")
          }
          .padding(.trailing, 10)
          .frame(width: expandedWidth - Self.iconWidth)
          .opacity(isPresented ? 1 : 0)
          .allowsHitTesting(isPresented)
          .accessibilityHidden(!isPresented)
        }
        .frame(height: controlHeight)
        .frame(width: isPresented ? expandedWidth : Self.iconWidth, alignment: .leading)
        .clipped()
        .background {
          if #available(macOS 26.0, *) {
            Capsule().fill(.clear).glassEffect(.regular, in: .capsule)
              .allowsHitTesting(false)
          }
        }
        .animation(reduceMotion || !isActive ? nil : .easeInOut(duration: 0.2), value: isPresented)
      }
      .onExitCommand {
        if isActive && isPresented { close() }
      }
  }
}
