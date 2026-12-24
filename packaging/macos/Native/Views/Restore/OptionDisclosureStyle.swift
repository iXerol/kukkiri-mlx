import SwiftUI

struct OptionDisclosureStyle: DisclosureGroupStyle {
  @Environment(\.accessibilityReduceMotion) private var reduceMotion

  func makeBody(configuration: Configuration) -> some View {
    VStack(alignment: .leading, spacing: 0) {
      Button {
        withAnimation(reduceMotion ? nil : .easeInOut(duration: 0.18)) {
          configuration.isExpanded.toggle()
        }
      } label: {
        HStack(spacing: 8) {
          Image(systemName: "chevron.right")
            .font(.caption.weight(.semibold))
            .rotationEffect(.degrees(configuration.isExpanded ? 90 : 0))
            .frame(width: 12)
            .foregroundStyle(.secondary)
            .accessibilityHidden(true)
          configuration.label
            .fontWeight(.medium)
        }
        .frame(maxWidth: .infinity, minHeight: 30, alignment: .leading)
        .contentShape(Rectangle())
      }
      .buttonStyle(.plain)
      .accessibilityValue(configuration.isExpanded ? Text("Expanded") : Text("Collapsed"))

      if configuration.isExpanded {
        configuration.content
          .padding(.leading, 20)
      }
    }
  }
}
