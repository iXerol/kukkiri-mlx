import AppKit
import SwiftUI

struct QueueSearchTextField: NSViewRepresentable {
  @Binding var text: String
  @Environment(\.locale) private var locale
  let focusRequest: Int
  let isActive: Bool
  let onCancel: () -> Void

  func makeNSView(context: Context) -> Field {
    let field = Field()
    field.font = .systemFont(ofSize: NSFont.systemFontSize)
    field.isEditable = true
    field.isSelectable = true
    field.isBordered = false
    field.isBezeled = false
    field.drawsBackground = false
    field.focusRingType = .none
    field.cell?.usesSingleLineMode = true
    let coordinator = context.coordinator
    field.delegate = coordinator
    return field
  }

  func updateNSView(_ field: Field, context: Context) {
    let coordinator = context.coordinator
    coordinator.search = self
    let localized = String(
      localized: "Search filenames", bundle: AppLocalization.bundle(for: locale), locale: locale)
    field.placeholderString = localized
    field.setAccessibilityLabel(localized)
    if field.stringValue != text {
      field.stringValue = text
    }
    guard isActive else {
      field.cancelFocusRequest()
      Task { @MainActor [weak field, weak coordinator] in
        guard coordinator?.search.isActive == false, let field, let window = field.window else {
          return
        }
        if let responder = window.firstResponder,
          responder === field || responder === field.currentEditor()
        {
          window.makeFirstResponder(nil)
        }
      }
      return
    }
    if coordinator.lastFocusRequest != focusRequest {
      coordinator.lastFocusRequest = focusRequest
      field.requestFocus()
    }
  }

  static func dismantleNSView(_ field: Field, coordinator: Coordinator) {
    field.cancelFocusRequest()
    field.delegate = nil
  }

  func makeCoordinator() -> Coordinator {
    Coordinator(search: self)
  }

  @MainActor
  final class Coordinator: NSObject, NSTextFieldDelegate {
    var search: QueueSearchTextField
    var lastFocusRequest: Int?

    init(search: QueueSearchTextField) {
      self.search = search
    }

    func controlTextDidChange(_ notification: Notification) {
      guard let field = notification.object as? NSTextField else { return }
      search.text = field.stringValue
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy command: Selector) -> Bool
    {
      guard command == #selector(NSResponder.cancelOperation(_:)) else { return false }
      search.onCancel()
      return true
    }
  }

  final class Field: NSTextField {
    private var focusPending = false

    func requestFocus() {
      focusPending = true
      focusWhenAttached()
    }

    func cancelFocusRequest() {
      focusPending = false
    }

    override func viewDidMoveToWindow() {
      super.viewDidMoveToWindow()
      focusWhenAttached()
    }

    private func focusWhenAttached() {
      guard focusPending, window != nil else { return }
      // Toolbar content can be installed after the SwiftUI update that opened it.
      Task { @MainActor [weak self] in
        guard let self, focusPending, let window else { return }
        focusPending = false
        window.makeFirstResponder(self)
      }
    }
  }
}
