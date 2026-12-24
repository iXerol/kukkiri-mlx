import AppKit
import SwiftUI

@MainActor
@Observable
final class QueueInspectorGeometry {
  static let minimumWidth: CGFloat = 310

  enum Space {
    case hidden, icon, field

    @MainActor init(width: CGFloat) {
      if width >= QueueInspectorGeometry.minimumWidth {
        self = .field
      } else if width >= QueueSearchField.iconWidth + 16 {
        self = .icon
      } else {
        self = .hidden
      }
    }
  }

  fileprivate(set) var space: Space = .hidden
  var destination: Bool?
  var workspaceWidth: CGFloat?
  @ObservationIgnored fileprivate weak var reader: QueueInspectorGeometryReader.ReaderView?
  @ObservationIgnored weak var workspace: QueueWindowReader.Reader?
}

struct QueueInspectorSearchClip<Content: View>: View {
  let geometry: QueueInspectorGeometry
  let isPresented: Bool
  let searchExpanded: Bool
  @ViewBuilder let content: () -> Content

  var body: some View {
    let hidden = geometry.space == .hidden
    let width: CGFloat? =
      switch geometry.space {
      case .hidden: 1
      case .icon: QueueSearchField.iconWidth
      case .field: (isPresented && geometry.destination == nil) || searchExpanded
        ? nil : QueueSearchField.iconWidth
      }
    content()
      .frame(maxWidth: width, alignment: .leading)
      .clipped()
      .opacity(hidden ? 0 : 1)
      .allowsHitTesting(isPresented && !hidden)
      .accessibilityHidden(!isPresented || hidden)
  }
}

struct QueueInspectorGeometryReader: NSViewRepresentable {
  let geometry: QueueInspectorGeometry

  func makeNSView(context: Context) -> ReaderView {
    ReaderView(geometry: geometry)
  }

  func updateNSView(_ view: ReaderView, context: Context) {}

  final class ReaderView: NSView {
    private let geometry: QueueInspectorGeometry
    private weak var splitView: NSSplitView?
    private weak var pane: NSView?
    private var widthUpdatePending = false

    init(geometry: QueueInspectorGeometry) {
      self.geometry = geometry
      super.init(frame: .zero)
    }

    required init?(coder: NSCoder) { nil }

    override func viewDidMoveToWindow() {
      super.viewDidMoveToWindow()
      NotificationCenter.default.removeObserver(self)
      splitView = nil
      pane = nil
      guard window != nil else {
        scheduleWidthUpdate()
        return
      }
      geometry.reader = self

      var ancestor = superview
      while let candidate = ancestor {
        if let splitView = candidate.superview as? NSSplitView {
          self.pane = candidate
          self.splitView = splitView
          NotificationCenter.default.addObserver(
            self, selector: #selector(scheduleWidthUpdate),
            name: NSSplitView.didResizeSubviewsNotification, object: splitView
          )
          break
        }
        ancestor = candidate.superview
      }
      scheduleWidthUpdate()
    }

    override func viewDidHide() {
      super.viewDidHide()
      scheduleWidthUpdate()
    }

    override func viewDidUnhide() {
      super.viewDidUnhide()
      scheduleWidthUpdate()
    }

    @objc private func scheduleWidthUpdate() {
      // Most resize notifications only move the divider. Let AppKit position
      // the toolbar without invalidating the SwiftUI search field on every frame.
      guard !widthUpdatePending, geometry.space != QueueInspectorGeometry.Space(width: visibleWidth)
      else { return }
      widthUpdatePending = true
      // Defer constraint changes, but keep receiving updates during divider tracking.
      RunLoop.main.perform(inModes: [.common]) { [weak self] in
        MainActor.assumeIsolated {
          guard let self else { return }
          self.widthUpdatePending = false
          guard self.geometry.reader === self else { return }
          let space = QueueInspectorGeometry.Space(width: self.visibleWidth)
          if self.geometry.space != space { self.geometry.space = space }
        }
      }
    }

    private var visibleWidth: CGFloat {
      // Dragging to collapse leaves the hidden pane at its last on-screen frame.
      guard let pane, let splitView, !pane.isHidden, !splitView.isSubviewCollapsed(pane) else {
        return 0
      }
      return pane.frame.intersection(splitView.bounds).width
    }
  }
}
