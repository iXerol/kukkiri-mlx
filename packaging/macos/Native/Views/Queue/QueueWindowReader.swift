import AppKit
import SwiftUI

// The workspace remains mounted even when the queue starts out hidden.
struct QueueWindowReader: NSViewRepresentable {
  let geometry: QueueInspectorGeometry

  func makeNSView(context: Context) -> Reader {
    let reader = Reader(geometry: geometry)
    geometry.workspace = reader
    return reader
  }

  func updateNSView(_ view: Reader, context: Context) {}

  final class Reader: NSView {
    private let geometry: QueueInspectorGeometry
    private weak var resizingSplit: NSSplitView?
    private var adjustingFrame = false

    init(geometry: QueueInspectorGeometry) {
      self.geometry = geometry
      super.init(frame: .zero)
    }

    required init?(coder: NSCoder) { nil }

    private var inspector: (split: NSSplitView, item: NSSplitViewItem)? {
      var ancestor = superview
      while let view = ancestor {
        if let split = view as? NSSplitView, split.isVertical,
          let controller = split.delegate as? NSSplitViewController,
          let item = controller.splitViewItems.last, item.behavior == .inspector
        {
          return (split, item)
        }
        ancestor = view.superview
      }
      return nil
    }

    func present(_ visible: Bool) -> Bool {
      guard let window, let (split, item) = inspector else { return false }
      // Interrupting AppKit's collapse can leave a visible zero-width inspector.
      if geometry.destination != nil {
        geometry.destination = visible
        return true
      }
      if visible == !item.isCollapsed { return true }
      geometry.destination = visible

      let previous = item.collapseBehavior
      let available = window.screen?.visibleFrame.width ?? .infinity
      let width = split.arrangedSubviews.last?.frame.width ?? 0
      if !window.styleMask.contains(.fullScreen),
        !visible || window.frame.width + max(width, QueueInspectorGeometry.minimumWidth) <= available
      {
        // Keep SwiftUI from measuring the expanded form at each intermediate width.
        geometry.workspaceWidth = bounds.width
        item.collapseBehavior = .preferResizingSplitViewWithFixedSiblings
        resizingSplit = split
        split.postsFrameChangedNotifications = true
        NotificationCenter.default.addObserver(
          self, selector: #selector(matchSplitWidth),
          name: NSView.frameDidChangeNotification, object: split)
      }

      NSAnimationContext.runAnimationGroup { context in
        if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { context.duration = 0 }
        item.animator().isCollapsed = !visible
      } completionHandler: { [weak self] in
        MainActor.assumeIsolated {
          guard let self else { return }
          NotificationCenter.default.removeObserver(
            self, name: NSView.frameDidChangeNotification, object: self.resizingSplit)
          self.resizingSplit = nil
          self.geometry.workspaceWidth = nil
          self.inspector?.item.collapseBehavior = previous
          // Let AppKit commit the divider position before starting a queued reversal.
          DispatchQueue.main.async {
            let next = self.geometry.destination
            self.geometry.destination = nil
            if let next, next != visible { _ = self.present(next) }
          }
        }
      }
      return true
    }

    // SwiftUI hosts the split inside a view that otherwise stretches it back
    // to the old window width. Follow AppKit's animation without a second clock.
    @objc private func matchSplitWidth() {
      guard !adjustingFrame, let window, let split = resizingSplit,
        window.frame.width != split.frame.width, !window.inLiveResize
      else { return }
      adjustingFrame = true
      defer { adjustingFrame = false }
      var frame = window.frame
      frame.size.width = split.frame.width
      if let bounds = window.screen?.visibleFrame {
        frame.origin.x = min(frame.minX, bounds.maxX - frame.width)
      }
      window.setFrame(frame, display: false)
    }
  }
}
