import SwiftUI

struct WorkspaceView: View {
  let queue: RestoreQueue
  let formWidth: CGFloat?
  let onSubmit: () -> Void

  var body: some View {
    VSplitView {
      RestoreForm(queue: queue, onSubmit: onSubmit)
        .frame(width: formWidth)
        .frame(minHeight: 180, maxHeight: .infinity)
        .layoutPriority(1)

      if queue.showLog {
        LogView(queue: queue)
          .frame(minHeight: 110, idealHeight: 200, maxHeight: .infinity)
      }
    }
  }
}
