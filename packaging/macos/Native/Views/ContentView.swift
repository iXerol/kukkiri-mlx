import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
  @Bindable var queue: RestoreQueue
  @AppStorage("showsQueue") private var showsQueue = true
  @State private var search = ""
  @State private var searchPresented = false
  @State private var focusRequest = 0
  @State private var inspectorGeometry = QueueInspectorGeometry()
  @State private var targeted = false

  var body: some View {
    WorkspaceView(queue: queue, formWidth: inspectorGeometry.workspaceWidth) {
      presentQueue(true)
      search = ""
    }
    .frame(minWidth: 460, minHeight: 430)
    .background { QueueWindowReader(geometry: inspectorGeometry) }
    .overlay {
      if targeted { RoundedRectangle(cornerRadius: 12).stroke(.tint, lineWidth: 3).padding(6) }
    }
    .dropDestination(for: URL.self) { urls, _ in
      guard queue.editing == nil, !queue.importing else { return false }
      queue.collect(urls.filter(\.isFileURL))
      return true
    } isTargeted: {
      targeted = $0
    }
    .inspector(isPresented: $showsQueue) {
      QueueInspector(queue: queue, search: search)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background { QueueInspectorGeometryReader(geometry: inspectorGeometry) }
        .inspectorColumnWidth(min: QueueInspectorGeometry.minimumWidth, ideal: 350, max: 600)
        .toolbar {
          if #available(macOS 26.0, *) {
            ToolbarItem(placement: .primaryAction) { searchToolbar }
              .sharedBackgroundVisibility(.hidden)
          } else {
            ToolbarItem(placement: .primaryAction) { searchToolbar }
          }
        }
    }
    .task(id: queue.library.jobs.map(\.source)) {
      await queue.inspect(queue.library.jobs.map(\.source))
    }
    .toolbar {
      Button {
        queue.check()
      } label: {
        Label("System Check", systemImage: "stethoscope")
      }
      .disabled(queue.busy || !queue.validWeights || queue.models.isEmpty)
      .help("Check the system and model files")
      Toggle(isOn: $queue.showLog) { Label("Log", systemImage: "terminal") }
        .help("Show or hide the log")
      SettingsLink { Label("Settings", systemImage: "gearshape") }
      Button {
        presentQueue(!(inspectorGeometry.destination ?? showsQueue))
      } label: {
        Label(queueVisibilityTitle, systemImage: "sidebar.right")
      }
      .help(queueVisibilityTitle)
    }
    .onChange(of: showsQueue) { _, isVisible in
      if isVisible { closeSearch() }
    }
    .sheet(isPresented: Binding(get: { queue.installationSize != nil || queue.installingPython }, set: { _ in })) {
      VStack(spacing: 16) {
        ProgressView()
        if queue.installingPython {
          Text("Checking and installing Python dependencies…")
        } else {
          Text("Installing runtime (\(queue.installationSize ?? ""))…")
        }
        Button("Cancel", role: .cancel, action: queue.stop)
      }
      .interactiveDismissDisabled()
      .padding(28)
    }
    .alert("Model Weights", isPresented: Binding(get: { queue.download != nil }, set: { _ in })) {
      Button("Download", action: queue.confirmDownload)
      Button("Cancel", role: .cancel, action: queue.stop)
    } message: {
      if let prompt = queue.download {
        Text("Download \(prompt.model) (\(prompt.size)) to \(prompt.directory)?")
      }
    }
    .alert(
      "Kukkiri MLX",
      isPresented: Binding(get: { queue.error != nil }, set: { _ in queue.error = nil })
    ) {
      Button("OK") { queue.error = nil }
    } message: {
      Text(LocalizedStringKey(queue.error ?? ""))
    }
    .sheet(
      isPresented: Binding(
        get: { queue.countdown != nil }, set: { if !$0 { queue.countdown = nil } })
    ) {
      VStack(spacing: 16) {
        Text("Queue finished").font(.headline)
        Text("This Mac will sleep in \(queue.countdown ?? 0) seconds.")
        Button("Keep Awake") { queue.countdown = nil }.keyboardShortcut(.cancelAction)
      }.padding(28)
    }
  }

  private var queueVisibilityTitle: LocalizedStringKey {
    showsQueue ? "Hide Restore Queue" : "Show Restore Queue"
  }

  private var searchToolbar: some View {
    QueueInspectorSearchClip(
      geometry: inspectorGeometry, isPresented: showsQueue, searchExpanded: searchPresented
    ) {
      QueueSearchField(
        query: $search, isPresented: $searchPresented,
        focusRequest: $focusRequest, isActive: showsQueue, close: closeSearch
      )
    }
  }

  private func presentQueue(_ visible: Bool) {
    if !visible { closeSearch() }
    if inspectorGeometry.workspace?.present(visible) != true {
      showsQueue = visible
    }
  }

  private func closeSearch() {
    searchPresented = false
    search = ""
  }

}
