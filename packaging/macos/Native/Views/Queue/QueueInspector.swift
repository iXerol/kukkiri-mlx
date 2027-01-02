import SwiftUI
import UniformTypeIdentifiers

struct QueueInspector: View {
  let queue: RestoreQueue
  let search: String
  @AppStorage("showCompleted") private var showCompleted = true
  @State private var selection = Set<UUID>()

  var body: some View {
    let jobs = queue.library.jobs
    let visible = jobs.filter {
      (showCompleted || $0.status != .done)
        && (search.isEmpty || $0.source.lastPathComponent.localizedCaseInsensitiveContains(search))
    }
    VStack(spacing: 0) {
      QueueHeader(queue: queue)
      Divider()
      List(selection: $selection) {
        ForEach(visible) { job in
          JobRow(queue: queue, job: job)
            .tag(job.id)
            .moveDisabled(visible.count != jobs.count || queue.editing != nil)
            .contextMenu {
              Button("Edit…") { queue.edit(job) }
                .disabled(
                  queue.busy || queue.editing != nil || queue.importing || job.status == .done)
              if job.status == .skipped || job.status == .failed {
                Button("Retry") {
                  if let index = queue.library.jobs.firstIndex(where: { $0.id == job.id }) {
                    queue.library.jobs[index].status = .waiting
                  }
                }.disabled(queue.busy)
              }
              Button("Show Source in Finder") {
                NSWorkspace.shared.activateFileViewerSelecting([job.source])
              }
              if let output = job.output, job.status == .done {
                Button("Show Output in Finder") {
                  NSWorkspace.shared.activateFileViewerSelecting([output])
                }
              }
              Divider()
              Button("Remove from Queue", role: .destructive) { remove([job.id]) }
                .disabled(job.id == queue.current || job.id == queue.editing)
            }
        }
        .onMove { from, to in
          guard visible.map(\.id) == queue.library.jobs.map(\.id) else { return }
          queue.library.jobs.move(fromOffsets: from, toOffset: to)
        }
      }
      .listStyle(.inset)
      .overlay {
        if visible.isEmpty {
          ContentUnavailableView(
            LocalizedStringKey(jobs.isEmpty ? "No Videos Yet" : "No Matching Videos"),
            systemImage: "film.stack",
            description: Text(
              LocalizedStringKey(
                jobs.isEmpty ? "Add a video to start a restore." : "Check the search and filters."))
          )
        }
      }
      .onDeleteCommand { remove(selection) }
      .onChange(of: visible.map(\.id)) { _, ids in selection.formIntersection(ids) }
      Divider()
      HStack {
        Toggle("Show completed", isOn: $showCompleted)
        Spacer()
        Button("Clear Completed") { queue.library.jobs.removeAll { $0.status == .done } }
          .disabled(!jobs.contains { $0.status == .done })
      }.controlSize(.small).padding(12)
      Divider()
      QueueSystemMetrics(queue: queue)
    }
  }

  func remove(_ ids: Set<UUID>) {
    queue.library.jobs.removeAll {
      ids.contains($0.id) && $0.id != queue.current && $0.id != queue.editing
    }
  }
}

struct QueueHeader: View {
  let queue: RestoreQueue

  var body: some View {
    HStack {
      VStack(alignment: .leading, spacing: 4) {
        Text("Restore Queue").font(.headline)
        let jobs = queue.library.jobs
        Text("\(jobs.filter { $0.status == .done }.count) of \(jobs.count) completed")
          .font(.caption).foregroundStyle(.secondary)
      }
      Spacer()
      if queue.countdown != nil {
        Button("Keep Awake") { queue.countdown = nil }
      } else if queue.busy {
        if queue.preparing {
          ProgressView().controlSize(.small)
            .help("Preparing runtime…")
        } else if !queue.checking {
          Button(action: queue.togglePause) {
            Label(
              LocalizedStringKey(queue.paused ? "Resume" : "Pause"),
              systemImage: queue.paused ? "play.fill" : "pause.fill")
          }.disabled(queue.stopping || queue.download != nil)
        }
        Button(action: queue.stop) { Label("Stop", systemImage: "stop.fill") }
          .disabled(queue.stopping)
      } else {
        Button(action: queue.start) { Label("Start All", systemImage: "play.fill") }
          .disabled(!queue.canStart || queue.models.isEmpty)
      }
    }
    .controlSize(.small).padding(14)
  }
}

struct JobRow: View {
  let queue: RestoreQueue
  let job: Job
  @AppStorage("videoPlayer") private var videoPlayer = ""

  var body: some View {
    let active = queue.current == job.id
    HStack {
      VStack(alignment: .leading, spacing: 5) {
        Text(job.source.lastPathComponent).fontWeight(.medium).lineLimit(1).truncationMode(.middle)
          .help(job.source.path)
        if let info = queue.videoInfo[job.source] { VideoDetails(info: info) }
        Text(job.request.options.modelLabel)
          .lineLimit(1).truncationMode(.middle)
          .help(job.request.options.modelArgument)
          .font(.caption).foregroundStyle(.secondary)
        if job.request.section {
          let start = job.request.start.isEmpty ? "0" : job.request.start
          if job.request.end.isEmpty {
            Text("From \(start) to the end")
              .font(.caption).foregroundStyle(.secondary)
          } else {
            Text("From \(start) to \(job.request.end)")
              .font(.caption).foregroundStyle(.secondary)
          }
        }
        if active {
          JobProgress(queue: queue)
        } else {
          HStack {
            Text(LocalizedStringKey(job.status.rawValue))
              .foregroundStyle(
                job.status == .failed ? Color.red : job.status == .done ? .green : .secondary)
            if job.elapsed > 0 {
              Text(Duration.seconds(job.elapsed).formatted(.time(pattern: .hourMinuteSecond)))
            }
          }.font(.caption)
        }
      }
      Spacer()
      if active, let watch = queue.watch {
        Menu {
          Button("Open with…") {
            let panel = NSOpenPanel()
            panel.directoryURL = URL(filePath: "/Applications")
            panel.allowedContentTypes = [.applicationBundle]
            if panel.runModal() == .OK, let player = panel.url {
              NSWorkspace.shared.open([watch], withApplicationAt: player, configuration: .init()) {
                _, error in
                if let message = error?.localizedDescription {
                  Task { @MainActor in queue.error = message }
                }
              }
            }
          }
        } label: {
          Label("Preview", systemImage: "play.circle")
        } primaryAction: {
          VideoPlayer.open(watch, path: videoPlayer) { queue.error = $0 }
        }
        .fixedSize()
        .help("Preview the restored portion of this video.")
      } else if job.status == .done, let output = job.output {
        Button {
          VideoPlayer.open(output, path: videoPlayer) { queue.error = $0 }
        } label: {
          Label("Play", systemImage: "play.circle")
        }
        .help("Play the restored video.")
      } else if job.status == .failed || job.status == .skipped {
        Button {
          queue.showLog = true
        } label: {
          Label("View Log", systemImage: "terminal")
        }
        .help("Open the activity log to see what happened.")
      } else if !queue.busy {
        Button {
          queue.edit(job)
        } label: {
          Label("Edit", systemImage: "pencil")
        }
        .disabled(queue.editing != nil || queue.importing)
        .help("Edit the restoration settings for this video.")
      }
    }
    .padding(.vertical, 6).buttonStyle(.borderless).labelStyle(.titleAndIcon)
  }
}

struct JobProgress: View {
  let queue: RestoreQueue

  var body: some View {
    let event = queue.progress
    if let percent = event.percent {
      ProgressView(value: percent / 100)
    } else {
      ProgressView()
        .controlSize(.small)
    }
    HStack {
      Text(LocalizedStringKey(queue.stopping ? "Stopping" : queue.paused ? "Paused" : event.stage))
      if let percent = event.percent {
        Text(percent / 100, format: .percent.precision(.fractionLength(1)))
      }
      if let fps = event.fps { Text("\(fps) fps") }
    }.font(.caption)
    TimelineView(.periodic(from: .now, by: 1)) { context in
      HStack {
        Text(
          Duration.seconds(queue.elapsed(at: context.date)).formatted(
            .time(pattern: .hourMinuteSecond)))
        if let eta = event.eta { Text("\(eta) left") }
      }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
    }
  }
}

private struct QueueSystemMetrics: View {
  let queue: RestoreQueue
  @State private var metrics: SystemMetrics?

  private var directory: URL {
    if let job = queue.library.jobs.first(where: { $0.id == queue.current }) {
      if !job.request.directory.isEmpty {
        return URL(filePath: (job.request.directory as NSString).expandingTildeInPath)
      }
      return job.source.deletingLastPathComponent()
    }
    return FileManager.default.homeDirectoryForCurrentUser
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      if let gpu = metrics?.gpu {
        Text("GPU \(gpu)%")
          .help("System-wide GPU utilization")
      } else {
        Text("GPU —")
      }
      if let used = metrics?.memoryUsed, let total = metrics?.memoryTotal {
        (Text("Memory") + Text(" \(bytes(used)) / \(bytes(total))"))
          .help("System-wide memory in use, including compressed memory")
      } else {
        Text("Memory") + Text(" —")
      }
      if let free = metrics?.diskFree, let total = metrics?.diskTotal {
        (Text("Disk") + Text("  ") + Text("Available") + Text(" \(bytes(UInt64(max(0, free))))")
          + Text("  ·  ") + Text("Total") + Text(" \(bytes(UInt64(max(0, total))))"))
          .help(directory.path)
      } else {
        Text("Disk") + Text(" —")
      }
    }
    .font(.caption.monospacedDigit())
    .foregroundStyle(.secondary)
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, 12)
    .padding(.vertical, 10)
    .task(id: directory) {
      while !Task.isCancelled {
        let path = directory
        let sample = await Task.detached(priority: .utility) { SystemMetrics.read(at: path) }.value
        guard !Task.isCancelled else { break }
        metrics = sample
        try? await Task.sleep(for: .seconds(2))
      }
    }
  }

  private func bytes(_ value: UInt64) -> String {
    ByteCountFormatter.string(fromByteCount: Int64(clamping: value), countStyle: .memory)
  }
}
