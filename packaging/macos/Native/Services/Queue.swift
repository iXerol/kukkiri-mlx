import SwiftUI

@MainActor @Observable
final class RestoreQueue {
  private let store: LibraryStore
  private let storageBlocked: Bool
  var library: Library { didSet { save() } }
  var draft: Request
  var files: [URL] = []
  private(set) var videoInfo: [URL: VideoInfo] = [:]
  @ObservationIgnored private var probing = Set<URL>()
  @ObservationIgnored private var unavailable = Set<URL>()

  func inspect(_ urls: [URL]) async {
    for url in urls where !Task.isCancelled {
      guard videoInfo[url] == nil, !unavailable.contains(url), probing.insert(url).inserted else {
        continue
      }
      let info = await VideoInfo.load(url)
      probing.remove(url)
      if let info { videoInfo[url] = info } else if !Task.isCancelled { unavailable.insert(url) }
    }
  }

  var capabilities: VideoCapabilities { VideoCapabilities(files.map { videoInfo[$0] }) }
  var effectiveDraft: Request { capabilities.apply(to: draft) }
  private var editSession: EditSession?
  var editing: UUID? { editSession?.jobID }
  var models: [String] = []
  var importing = false
  var error: String?
  var log = ""
  private var logPaths: Set<URL> = []
  private var weightsPaths: Set<String> = []
  var sleepWhenDone = false
  var countdown: Int?
  var showLog = false
  private var activity: Activity?
  var current: UUID? { activity?.kind.jobID }
  var checking: Bool { activity?.kind == .systemCheck }
  var download: DownloadPrompt? { activity?.phase.downloadPrompt }
  var paused: Bool { activity?.phase.isPaused == true }
  var stopping: Bool { activity?.phase == .stopping }
  var progress: RestoreProgress { activity?.progress ?? RestoreProgress() }
  var watch: URL? { activity?.watch }
  private var runtime: WorkerRuntime?
  private var setup: Task<Void, Never>?
  var preparing: Bool { setup != nil }
  private(set) var installationSize: String?
  private(set) var installingPython = false
  var busy: Bool { preparing || activity != nil || countdown != nil }

  var validWeights: Bool { Request.validFolder(library.weights) }

  var canStart: Bool {
    validWeights && !busy && editing == nil
      && library.jobs.contains { $0.status != .done && $0.status != .skipped }
  }

  init(store: URL = URL.applicationSupportDirectory.appending(path: "Kukkiri MLX/Queue.json")) {
    let storage = LibraryStore(url: store)
    self.store = storage
    let initial: Library
    let problem: String?
    do {
      initial = try storage.load()
      problem = nil
    } catch {
      initial = Library()
      problem = "Cannot load \(store.path). \(error.localizedDescription)"
    }
    library = initial
    draft = initial.defaults
    error = problem
    storageBlocked = problem != nil
  }

  private func save() {
    guard !storageBlocked else {
      error = "Queue storage is unavailable. Check \(store.url.path)."
      return
    }
    do {
      try store.save(library)
    } catch { self.error = error.localizedDescription }
  }

  func loadModels() async {
    do {
      models = try VideoCatalog.load().models
    } catch {
      self.error = error.localizedDescription
      return
    }
    if models.isEmpty {
      error = "Cannot load the bundled models. See the log."
    } else if !models.contains(draft.options.model) {
      draft.options.model = models[0]
    }
  }

  func collect(_ urls: [URL]) {
    guard !urls.isEmpty, !importing, editing == nil else { return }
    importing = true
    Task {
      defer { importing = false }
      do {
        let urls = try await Task.detached { try VideoCatalog.load().collect(urls) }.value
        var seen = Set(files)
        let found = urls.filter { seen.insert($0).inserted }
        if found.isEmpty { error = "No new supported videos found." }
        unavailable.subtract(found)
        files += found
      } catch {
        self.error = error.localizedDescription
      }
    }
  }

  func edit(_ job: Job) {
    guard editing == nil, !busy, !importing else { return }
    editSession = EditSession(jobID: job.id, request: draft, files: files)
    draft = job.request
    files = [job.source]
  }

  func cancelEdit() {
    guard let editSession else { return }
    draft = editSession.request
    files = editSession.files
    self.editSession = nil
  }

  func submit() {
    guard draft.valid else { return }
    countdown = nil
    let request = effectiveDraft
    if let editing {
      if let index = library.jobs.firstIndex(where: { $0.id == editing }) {
        let job = library.jobs[index]
        if job.request != request {
          library.jobs[index] = Job(id: editing, source: job.source, request: request)
        }
      }
      cancelEdit()
    } else {
      library.jobs += files.map {
        Job(source: $0, request: VideoCapabilities([videoInfo[$0]]).apply(to: request))
      }
      files = []
      draft.start = ""
      draft.end = ""
      library.defaults = draft
    }
  }

  func append(_ line: String) {
    if log.utf8.count > 100_000 { log = String(log.suffix(60_000)) }
    log += line + "\n"
  }

  func exportLog() -> String {
    let folders = logPaths.map { $0.deletingLastPathComponent().path } + Array(weightsPaths)
    let names = logPaths.map { $0.deletingPathExtension().lastPathComponent }
    var result = log
    for (label, values) in [("folder", folders), ("video", names)] {
      let sorted = Set(values).sorted { $0.count > $1.count }
      for (index, value) in sorted.enumerated() where value.count > 3 {
        result = result.replacingOccurrences(of: value, with: "<\(label) \(index + 1)>")
      }
    }
    return result.replacingOccurrences(of: NSHomeDirectory(), with: "~")
  }

  private func finishQueue() {
    guard sleepWhenDone else { return }
    sleepWhenDone = false
    countdown = 60
    Task {
      for remaining in (0..<60).reversed() {
        try? await Task.sleep(for: .seconds(1))
        guard countdown == remaining + 1 else { return }
        countdown = remaining
      }
      countdown = nil
      do { try Process.run(URL(filePath: "/usr/bin/pmset"), arguments: ["sleepnow"]) } catch {
        self.error = error.localizedDescription
      }
    }
  }

  private func prepare(_ action: @escaping @MainActor () -> Void) {
    setup = Task {
      do {
        installingPython = !(UserDefaults.standard.string(forKey: "pythonEnvironment") ?? "").isEmpty
        if (UserDefaults.standard.string(forKey: "pythonEnvironment") ?? "").isEmpty,
          let package = try RuntimePackage.load(),
          !FileManager.default.isExecutableFile(
            atPath: package.destination.appending(path: "bin/python3").path)
        {
          installationSize = ByteCountFormatter.string(
            fromByteCount: package.size, countStyle: .file)
        }
        let runtime = try await WorkerRuntime.prepare { self.append($0) }
        installationSize = nil
        installingPython = false
        try Task.checkCancellation()
        let worker = Worker(.models, runtime: runtime)
        let result = await worker.run(handle)
        try Task.checkCancellation()
        guard result == 0 else { throw CocoaError(.executableLoad) }
        self.runtime = runtime
        if !unavailable.isEmpty {
          let retry = Array(unavailable)
          unavailable.removeAll()
          Task { await inspect(retry) }
        }
        setup = nil
        action()
      } catch {
        installationSize = nil
        installingPython = false
        setup = nil
        if !Task.isCancelled {
          append(error.localizedDescription)
          showLog = true
          self.error = "Could not prepare the runtime. Check Settings and the log."
        }
      }
    }
  }

  func check() {
    guard validWeights, !busy else { return }
    showLog = true
    append("System check · " + draft.options.modelLabel)
    prepare {
      self.run(
        .check(model: self.draft.options.modelArgument, weights: self.library.weights), kind: .systemCheck)
    }
  }

  func start() {
    guard canStart else { return }
    prepare { self.startPrepared() }
  }

  private func startPrepared() {
    for index in library.jobs.indices where library.jobs[index].status == .failed {
      library.jobs[index].status = .waiting
    }
    next()
  }

  private func next() {
    guard
      let index = library.jobs.firstIndex(where: { $0.status == .waiting || $0.status == .stopped })
    else {
      finishQueue()
      return
    }
    let job = library.jobs[index]
    guard job.request.valid, models.contains(job.request.options.model) else {
      error = "Edit the model or section for \(job.source.lastPathComponent) before starting."
      return
    }
    let output = job.output ?? job.request.destination(for: job.source)
    library.jobs[index].output = output
    library.jobs[index].status = .stopped  // Relaunch must resume the same destination.
    logPaths.formUnion([job.source, output])
    append("\(job.source.lastPathComponent) → \(output.path)")
    let invocation = RestoreInvocation(
      request: job.request, source: job.source, output: output, weights: library.weights)
    run(.restore(invocation), kind: .restore(job.id))
  }

  private func run(_ command: WorkerCommand, kind: Activity.Kind) {
    if !library.weights.isEmpty {
      weightsPaths.insert((library.weights as NSString).expandingTildeInPath)
    }
    guard let runtime else { return }
    let worker = Worker(command, runtime: runtime)
    activity = Activity(kind: kind, worker: worker)
    Task {
      let code = await worker.run(handle)
      guard let finished = activity else { return }
      activity = nil
      append("Exit code \(code)")
      guard let id = finished.kind.jobID,
        let index = library.jobs.firstIndex(where: { $0.id == id })
      else { return }
      let cancelled = finished.phase == .stopping
      library.jobs[index].elapsed = finished.elapsed(at: .now)
      library.jobs[index].status = Job.Status(exitCode: code, stopped: cancelled)
      if !cancelled { next() }
    }
  }

  private func handle(_ event: WorkerEvent) {
    switch event {
    case .log(let line): append(line)
    case .progress(let progress): activity?.progress = progress
    case .watch(let url): activity?.watch = url
    case .download(let prompt):
      if !stopping { activity?.phase = .awaitingDownload(prompt) }
    case .source, .models: break
    }
  }

  func confirmDownload() {
    guard download != nil else { return }
    activity?.phase = .running
    activity?.worker.send(.confirmDownload)
  }

  func togglePause() {
    guard let phase = activity?.phase else { return }
    switch phase {
    case .running:
      activity?.phase = .paused(.now)
      activity?.worker.send(.pause)
    case .paused(let pauseDate):
      activity?.started.addTimeInterval(Date.now.timeIntervalSince(pauseDate))
      activity?.phase = .running
      activity?.worker.send(.resume)
    case .awaitingDownload, .stopping:
      break
    }
  }

  func stop() {
    if let setup {
      setup.cancel()
      return
    }
    if countdown != nil {
      countdown = nil
      return
    }
    guard activity != nil, !stopping else { return }
    if case .paused(let pauseDate) = activity?.phase {
      activity?.started.addTimeInterval(Date.now.timeIntervalSince(pauseDate))
    }
    activity?.phase = .stopping
    activity?.worker.send(.stop)
  }

  func elapsed(at now: Date) -> TimeInterval {
    activity?.elapsed(at: now) ?? 0
  }
}

private struct EditSession {
  let jobID: UUID
  let request: Request
  let files: [URL]
}

private struct Activity {
  enum Kind: Equatable {
    case systemCheck
    case restore(UUID)

    var jobID: UUID? {
      if case .restore(let id) = self { return id }
      return nil
    }
  }

  enum Phase: Equatable {
    case running
    case paused(Date)
    case awaitingDownload(DownloadPrompt)
    case stopping

    var downloadPrompt: DownloadPrompt? {
      if case .awaitingDownload(let prompt) = self { return prompt }
      return nil
    }

    var isPaused: Bool {
      if case .paused = self { return true }
      return false
    }
  }

  let kind: Kind
  let worker: Worker
  var started = Date.now
  var phase = Phase.running
  var progress = RestoreProgress()
  var watch: URL?

  func elapsed(at now: Date) -> TimeInterval {
    if case .paused(let pauseDate) = phase {
      return pauseDate.timeIntervalSince(started)
    }
    return now.timeIntervalSince(started)
  }
}
