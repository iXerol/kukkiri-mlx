import SwiftUI

@main
struct KukkiriApp: App {
  @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
  @State private var queue = RestoreQueue()
  @AppStorage("language") private var language = ""

  private var locale: Locale {
    AppLocalization.locale(for: language)
  }

  init() {
    if UserDefaults.standard.object(forKey: "language") == nil,
      let previous = UserDefaults(suiteName: "com.kukkiri.kukkiri")?.string(forKey: "language"),
      !previous.isEmpty
    {
      UserDefaults.standard.set(previous, forKey: "language")
    }
    // A CI runner may never activate the window or start its view tasks.
    if CommandLine.arguments.contains("--smoke-test") {
      Task { @MainActor in
        let queue = RestoreQueue()
        await queue.loadModels()
        do {
          let runtime = try await WorkerRuntime.prepare()
          var catalog = [String]()
          let status = await Worker(.models, runtime: runtime).run { event in
            if case .models(let models) = event { catalog = models }
            if case .log(let line) = event { print(line) }
          }
          guard status == 0, catalog == queue.models else { exit(1) }
        } catch {
          print(error)
          exit(1)
        }
        let host = NSHostingView(rootView: ContentView(queue: queue))
        host.frame.size = NSSize(width: 910, height: 590)
        host.layoutSubtreeIfNeeded()
        let required = ["kiyo-ltx-v1", "kiyo-ltx-v1.1", "kiyo-ltx-v1.2"]
        if !required.allSatisfy(queue.models.contains) {
          print(queue.log)
          exit(1)
        }
        exit(0)
      }
    }
  }

  var body: some Scene {
    Window("Kukkiri MLX", id: "main") {
      ContentView(queue: queue)
        .environment(\.locale, locale)
        .task {
          delegate.queue = queue
          if !CommandLine.arguments.contains("--smoke-test") { await queue.loadModels() }
        }
    }
    .defaultSize(width: 910, height: 590)
    .windowResizability(.contentMinSize)
    Settings { SettingsView(queue: queue).environment(\.locale, locale) }
  }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
  weak var queue: RestoreQueue?

  func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
    guard let queue, queue.busy else { return .terminateNow }
    if queue.countdown != nil {
      queue.countdown = nil
      return .terminateNow
    }
    let alert = NSAlert()
    let selected = UserDefaults.standard.string(forKey: "language") ?? ""
    let locale = AppLocalization.locale(for: selected)
    let bundle = AppLocalization.bundle(for: locale)
    alert.messageText = String(
      localized: "Stop processing and quit?", bundle: bundle, locale: locale)
    alert.informativeText = String(
      localized: "The queue and available checkpoints will be kept.", bundle: bundle, locale: locale
    )
    alert.addButton(withTitle: String(localized: "Keep Running", bundle: bundle, locale: locale))
    alert.addButton(withTitle: String(localized: "Stop and Quit", bundle: bundle, locale: locale))
    guard alert.runModal() == .alertSecondButtonReturn else { return .terminateCancel }
    queue.stop()
    Task {
      while queue.busy { try? await Task.sleep(for: .milliseconds(100)) }
      sender.reply(toApplicationShouldTerminate: true)
    }
    return .terminateLater
  }
}
