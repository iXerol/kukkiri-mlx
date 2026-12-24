import SwiftUI

struct ProfileMenu: View {
  let queue: RestoreQueue
  @State private var saving = false
  @State private var name = ""

  var body: some View {
    let names = queue.library.profiles.keys.sorted()
    Menu("Profiles") {
      Button("Default Options") { queue.draft.options = Options() }
      ForEach(names, id: \.self) { key in
        Button(key) {
          if let options = queue.library.profiles[key] { queue.draft.options = options }
        }
      }
      Divider()
      Button("Save Profile…") {
        name = ""
        saving = true
      }
      if !names.isEmpty {
        Menu("Delete Profile") {
          ForEach(names, id: \.self) { key in
            Button(key, role: .destructive) { queue.library.profiles[key] = nil }
          }
        }
      }
    }
    .fixedSize()
    .alert("Save Restore Options", isPresented: $saving) {
      TextField("Profile name", text: $name)
      Button("Cancel", role: .cancel) {}
      Button(LocalizedStringKey(names.contains(name) ? "Replace" : "Save")) {
        queue.library.profiles[name] = queue.draft.options
      }
      .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }
  }
}
