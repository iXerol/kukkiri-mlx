import SwiftUI

struct RestoreForm: View {
  @Bindable var queue: RestoreQueue
  let onSubmit: () -> Void
  @State private var expanded = false

  var body: some View {
    Form {
      if queue.editing != nil { Text("Edit Restore").font(.headline) }
      SourcesView(queue: queue)
      Section {
        DirectoryField(
          title: "Output folder", placeholder: "Same as source", path: $queue.draft.directory
        )
        .help(
          "Choose where to save restored videos. Leave the field blank to save beside each original."
        )
        Picker("Model", selection: $queue.draft.options.model) {
          ForEach(queue.models.isEmpty ? [queue.draft.options.model] : queue.models, id: \.self) {
            Text($0)
          }
        }
        .help("Choose the model that will restore this video.")
        DisclosureGroup("Restore Options", isExpanded: $expanded) {
          OptionsView(request: $queue.draft, capabilities: queue.capabilities)
        }
        .disclosureGroupStyle(OptionDisclosureStyle())
      }
      HStack {
        ProfileMenu(queue: queue)
        Spacer()
        if queue.editing != nil {
          Button("Cancel", action: queue.cancelEdit).keyboardShortcut(.cancelAction)
        }
        Button(LocalizedStringKey(queue.editing == nil ? "Add to Queue" : "Save Changes")) {
          queue.submit()
          onSubmit()
        }
        .keyboardShortcut(.defaultAction)
        .disabled(
          queue.files.isEmpty || queue.importing || !queue.draft.valid
            || !queue.models.contains(queue.draft.options.model))
      }
    }
    .formStyle(.grouped)
  }
}
