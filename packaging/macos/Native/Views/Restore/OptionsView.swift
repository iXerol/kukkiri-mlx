import SwiftUI

struct OptionsView: View {
  @Binding var request: Request
  let capabilities: VideoCapabilities
  @State private var showsDetection = true
  @State private var showsLTX = true
  @State private var showsOutput = true
  @State private var showsLimits = true

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      DisclosureGroup("Clip and Detection", isExpanded: $showsDetection) {
        DetectionOptionsView(request: $request)
          .padding(.vertical, 8)
      }
      if request.options.usesLTX {
        DisclosureGroup("LTX Restoration", isExpanded: $showsLTX) {
          LTXOptionsView(options: $request.options, enabled: capabilities.highRate)
            .padding(.vertical, 8)
        }
      }
      DisclosureGroup("Output and Export", isExpanded: $showsOutput) {
        OutputOptionsView(
          options: $request.options, allowsPatch: capabilities.apply(to: request).allowsPatch,
          canScale: capabilities.scale && request.options.vr == .flat
        )
        .padding(.vertical, 8)
      }
      DisclosureGroup("Resource Limits", isExpanded: $showsLimits) {
        ResourceLimitsView(options: $request.options)
          .padding(.vertical, 8)
      }
      HardwareDetails()
    }
    .disclosureGroupStyle(OptionDisclosureStyle())
    .padding(.vertical, 8)
  }
}

private struct OptionRow<Control: View>: View {
  let title: LocalizedStringKey
  let help: LocalizedStringKey
  @ViewBuilder let control: () -> Control

  var body: some View {
    HStack(spacing: 12) {
      Text(title)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)

      control()
        .labelsHidden()
        .accessibilityLabel(Text(title))
        .accessibilityHint(Text(help))
        .frame(width: 142, alignment: .trailing)

      OptionHelpButton(title: title, detail: help)
    }
    .frame(maxWidth: 400)
    .frame(maxWidth: .infinity)
  }
}

private struct ClipTimeField: View {
  let title: LocalizedStringKey
  let help: LocalizedStringKey
  let prompt: LocalizedStringKey
  @Binding var text: String
  let error: LocalizedStringKey?

  var body: some View {
    VStack(spacing: 4) {
      OptionRow(title: title, help: help) {
        TextField(title, text: $text, prompt: Text(prompt))
          .multilineTextAlignment(.trailing)
          .monospacedDigit()
          .overlay {
            if error != nil {
              RoundedRectangle(cornerRadius: 5).stroke(.red).allowsHitTesting(false)
            }
          }
      }
      if let error {
        Text(error)
          .font(.caption)
          .foregroundStyle(.red)
          .multilineTextAlignment(.trailing)
          .fixedSize(horizontal: false, vertical: true)
          .frame(maxWidth: 364, alignment: .trailing)
          .padding(.trailing, 36)
      }
    }
  }
}

private struct DetectionOptionsView: View {
  @Binding var request: Request

  private static let formatError: LocalizedStringKey =
    "Use seconds, MM:SS or HH:MM:SS with up to three decimal places. Minutes and seconds after a colon must be below 60."

  private var endError: LocalizedStringKey? {
    guard !request.end.isEmpty else { return nil }
    guard let end = request.endTime else { return Self.formatError }
    if let start = request.startTime, end <= start {
      return "End time must be later than start time."
    }
    return nil
  }

  var body: some View {
    VStack(spacing: 12) {
      ClipTimeField(
        title: "Start time",
        help:
          "Enter seconds, MM:SS or HH:MM:SS. Restoration starts with the first frame at or after this time.",
        prompt: "00:00:00", text: $request.start,
        error: request.startTime == nil ? Self.formatError : nil
      )
      ClipTimeField(
        title: "End time",
        help:
          "Enter a time in the original video. Frames at or after this time are excluded. Leave blank to restore through the end.",
        prompt: "Until the end", text: $request.end, error: endError
      )
      OptionRow(
        title: "Detection sensitivity",
        help:
          "Use High to catch faint mosaics. Use Low if the detector flags areas without mosaics."
      ) {
        Picker("Detection sensitivity", selection: $request.options.sensitivity) {
          ForEach(Sensitivity.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
        }
      }
      OptionRow(
        title: "Source layout",
        help:
          "Use Flat for regular video. For side-by-side VR, choose the layout that matches the source."
      ) {
        Picker("Source layout", selection: $request.options.vr) {
          ForEach(VideoFormat.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
        }
        .disabled(request.options.usesMPS)
      }
      OptionRow(
        title: "Skip initial mosaic check",
        help:
          "Process the video even if the initial check finds no mosaics. Mosaic detection still runs during restoration."
      ) {
        Toggle("Skip initial mosaic check", isOn: $request.options.skipCheck)
      }
    }
  }
}

private struct LTXOptionsView: View {
  @Binding var options: Options
  let enabled: Bool

  var body: some View {
    VStack(spacing: 12) {
      OptionRow(
        title: "LTX backend",
        help: "MPS requires 64 GB of unified memory and a flat video. MLX supports VR."
      ) {
        Picker("LTX backend", selection: Binding(
          get: { options.ltxBackend ?? .mlx },
          set: { options.ltxBackend = $0 }
        )) {
          Text("MLX").tag(LTXBackend.mlx)
          Text("MPS").tag(LTXBackend.mps)
            .disabled(ProcessInfo.processInfo.physicalMemory < 64 * (1 << 30) || options.vr != .flat)
        }
        .labelsHidden()
      }
      if options.usesMPS && ProcessInfo.processInfo.physicalMemory < 64 * (1 << 30) {
        Text("MPS requires 64 GB of unified memory. Choose MLX on this Mac.")
          .foregroundStyle(.secondary)
      }
      OptionRow(
        title: "LTX strength",
        help:
          "1.0 suits most videos. If restored areas contain unwanted shapes or details, try 0.7. For kiyo-ltx-v1, a non-default value requires a 1.3 GB adapter download if it is not already present. Versions v1.1 and v1.2 include their adapter in the model weights."
      ) {
        HStack(spacing: 8) {
          Text(options.strength, format: .number.precision(.fractionLength(2)))
            .monospacedDigit()
            .accessibilityHidden(true)
          Stepper("LTX strength", value: $options.strength, in: 0...3, step: 0.05)
            .accessibilityValue(
              Text(options.strength, format: .number.precision(.fractionLength(2))))
        }
        .fixedSize()
      }
      OptionRow(
        title: "Minimum area height",
        help:
          "Areas smaller than this percentage of the picture height use kiyo, and larger areas use kiyo-ltx. Lower values may improve small areas but take longer. The default is 9%."
      ) {
        HStack(spacing: 8) {
          Text(options.minimum, format: .percent.scale(1))
            .monospacedDigit()
            .accessibilityHidden(true)
          Stepper("Minimum area height", value: $options.minimum, in: 0...100)
            .accessibilityValue(Text(options.minimum, format: .percent.scale(1)))
        }
        .fixedSize()
      }
      OptionRow(
        title: "Keep frame rates above 30 fps",
        help: "Keep the full frame rate for videos above 30 fps. This makes kiyo-ltx slower."
      ) {
        Toggle(
          "Keep frame rates above 30 fps", isOn: enabled ? $options.fullRate : .constant(false)
        )
        .disabled(!enabled)
      }
    }
  }
}

private struct OutputOptionsView: View {
  @Binding var options: Options
  let allowsPatch: Bool
  let canScale: Bool

  var body: some View {
    VStack(spacing: 12) {
      OptionRow(
        title: "Video codec",
        help: "H.264 works with more players. HEVC can give similar quality with a smaller file."
      ) {
        Picker("Video codec", selection: $options.codec) {
          ForEach(Codec.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
        }
      }
      OptionRow(
        title: "Output quality",
        help:
          "Choose a smaller file or spend more space to preserve detail. Same as source uses the source as a guide."
      ) {
        Picker("Output quality", selection: $options.quality) {
          ForEach(Quality.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
        }
      }
      OptionRow(
        title: "Limit to 1080p",
        help: "Scale down videos larger than 1080p to reduce processing time and memory use."
      ) {
        Toggle("Limit to 1080p", isOn: canScale ? $options.limit : .constant(false))
          .disabled(!canScale)
      }
      OptionRow(
        title: "Save comparison previews",
        help: "Save up to three short side-by-side clips showing the original and restored video."
      ) {
        Toggle("Save comparison previews", isOn: $options.previews)
      }
      OptionRow(
        title: "Write patch file (alpha)",
        help: allowsPatch
          ? "Save the changes in a patch file. With the original video, kukkiri apply can reconstruct the result without a GPU. The alpha format may change."
          : "Patch files require a full-length, non-VR video with 1080p scaling turned off."
      ) {
        Toggle("Write patch file (alpha)", isOn: $options.patch)
          .disabled(!allowsPatch)
      }
    }
  }
}

private struct ResourceLimitsView: View {
  @Binding var options: Options

  var body: some View {
    VStack(spacing: 12) {
      OptionRow(
        title: "Unified memory",
        help:
          "Choose a total memory budget. Kukkiri allows 6 GB for system overhead and reserves space for video frames. MPS and MLX share the remaining Metal budget. Automatic uses the system recommendation."
      ) {
        MemoryBudgetPicker(selection: $options.memoryBudget)
      }
      OptionRow(
        title: "GPU time",
        help: "Limit GPU usage to leave time for other apps. Lower values make restoration slower."
      ) {
        Picker("GPU time", selection: $options.gpuTime) {
          ForEach(GPUTime.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
        }
      }
    }
  }
}

private struct MemoryBudgetPicker: View {
  @Binding var selection: Int?

  private let choices = Hardware.current.budgets

  var body: some View {
    Picker(
      "Unified memory",
      selection: Binding(
        get: { selection.flatMap { choices.contains($0) ? $0 : nil } },
        set: { selection = $0 }
      )
    ) {
      Text("Automatic").tag(nil as Int?)
      ForEach(choices, id: \.self) { Text("\($0) GB").tag(Optional($0)) }
    }
    .disabled(choices.isEmpty)
  }
}
