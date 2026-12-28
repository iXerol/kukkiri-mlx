import Foundation
import Metal

struct Hardware {
  static let current = Hardware()
  let name: String
  let family: String
  let memory: Int
  let recommended: Int
  let budgets: [Int]

  private init() {
    let device = MTLCreateSystemDefaultDevice()
    name = device?.name ?? "—"
    // Probe Metal's consecutive Apple family IDs even on SDKs without the newest names.
    let supported = (6...11).reversed().first { number in
      guard let family = MTLGPUFamily(rawValue: MTLGPUFamily.apple1.rawValue + number - 1)
      else { return false }
      return device?.supportsFamily(family) == true
    }
    if let supported {
      family = "Apple \(supported)"
    } else {
      family = "—"
    }
    memory = Int(ProcessInfo.processInfo.physicalMemory >> 30)
    recommended = Int((device?.recommendedMaxWorkingSetSize ?? 0) >> 30)
    // The backend reserves 6 GiB before applying the Metal working set ceiling.
    let maximum = min(memory - 1, recommended > 0 ? recommended + 6 : memory - 1)
    var choices = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384].filter { $0 <= maximum }
    if maximum >= 16, choices.last != maximum { choices.append(maximum) }
    budgets = choices
  }
}
