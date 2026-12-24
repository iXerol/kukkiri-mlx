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
    let families: [MTLGPUFamily] = [.apple11, .apple10, .apple9, .apple8, .apple7, .apple6]
    if let supported = families.first(where: { device?.supportsFamily($0) == true }) {
      family = "Apple \(supported.rawValue - MTLGPUFamily.apple1.rawValue + 1)"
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
