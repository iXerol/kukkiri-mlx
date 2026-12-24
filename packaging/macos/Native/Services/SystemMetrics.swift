import Darwin
import Foundation
import IOKit

struct SystemMetrics: Sendable {
  let gpu: Int?
  let memoryUsed: UInt64?
  let memoryTotal: UInt64
  let diskFree: Int64?
  let diskTotal: Int64?

  static func read(at url: URL) -> Self {
    var iterator: io_iterator_t = 0
    var gpu: Int?
    if IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &iterator) == KERN_SUCCESS {
      defer { IOObjectRelease(iterator) }
      var service = IOIteratorNext(iterator)
      while service != 0 {
        defer { IOObjectRelease(service); service = IOIteratorNext(iterator) }
        if let stats = IORegistryEntryCreateCFProperty(service, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? [String: Any],
          let value = stats["Device Utilization %"] as? NSNumber {
          gpu = max(gpu ?? 0, value.intValue)
        }
      }
    }

    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &stats) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
      }
    }
    let used: UInt64? = result == KERN_SUCCESS
      ? (UInt64(stats.active_count) + UInt64(stats.wire_count) + UInt64(stats.compressor_page_count)) * UInt64(getpagesize())
      : nil
    let values = try? url.resourceValues(forKeys: [
      .volumeAvailableCapacityForImportantUsageKey, .volumeTotalCapacityKey,
    ])
    return Self(gpu: gpu, memoryUsed: used, memoryTotal: ProcessInfo.processInfo.physicalMemory,
      diskFree: values?.volumeAvailableCapacityForImportantUsage,
      diskTotal: values?.volumeTotalCapacity.map(Int64.init))
  }
}
