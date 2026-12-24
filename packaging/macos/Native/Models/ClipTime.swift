import Foundation

/// Matches the millisecond resolution of FFmpeg section arguments.
struct ClipTime: Comparable {
  let milliseconds: Int64

  init?(_ text: String) {
    guard text.wholeMatch(of: /[0-9]{1,9}(?::[0-5]?[0-9]){0,2}(?:\.[0-9]{1,3})?/) != nil else {
      return nil
    }
    let parts = text.split(separator: ".")
    let seconds = parts[0].split(separator: ":").reduce(Int64(0)) { $0 * 60 + Int64($1)! }
    let fraction = parts.count == 2 ? Int64((parts[1] + "000").prefix(3))! : 0
    milliseconds = seconds * 1000 + fraction
  }

  static func < (lhs: Self, rhs: Self) -> Bool { lhs.milliseconds < rhs.milliseconds }

  static func seconds(_ milliseconds: Int64) -> String {
    let whole = String(milliseconds / 1000)
    let remainder = milliseconds % 1000
    guard remainder != 0 else { return whole }
    var digits = String(1000 + remainder).dropFirst()
    while digits.last == "0" { digits.removeLast() }
    return whole + "." + digits
  }
}
