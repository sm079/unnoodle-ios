import Foundation
import NNC

/// Compares on-device results with reference tensors computed on the PC (any model's
/// check): relative L2 error, largest absolute difference and non-finite values.
enum Parity {
  static func floats(_ tensor: Tensor<Float16>) -> [Float] {
    tensor.withUnsafeBytes { raw in raw.bindMemory(to: Float16.self).map { Float($0) } }
  }

  /// One report line for `actual` against `expected` (same element order).
  static func compare(_ label: String, _ actual: [Float], _ expected: [Float]) -> String {
    var diff = 0.0
    var norm = 0.0
    var maxAbs = 0.0
    var nonFinite = 0
    let count = min(actual.count, expected.count)
    for i in 0..<count {
      let a = Double(actual[i])
      guard a.isFinite else {
        nonFinite += 1
        continue
      }
      let d = a - Double(expected[i])
      diff += d * d
      norm += Double(expected[i]) * Double(expected[i])
      maxAbs = max(maxAbs, abs(d))
    }
    let sizeNote = actual.count == expected.count ? "" : " (sizes \(actual.count) vs \(expected.count))"
    let verdict =
      nonFinite > 0
      ? "NaN/Inf: \(nonFinite)" : String(format: "rel.err %.4f", (diff / max(norm, 1e-30)).squareRoot())
    return "\(label.padding(toLength: 22, withPad: " ", startingAt: 0)) \(verdict)  max|d| "
      + String(format: "%.3g", maxAbs) + sizeNote
  }

  static func compare(_ label: String, _ actual: Tensor<Float16>, _ expected: [Float]) -> String {
    compare(label, floats(actual), expected)
  }
}
