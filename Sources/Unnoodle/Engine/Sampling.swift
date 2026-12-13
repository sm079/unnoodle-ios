import Foundation
import NNC

/// Sigma schedules for flow-matching models (sigma 1 is pure noise, 0 the clean image).
/// Each returns `steps` sigmas from noisiest to cleanest, then 0.
enum SigmaSchedule: String, CaseIterable, Codable, Identifiable {
  /// MOSS's: shifted, evenly spaced over the 1000-step training grid, each snapped to the
  /// nearest training sigma (duplicates dropped). For 4 steps at shift 5: 1.0, 0.910,
  /// 0.717, 0.024, 0.
  case snapped
  /// ComfyUI's "simple": `steps` entries taken at even strides, from the end, of a
  /// 1000-entry shifted table.
  case simple

  var id: String { rawValue }

  func sigmas(steps: Int, shift: Double) -> [Double] {
    switch self {
    case .snapped: return Self.snappedSigmas(steps: steps, shift: shift)
    case .simple: return Self.simpleSigmas(steps: steps, shift: shift)
    }
  }

  private static func snappedSigmas(steps: Int, shift: Double) -> [Double] {
    let total = 1_000.0
    func grid(_ count: Int, _ shift: Double) -> [Double] {
      let lower = shift / (total + shift - 1)
      return (0..<count).map { i in
        let v = count == 1 ? 1 : 1 + (lower - 1) * Double(i) / Double(count - 1)
        return shift * v / (1 + (shift - 1) * v)
      }
    }
    let training = grid(Int(total), 1).reversed() as [Double]  // ascending
    var snapped: [Double] = []
    for sigma in grid(steps, shift) {
      var upper = training.firstIndex { $0 >= sigma } ?? training.count - 1
      upper = min(upper, training.count - 1)
      let lower = max(upper - 1, 0)
      let nearest =
        abs(sigma - training[lower]) <= abs(training[upper] - sigma)
        ? training[lower] : training[upper]
      if snapped.last != nearest { snapped.append(nearest) }
    }
    return snapped + [0]
  }

  private static func simpleSigmas(steps: Int, shift: Double) -> [Double] {
    let table = (1...1_000).map { i -> Double in
      let t = Double(i) / 1_000
      return shift * t / (1 + (shift - 1) * t)
    }
    let stride = 1_000 / Double(steps)
    return (0..<steps).map { Double(Float(table[table.count - 1 - Int(Double($0) * stride)])) } + [0]
  }
}

/// How each step moves the latents. Only Euler so far.
enum Sampler: String, CaseIterable, Codable, Identifiable {
  /// Flow-matching Euler: x += (next sigma - sigma) * velocity.
  case euler
  var id: String { rawValue }
}

/// Everything a sampling run takes besides the model and its inputs.
struct SamplerSettings: Codable, Equatable {
  var sampler = Sampler.euler
  var scheduler: SigmaSchedule
  var steps: Int
  var shift: Double
  var seed: UInt64 = .random(in: 0..<1_000_000)

  var sigmas: [Double] { scheduler.sigmas(steps: steps, shift: shift) }

  var summary: String {
    "\(sampler.rawValue), \(scheduler.rawValue) schedule, shift \(shift.formatted()), \(steps) steps, seed \(seed)"
  }
}

enum Sampling {
  /// Standard normal noise for `count` values, scaled by `sigma`.
  static func noise(count: Int, seed: UInt64, sigma: Double = 1) -> [Float] {
    var rng = SeededGaussian(seed: seed)
    let s = Float(sigma)
    return (0..<count).map { _ in Float(rng.next()) * s }
  }

  /// One sampler step from `sigma` to `next`, given the model's velocity prediction.
  static func step(
    _ x: inout [Float], velocity: [Float], from sigma: Double, to next: Double, sampler: Sampler
  ) {
    switch sampler {
    case .euler:
      let dt = Float(next - sigma)
      for i in 0..<x.count { x[i] += dt * velocity[i] }
    }
  }

  /// As `step`, with the velocity in a half-precision tensor.
  static func step(
    _ x: inout [Float], velocity: Tensor<Float16>, from sigma: Double, to next: Double, sampler: Sampler
  ) {
    step(&x, velocity: Parity.floats(velocity), from: sigma, to: next, sampler: sampler)
  }
}

/// Deterministic standard normal samples (SplitMix64 + Box-Muller).
struct SeededGaussian {
  private var state: UInt64
  private var spare: Double?

  init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }

  private mutating func uniform() -> Double {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    z ^= z >> 31
    return (Double(z >> 11) + 0.5) / Double(1 << 53)
  }

  mutating func next() -> Double {
    if let spare {
      self.spare = nil
      return spare
    }
    let r = (-2 * log(uniform())).squareRoot()
    let theta = 2 * Double.pi * uniform()
    spare = r * sin(theta)
    return r * cos(theta)
  }
}
