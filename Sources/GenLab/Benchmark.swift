import Foundation
import NNC
import os

/// Times the work of one MOSS-Image transformer block (4 projections + attention)
/// on the GPU via s4nnc, across engine settings, resolutions and sustained load.
///
/// MOSS-Image: width 3072, 24 heads of 128, FFN 8192 (fused up+gate), 42 blocks,
/// one token per 16x16 pixels, followed by the text tokens.
enum Benchmark {
  static let textTokens = 256
  static let width = 3072
  static let ffn = 8192
  static let heads = 24
  static let headDim = 128
  static let blocks = 42

  static func run(log: @escaping (String) -> Void) {
    log(deviceSummary())
    log("GPUs visible to NNC: \(DeviceKind.GPUs.count)")
    guard DeviceKind.GPUs.count > 0 else {
      log("No GPU device; stopping.")
      return
    }
    let graph = DynamicGraph()
    let defaultFlags = DynamicGraph.flags
    graph.withNoGrad {
      let block1024 = Block(graph: graph, tokens: tokens(side: 1024))

      log("")
      log("== Engine settings at 1024x1024 (ms per block)")
      let settings: [(String, DynamicGraph.EnableBits)] = [
        ("default", []),
        ("no neural accel", [.disableMFANeuralAccelerators]),
        ("no ANE hybrid", [.disableMFAAppleNeuralEngine, .disableMFAAppleNeuralEngineAndGpu]),
        ("no MFA (MPS)", [.disableMFA]),
      ]
      for (name, extra) in settings {
        DynamicGraph.flags = defaultFlags.union(extra)
        log(block1024.measure(name: name, iterations: 5))
      }
      DynamicGraph.flags = defaultFlags

      log("")
      log("== Resolution (default settings)")
      for side in [512, 768] {
        let block = Block(graph: graph, tokens: tokens(side: side))
        log(block.measure(name: "\(side)x\(side)", iterations: 5))
      }
      log(block1024.measure(name: "1024x1024", iterations: 5))

      log("")
      log("== Sustained 1024x1024 for 60 s (ms per block)")
      let start = DispatchTime.now().uptimeNanoseconds
      var window: [Double] = []
      var windowStart = start
      while true {
        let t0 = DispatchTime.now().uptimeNanoseconds
        block1024.runOnce()
        let t1 = DispatchTime.now().uptimeNanoseconds
        window.append(Double(t1 - t0) / 1e6)
        if t1 - windowStart >= 10_000_000_000 {
          let mean = window.reduce(0, +) / Double(window.count)
          let elapsed = Int((t1 - start) / 1_000_000_000)
          log("t=\(elapsed)s  \(fmt(mean)) ms/block  thermal: \(thermalState())")
          window.removeAll()
          windowStart = t1
        }
        if t1 - start >= 60_000_000_000 { break }
      }
    }
    log("")
    log("Available memory after run: \(mb(os_proc_available_memory())) MB")
    log("Done.")
  }

  static func tokens(side: Int) -> Int { (side / 16) * (side / 16) + textTokens }

  /// Weights and activations for one block at a given sequence length.
  struct Block {
    let tokens: Int
    let x: DynamicGraph.Tensor<Float16>
    let hidden: DynamicGraph.Tensor<Float16>
    let weights: [(name: String, w: DynamicGraph.Tensor<Float16>, input: Int)]
    let q, k, v: DynamicGraph.Tensor<Float16>
    let sdpa: ScaledDotProductAttention

    init(graph: DynamicGraph, tokens: Int) {
      self.tokens = tokens
      x = graph.variable(.GPU(0), .NC(tokens, width), of: Float16.self)
      hidden = graph.variable(.GPU(0), .NC(tokens, ffn), of: Float16.self)
      x.full(0.01)
      hidden.full(0.01)
      var weights: [(String, DynamicGraph.Tensor<Float16>, Int)] = []
      for (name, n, k) in [
        ("qkv", 3 * width, width), ("out", width, width),
        ("ffn up+gate", 2 * ffn, width), ("ffn down", width, ffn),
      ] {
        let w = graph.variable(.GPU(0), .NC(n, k), of: Float16.self)
        w.full(0.01)
        weights.append((name, w, k))
      }
      self.weights = weights
      q = graph.variable(.GPU(0), .NHWC(1, tokens, heads, headDim), of: Float16.self)
      k = graph.variable(.GPU(0), .NHWC(1, tokens, heads, headDim), of: Float16.self)
      v = graph.variable(.GPU(0), .NHWC(1, tokens, heads, headDim), of: Float16.self)
      q.full(0.01)
      k.full(0.01)
      v.full(0.01)
      sdpa = ScaledDotProductAttention(scale: 1.0 / Float(headDim).squareRoot())
    }

    private func gemm(_ index: Int) -> DynamicGraph.Tensor<Float16> {
      let entry = weights[index]
      return Functional.matmul(
        left: entry.input == width ? x : hidden, right: entry.w, rightTranspose: (0, 1))
    }

    private func attention() -> DynamicGraph.Tensor<Float16> {
      sdpa(queries: q, keys: k, values: v)
    }

    /// One block's worth of work, waited for.
    func runOnce() {
      var last: DynamicGraph.Tensor<Float16>? = nil
      for i in weights.indices { last = gemm(i) }
      last = attention()
      last?.joined()
    }

    func measure(name: String, iterations: Int) -> String {
      var parts: [String] = []
      var total = 0.0
      for i in weights.indices {
        let ms = time(iterations: iterations) { gemm(i) }
        total += ms
        parts.append("\(weights[i].name) \(fmt(ms))")
      }
      let ms = time(iterations: iterations) { attention() }
      total += ms
      parts.append("attn \(fmt(ms))")
      let stepSeconds = total * Double(blocks) / 1e3
      return "\(name.padding(toLength: 16, withPad: " ", startingAt: 0)) "
        + "\(fmt(total)) ms/block, ~\(String(format: "%.1f", stepSeconds)) s/step"
        + "  [\(parts.joined(separator: ", "))]"
    }

    /// Mean milliseconds per call after a warm-up call, waiting for the GPU.
    private func time(iterations: Int, _ body: () -> DynamicGraph.Tensor<Float16>) -> Double {
      body().joined()
      let start = DispatchTime.now().uptimeNanoseconds
      var last: DynamicGraph.Tensor<Float16>? = nil
      for _ in 0..<iterations { last = body() }
      last?.joined()
      let end = DispatchTime.now().uptimeNanoseconds
      return Double(end - start) / 1e6 / Double(iterations)
    }
  }

  static func fmt(_ ms: Double) -> String { String(format: "%.1f", ms) }

  private static func mb(_ bytes: Int) -> Int { bytes / 1_048_576 }

  private static func thermalState() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
  }

  private static func deviceSummary() -> String {
    var info = utsname()
    uname(&info)
    let machine = withUnsafeBytes(of: &info.machine) { raw in
      String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
    let process = ProcessInfo.processInfo
    return """
      Device: \(machine), iOS \(process.operatingSystemVersionString)
      Physical memory: \(mb(Int(process.physicalMemory))) MB, \
      available to app: \(mb(os_proc_available_memory())) MB
      Thermal: \(thermalState()), low power: \(process.isLowPowerModeEnabled)
      """
  }
}
