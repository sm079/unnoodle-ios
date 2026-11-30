import Foundation
import NNC
import os

/// Times the kernels that dominate a MOSS-Image denoising step at 1024x1024:
/// 4096 image tokens (+ text tokens), model width 3072, 24 heads of 128, FFN 8192.
enum Benchmark {
  static let imageTokens = 4096
  static let textTokens = 256
  static let width = 3072
  static let ffn = 8192
  static let heads = 24
  static let headDim = 128

  static func run(log: @escaping (String) -> Void) {
    log(deviceSummary())
    let graph = DynamicGraph()
    log("GPUs visible to NNC: \(DeviceKind.GPUs.count)")
    guard DeviceKind.GPUs.count > 0 else {
      log("No GPU device; stopping.")
      return
    }
    let tokens = imageTokens + textTokens
    graph.withNoGrad {
      log("")
      log("== FP16 GEMM, M=\(tokens) (ms per call, TFLOPS)")
      let gemms: [(String, Int, Int)] = [
        ("qkv", width, 3 * width),
        ("out", width, width),
        ("ffn up+gate", width, 2 * ffn),
        ("ffn down", ffn, width),
      ]
      for (name, k, n) in gemms {
        let a = graph.variable(.GPU(0), .NC(tokens, k), of: Float16.self)
        let w = graph.variable(.GPU(0), .NC(n, k), of: Float16.self)
        a.full(0.01)
        w.full(0.01)
        let ms = time(iterations: 10) {
          Functional.matmul(left: a, right: w, rightTranspose: (0, 1))
        }
        let flops = 2.0 * Double(tokens) * Double(k) * Double(n)
        log(line(name, ms: ms, flops: flops))
      }

      log("")
      log("== Attention (MFA), L=\(tokens), H=\(heads), D=\(headDim)")
      let q = graph.variable(.GPU(0), .NHWC(1, tokens, heads, headDim), of: Float16.self)
      let k = graph.variable(.GPU(0), .NHWC(1, tokens, heads, headDim), of: Float16.self)
      let v = graph.variable(.GPU(0), .NHWC(1, tokens, heads, headDim), of: Float16.self)
      q.full(0.01)
      k.full(0.01)
      v.full(0.01)
      let sdpa = ScaledDotProductAttention(scale: 1.0 / Float(headDim).squareRoot())
      let ms = time(iterations: 5) { sdpa(queries: q, keys: k, values: v) }
      let flops = 4.0 * Double(tokens) * Double(tokens) * Double(heads) * Double(headDim)
      log(line("sdpa", ms: ms, flops: flops))

      // One transformer block is ~ qkv + out + ffn up + ffn down + attention;
      // 42 blocks per step gives a rough per-step floor before overheads.
      log("")
      log("Estimate: see per-op rows; per step ≈ 42 × (sum of rows).")
    }
    log("")
    log("Available memory after run: \(mb(os_proc_available_memory())) MB")
    log("Done.")
  }

  /// Runs `body` once to warm up (kernel compilation), then `iterations` times,
  /// and returns mean milliseconds per call, waiting for the GPU to finish.
  private static func time(
    iterations: Int, _ body: () -> DynamicGraph.Tensor<Float16>
  ) -> Double {
    body().joined()
    let start = DispatchTime.now().uptimeNanoseconds
    var outputs: [DynamicGraph.Tensor<Float16>] = []
    for _ in 0..<iterations {
      outputs.append(body())
    }
    for output in outputs { output.joined() }
    let end = DispatchTime.now().uptimeNanoseconds
    return Double(end - start) / 1e6 / Double(iterations)
  }

  private static func line(_ name: String, ms: Double, flops: Double) -> String {
    let tflops = flops / (ms / 1e3) / 1e12
    let padded = name.padding(toLength: 14, withPad: " ", startingAt: 0)
    return "\(padded) \(String(format: "%8.2f", ms)) ms  \(String(format: "%5.2f", tflops)) TFLOPS"
  }

  private static func mb(_ bytes: Int) -> Int { bytes / 1_048_576 }

  private static func deviceSummary() -> String {
    var info = utsname()
    uname(&info)
    let machine = withUnsafeBytes(of: &info.machine) { raw in
      String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
    let process = ProcessInfo.processInfo
    let thermal: String
    switch process.thermalState {
    case .nominal: thermal = "nominal"
    case .fair: thermal = "fair"
    case .serious: thermal = "serious"
    case .critical: thermal = "critical"
    @unknown default: thermal = "unknown"
    }
    return """
      Device: \(machine), iOS \(process.operatingSystemVersionString)
      Physical memory: \(mb(Int(process.physicalMemory))) MB, \
      available to app: \(mb(os_proc_available_memory())) MB
      Thermal: \(thermal), low power: \(process.isLowPowerModeEnabled)
      """
  }
}
