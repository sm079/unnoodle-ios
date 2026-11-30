import Foundation
import NNC

/// Compares weight formats on MOSS-Image's largest projection (FFN up+gate,
/// 4352 tokens x 3072 -> 16384 at 1024x1024): speed, error against FP16, size,
/// and the on-device time to quantize. Weights go through an s4nnc store and are
/// read back still quantized (`.jit`), as model loading will do.
enum QuantBenchmark {
  static let tokens = 64 * 64 + 256
  static let inFeatures = 3072
  static let outFeatures = 16384

  struct Variant {
    let name: String
    let codec: DynamicGraph.Store.Codec
    let flags: Functional.GEMMFlag
    /// Storage bits per weight, including scales.
    let bits: Double
  }

  static let variants: [Variant] = [
    Variant(name: "fp16", codec: [], flags: [], bits: 16),
    Variant(name: "int8", codec: .i8x, flags: [], bits: 8),
    Variant(name: "int8 a8", codec: .i8x, flags: .Int8, bits: 8),
    Variant(name: "q6k h256", codec: .i8x([.q6k, .hadamard256]), flags: [], bits: 6.5625),
    Variant(name: "q4k h256", codec: .i8x([.q4k, .hadamard256]), flags: [], bits: 4.5),
    Variant(name: "q4k h256 a8", codec: .i8x([.q4k, .hadamard256]), flags: .Int8, bits: 4.5),
  ]

  static func run(log: @escaping (String) -> Void) {
    log(DeviceInfo.summary())
    guard DeviceKind.GPUs.count > 0 else {
      log("No GPU device; stopping.")
      return
    }
    let storePath = FileManager.default.temporaryDirectory
      .appendingPathComponent("quant-bench.sqlite3").path
    try? FileManager.default.removeItem(atPath: storePath)
    defer { try? FileManager.default.removeItem(atPath: storePath) }

    let graph = DynamicGraph()
    graph.withNoGrad {
      log("step: generating test activations and weights")
      var xCPU = Tensor<Float16>(.CPU, .NC(tokens, inFeatures))
      var w = Tensor<Float16>(.CPU, .NC(outFeatures, inFeatures))
      var rng = SystemRandomNumberGenerator()
      for i in 0..<tokens {
        for j in 0..<inFeatures { xCPU[i, j] = Float16(Float.random(in: -1...1, using: &rng)) }
      }
      // Weight scale ~ 1/sqrt(K), with a few large outlier columns as real models have.
      let scale = 1 / Float(inFeatures).squareRoot()
      for i in 0..<outFeatures {
        for j in 0..<inFeatures {
          let outlier: Float = j % 509 == 0 ? 8 : 1
          w[i, j] = Float16(Float.random(in: -1...1, using: &rng) * scale * outlier)
        }
      }
      let x = graph.variable(xCPU.toGPU(0))
      // Stored tensors keep the device they were written from, so write from the
      // GPU to read them back there still quantized (Tensor.toGPU would decode).
      let wGPUSource = w.toGPU(0)
      log("step: inputs on GPU, available \(DeviceInfo.availableMemoryMB()) MB")

      log("")
      log("== FFN up+gate \(tokens)x\(inFeatures) -> \(outFeatures)")
      log("format          ms/call  vs fp16  rel.err   MB   quantize s")
      var reference: Tensor<Float16>? = nil
      var fp16ms = 0.0
      for variant in variants {
        let key = "w-\(variant.name)"
        log("step: [\(variant.name)] write")
        let t0 = DispatchTime.now().uptimeNanoseconds
        graph.openStore(storePath) { store in
          store.write(key, tensor: wGPUSource, codec: variant.codec)
        }
        let t1 = DispatchTime.now().uptimeNanoseconds
        log("step: [\(variant.name)] read")
        var weight: AnyTensor? = nil
        graph.openStore(storePath) { store in
          weight = store.read(key, kind: .GPU(0), codec: variant.codec.union(.jit))
        }
        guard let weight else {
          log("\(pad(variant.name)) read failed")
          continue
        }
        let bytes = Int(Double(outFeatures * inFeatures) * variant.bits / 8)
        log("step: [\(variant.name)] read ok, kind \(weight.kind), run")
        guard weight.kind == .GPU(0) else {
          log("\(pad(variant.name)) weights came back on \(weight.kind), skipping")
          continue
        }
        let wGPU = graph.variable(Tensor<Float16>(weight))
        let run = {
          Functional.matmul(left: x, right: wGPU, rightTranspose: (0, 1), flags: variant.flags)
        }
        let out = run()
        let outCPU = out.toCPU().rawValue
        log("step: [\(variant.name)] first call ok, timing")
        let ms = time(iterations: 5, run)
        let error: String
        if let reference {
          error = String(format: "%.4f", relativeError(outCPU, reference))
        } else {
          reference = outCPU
          fp16ms = ms
          error = "-"
        }
        let speedup = String(format: "%.2fx", fp16ms / ms)
        let quantizeSeconds = Double(t1 - t0) / 1e9
        log(
          "\(pad(variant.name)) \(String(format: "%7.1f", ms))  \(speedup.padding(toLength: 7, withPad: " ", startingAt: 0))"
            + "  \(error.padding(toLength: 8, withPad: " ", startingAt: 0))"
            + " \(String(format: "%4d", bytes / 1_048_576))  \(String(format: "%6.2f", quantizeSeconds))")
      }
    }
    log("")
    log("rel.err = ||y - y_fp16|| / ||y_fp16|| on the same input.")
    log("Done.")
  }

  private static func pad(_ s: String) -> String {
    s.padding(toLength: 15, withPad: " ", startingAt: 0)
  }

  private static func relativeError(_ a: Tensor<Float16>, _ b: Tensor<Float16>) -> Double {
    var diff = 0.0
    var norm = 0.0
    a.withUnsafeBytes { ra in
      b.withUnsafeBytes { rb in
        let pa = ra.bindMemory(to: Float16.self)
        let pb = rb.bindMemory(to: Float16.self)
        for i in 0..<min(pa.count, pb.count) {
          let d = Double(pa[i]) - Double(pb[i])
          diff += d * d
          norm += Double(pb[i]) * Double(pb[i])
        }
      }
    }
    return (diff / max(norm, 1e-30)).squareRoot()
  }

  private static func time(
    iterations: Int, _ body: () -> DynamicGraph.Tensor<Float16>
  ) -> Double {
    body().joined()
    let start = DispatchTime.now().uptimeNanoseconds
    var last: DynamicGraph.Tensor<Float16>? = nil
    for _ in 0..<iterations { last = body() }
    last?.joined()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6 / Double(iterations)
  }
}
