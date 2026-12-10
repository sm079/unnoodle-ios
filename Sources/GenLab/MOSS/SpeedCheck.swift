import Foundation
import NNC

/// Where generation time goes: storage read speed, then the text encoder and DiT steps
/// for each way of streaming weights, with the time spent waiting on reads.
/// `blockCompute` times DiT block options.
enum SpeedCheck {
  /// Streaming totals since the last call, as one report line.
  static func streamStats() -> String {
    var read = 0.0
    var wrap = 0.0
    var bytes: UInt64 = 0
    var count: UInt64 = 0
    ccv_nnc_mps_stream_stats(&read, &wrap, &bytes, &count, 1)
    return String(
      format: "streamed %.2f GB in %llu tensors: read/map %.1f s, wrap %.1f s",
      Double(bytes) / 1e9, count, read, wrap)
  }

  /// Times a steady forward pass of the first `layers` DiT blocks at 1024x1024 (q8p
  /// weights in memory) for each set of block options, and compares each output with
  /// the current options' output. Pass 1 compiles shaders; ms per block for each pass.
  static func blockCompute(log: @escaping (String) -> Void) throws {
    let layers = 4
    let grid = MOSSConfig.grid(forPixels: 1024)
    let textLength = 32
    log("")
    log("== DiT block options at 1024x1024, first \(layers) blocks, \(textLength) text tokens")
    log("ms per block (passes 1/2/3), relative error vs the first row")
    let fp32 = MOSSOptions(fp16Gate: false, fp16QKNorm: false)
    let variants: [MOSSOptions] = [fp32, MOSSOptions()]
    var baseline: [Float]?
    for options in variants {
      var line = ""
      var failure: Error?
      autoreleasepool {
        let graph = DynamicGraph()
        graph.withNoGrad {
          graph.openStore(
            MOSSPipeline.path(MOSSPipeline.ditStore).path, flags: .readOnly,
            externalStore: ModelFiles.externalData(for: MOSSPipeline.path(MOSSPipeline.ditStore)).path
          ) { store in
            do {
              let inputs = MOSSCheck.randomInputs(graph: graph, grid: grid, textLength: textLength)
              let (model, _) = MOSSDiT(
                pixels: grid * grid, textLength: textLength, layers: layers, hiddenOutput: true,
                options: options)
              model.compile(inputs: inputs.map { $0 as DynamicGraph_Any })
              try store.read("dit", model: model, strict: true, codec: [.jit, .q8p, .externalData])
              var passes: [Double] = []
              var output: Tensor<Float16>?
              for _ in 1...3 {
                let start = Date()
                output = model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self)
                  .rawValue.toCPU()
                passes.append(Date().timeIntervalSince(start))
              }
              let values = output!.withUnsafeBytes { raw in
                raw.bindMemory(to: Float16.self).map { Float($0) }
              }
              var error = "baseline"
              if let baseline {
                var diff = 0.0
                var norm = 0.0
                var nonFinite = 0
                for (a, e) in zip(values, baseline) {
                  guard a.isFinite else {
                    nonFinite += 1
                    continue
                  }
                  diff += Double((a - e) * (a - e))
                  norm += Double(e * e)
                }
                error =
                  nonFinite > 0
                  ? "NaN/Inf: \(nonFinite)" : String(format: "rel.err %.4f", (diff / max(norm, 1e-30)).squareRoot())
              } else {
                baseline = values
              }
              line =
                "\(options): "
                + passes.map { String(format: "%.0f", $0 * 1000 / Double(layers)) }.joined(separator: " / ")
                + " ms, \(error), thermal \(DeviceInfo.thermalState())"
            } catch {
              failure = error
            }
          }
        }
      }
      if let failure { line = "\(options): FAILED \(failure)" }
      log(line)
    }
  }

  /// Text encoder and 3 DiT steps at 1024x1024 for each way of streaming weights.
  static func streaming(log: @escaping (String) -> Void) throws {
    let prompt = "A red teapot on a wooden table beside a window, soft morning light."
    let chosen = EngineSettings.streamMode
    defer { EngineSettings.streamMode = chosen }
    for mode in [EngineSettings.StreamMode.prefetch, .pread] {
      EngineSettings.streamMode = mode
      log("")
      log("== Weights streamed with \(mode)\(mode == .mmap ? ", read-ahead on" : "")")
      _ = streamStats()
      let t0 = Date()
      let context = try autoreleasepool { try MOSSPipeline.encode(prompt: prompt) { _ in } }
      log(String(format: "text encoder %.1f s, ", Date().timeIntervalSince(t0)) + streamStats())
      var steps: [String] = []
      let request = MOSSPipeline.Request(prompt: prompt, size: 1024, steps: 3, seed: 1)
      let t1 = Date()
      _ = try autoreleasepool {
        try MOSSPipeline.sample(context: context, request: request, useLoRA: true) {
          steps.append($0.replacingOccurrences(of: "step ", with: "") + " - " + streamStats())
        }
      }
      log(String(format: "DiT 1024x1024, 3 steps: %.1f s", Date().timeIntervalSince(t1)))
      for step in steps { log("  \(step)") }
      log("  footprint \(DeviceInfo.footprintMB()) MB, thermal \(DeviceInfo.thermalState())")
    }
  }

  static func run(log: @escaping (String) -> Void) {
    EngineSettings.apply()
    log(DeviceInfo.summary())
    log(EngineSettings.summary)
    let missing = MOSSPipeline.missingFiles()
    guard missing.isEmpty else {
      log("Missing model files: \(missing.joined(separator: ", "))")
      return
    }
    let ditData = MOSSPipeline.path(MOSSPipeline.ditStore + "-tensordata").path
    do {
      log("")
      log("== Storage read speed (DiT weights file, first 2 GB)")
      for pass in 1...2 {
        let (speed, bytes) = FileWarmer.readSpeed(path: ditData, limit: 2_000_000_000)
        log("pass \(pass): \(String(format: "%.2f", speed)) GB/s over \(bytes / 1_048_576) MB")
      }

      try streaming(log: log)
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }
}
