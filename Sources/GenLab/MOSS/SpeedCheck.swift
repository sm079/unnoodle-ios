import Foundation
import NNC

/// Where generation time goes: storage read speed, DiT blocks for each weight format,
/// then the text encoder and DiT steps for each way of streaming weights.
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

  /// Times a steady forward pass of the first `layers` DiT blocks at 1024x1024 (weights
  /// streamed) for each weight format in the models folder, and compares each output with
  /// the q8p output. Pass 1 compiles shaders; ms per block for each pass.
  static func blockCompute(log: @escaping (String) -> Void) throws {
    let layers = 4
    let grid = MOSSConfig.grid(forPixels: 1024)
    let textLength = 32
    log("")
    log("== DiT weight formats at 1024x1024, first \(layers) blocks, \(textLength) text tokens")
    log("ms per block (passes 1/2/3), relative error vs the first row")
    let formats = [ModelFiles.DiTWeights.q8p, .i8x].filter(\.isPresent)
    var baseline: [Float]?
    for format in formats {
      let options = MOSSOptions()
      let storePath = ModelFiles.directory.appendingPathComponent(format.fileName)
      var line = ""
      var failure: Error?
      autoreleasepool {
        let graph = DynamicGraph()
        graph.withNoGrad {
          graph.openStore(
            storePath.path, flags: .readOnly,
            externalStore: ModelFiles.externalData(for: storePath).path
          ) { store in
            do {
              let inputs = MOSSCheck.randomInputs(graph: graph, grid: grid, textLength: textLength)
              let (model, _) = MOSSDiT(
                pixels: grid * grid, textLength: textLength, layers: layers, hiddenOutput: true,
                options: options)
              model.compile(inputs: inputs.map { $0 as DynamicGraph_Any })
              try store.read("dit", model: model, strict: true, codec: format.codec)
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
                "\(format): "
                + passes.map { String(format: "%.0f", $0 * 1000 / Double(layers)) }.joined(separator: " / ")
                + " ms, \(error), thermal \(DeviceInfo.thermalState())"
            } catch {
              failure = error
            }
          }
        }
      }
      if let failure { line = "\(format): FAILED \(failure)" }
      log(line)
    }
  }

  /// Times a forward pass of the text encoder's first `layers` layers (26 tokens) with
  /// weights in memory as fp16 or q8p, and streamed, to separate compute from reads.
  static func textCompute(log: @escaping (String) -> Void) throws {
    let layers = 4
    let length = 26
    log("")
    log("== Text encoder, first \(layers) layers (3 linear-attention, 1 full), \(length) tokens")
    log("ms per pass (1/2/3)")
    let variants: [(String, DynamicGraph.Store.Codec)] = [
      ("q8p streamed", [.jit, .q8p, .externalOnDemand]),
      ("q8p in memory", [.jit, .q8p, .externalData]),
      ("fp16 in memory", [.q8p, .externalData]),
    ]
    EngineSettings.useStream(EngineSettings.textStream)
    var embeddings = Tensor<Float16>(.CPU, .WC(length, Qwen35Config.width))
    var rng = SplitMix64(seed: 3)
    embeddings.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<p.count { p[i] = Float16(Float.random(in: -0.05...0.05, using: &rng)) }
    }
    for (label, codec) in variants {
      var line = ""
      autoreleasepool {
        let graph = DynamicGraph()
        graph.withNoGrad {
          graph.openStore(
            MOSSPipeline.path(MOSSPipeline.textStore).path, flags: .readOnly,
            externalStore: MOSSPipeline.path(MOSSPipeline.textData).path
          ) { store in
            do {
              let inputs = MOSSPipeline.textInputs(graph: graph, embeddings: embeddings)
              let model = Qwen35TextEncoder(length: length, layers: layers)
              model.compile(inputs: inputs)
              let t0 = Date()
              try store.read("text", model: model, strict: true, codec: codec)
              let load = Date().timeIntervalSince(t0)
              _ = streamStats()
              var passes: [Double] = []
              for _ in 1...3 {
                let start = Date()
                _ = model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self)
                  .rawValue.toCPU()
                passes.append(Date().timeIntervalSince(start))
              }
              line =
                "\(label.padding(toLength: 15, withPad: " ", startingAt: 0)) "
                + passes.map { String(format: "%.0f", $0 * 1000) }.joined(separator: " / ")
                + String(format: " ms (load %.1f s), 3 passes ", load) + streamStats()
                + ", footprint \(DeviceInfo.footprintMB()) MB"
            } catch {
              line = "\(label): FAILED \(error)"
            }
          }
        }
      }
      log(line)
    }
  }

  /// Text encoder and 3 DiT steps at 1024x1024 for each way of streaming weights.
  static func streaming(log: @escaping (String) -> Void) throws {
    let prompt = "A red teapot on a wooden table beside a window, soft morning light."
    defer { EngineSettings.streamOverride = nil }
    for mode in [EngineSettings.StreamMode.prefetch, .pread] {
      EngineSettings.streamOverride = mode
      log("")
      log("== Weights streamed with \(mode)\(mode == .mmap ? ", read-ahead on" : "")")
      _ = streamStats()
      _ = readOrder()
      var stages: [String] = []
      let t0 = Date()
      let context = try autoreleasepool {
        try MOSSPipeline.encode(prompt: prompt, cached: false) {
          if $0.hasPrefix("text stage") { stages.append($0) }
        }
      }
      log(String(format: "text encoder %.1f s, ", Date().timeIntervalSince(t0)) + streamStats())
      for stage in stages { log("  \(stage)") }
      if mode == .pread { log("  " + readOrder()) }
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

  /// The order weights were read in since the last call, as each read's position in
  /// file order (0 = first weight in the file), and how often a read went backwards.
  static func readOrder() -> String {
    var offsets = [UInt64](repeating: 0, count: 4_096)
    var sizes = [UInt64](repeating: 0, count: 4_096)
    let count = Int(ccv_nnc_mps_stream_trace(&offsets, &sizes, 4_096))
    let reads = Array(offsets.prefix(count))
    let rank = Dictionary(
      Set(reads).sorted().enumerated().map { ($0.element, $0.offset) }, uniquingKeysWith: { a, _ in a })
    let order = reads.map { rank[$0]! }
    let backwards = zip(order, order.dropFirst()).filter { $1 < $0 }.count
    return "read order (\(count) reads, \(backwards) backwards): "
      + order.map(String.init).joined(separator: " ")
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
