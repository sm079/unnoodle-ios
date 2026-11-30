import Foundation
import NNC

/// Runs the imported MOSS-Image transformer against reference activations from the
/// PC (tools/moss_reference.py), then times one full forward pass at 1024x1024.
///
///  1. pre graph (embedders, modulation, text blocks), fp16 weights
///  2. first two blocks with fp16 weights: should match the reference closely,
///     which checks the port itself
///  3. all 42 blocks with quantized weights, streamed one block at a time
///  4. a 1024x1024 forward pass with random inputs: speed and memory
enum MOSSCheck {
  static func run(log: @escaping (String) -> Void) {
    log(DeviceInfo.summary())
    for line in ModelFiles.adoptModelsFromPreviousInstalls() { log(line) }
    guard FileManager.default.fileExists(atPath: ModelFiles.mossStore.path) else {
      log("No imported model. Use Import and pick the MOSS safetensors file.")
      return
    }
    guard let reference = try? SafeTensorsFile(url: ModelFiles.mossReference) else {
      log("No reference file. Import moss-check-reference.safetensors.")
      return
    }
    do {
      try parity(reference: reference, log: log)
      try speed(grid: 64, textLength: 256, log: log)
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }

  struct Inputs {
    let latents: DynamicGraph.Tensor<Float16>
    let context: DynamicGraph.Tensor<Float16>
    let textRotary: DynamicGraph.Tensor<Float16>
    let rotary: DynamicGraph.Tensor<Float16>
    let time: DynamicGraph.Tensor<Float16>
  }

  /// Runs pre, then `layers` blocks loaded from `layerKey(i)`, timing loads and compute.
  final class Runner {
    let graph: DynamicGraph
    let store: DynamicGraph.Store
    let pixels: Int
    let length: Int
    let pre: Model
    let block: Model
    let head: Model
    var loadSeconds = 0.0
    var computeSeconds = 0.0
    var progress: ((String) -> Void)?

    init(graph: DynamicGraph, store: DynamicGraph.Store, grid: Int, textLength: Int) {
      self.graph = graph
      self.store = store
      pixels = grid * grid
      length = pixels + textLength
      pre = MOSSPre(pixels: pixels, textLength: textLength).0
      block = MOSSBlock(length: length).0
      head = MOSSHead(pixels: pixels, length: length).0
    }

    func runPre(_ inputs: Inputs) throws -> (
      DynamicGraph.Tensor<Float16>, DynamicGraph.Tensor<Float16>, DynamicGraph.Tensor<Float16>
    ) {
      pre.compile(inputs: inputs.latents, inputs.context, inputs.textRotary, inputs.time)
      try store.read("pre", model: pre, strict: true, codec: [.jit])
      let out = pre(inputs: inputs.latents, inputs.context, inputs.textRotary, inputs.time)
      return (
        out[0].as(of: Float16.self), out[1].as(of: Float16.self), out[2].as(of: Float16.self)
      )
    }

    func runBlocks(
      _ x: DynamicGraph.Tensor<Float16>, rotary: DynamicGraph.Tensor<Float16>,
      modulation: DynamicGraph.Tensor<Float16>, layers: Int, key: (Int) -> String,
      codec: DynamicGraph.Store.Codec,
      after: ((Int, DynamicGraph.Tensor<Float16>) -> Void)? = nil
    ) throws -> DynamicGraph.Tensor<Float16> {
      var x = x
      block.compile(inputs: x, rotary, modulation)
      for layer in 0..<layers {
        try autoreleasepool {
          let t0 = DispatchTime.now().uptimeNanoseconds
          try store.read(key(layer), model: block, strict: true, codec: codec.union(.jit))
          let t1 = DispatchTime.now().uptimeNanoseconds
          x = block(inputs: x, rotary, modulation)[0].as(of: Float16.self)
          x.joined()
          let t2 = DispatchTime.now().uptimeNanoseconds
          loadSeconds += Double(t1 - t0) / 1e9
          computeSeconds += Double(t2 - t1) / 1e9
          after?(layer, x)
        }
        if layer % 10 == 9 {
          progress?("block \(layer + 1)/\(layers), footprint \(DeviceInfo.footprintMB()) MB")
        }
      }
      return x
    }

    func runHead(
      _ x: DynamicGraph.Tensor<Float16>, headModulation: DynamicGraph.Tensor<Float16>
    ) throws -> DynamicGraph.Tensor<Float16> {
      head.compile(inputs: x, headModulation)
      try store.read("head", model: head, strict: true, codec: [.jit])
      return head(inputs: x, headModulation)[0].as(of: Float16.self)
    }
  }

  private static func parity(reference: SafeTensorsFile, log: @escaping (String) -> Void) throws {
    let grid = Int(reference.metadata["grid"] ?? "16") ?? 16
    let textLength = Int(reference.metadata["text_tokens"] ?? "32") ?? 32
    let timestep = Double(reference.metadata["timestep"] ?? "500") ?? 500
    let truncated = Int(reference.metadata["truncated_layers"] ?? "2") ?? 2
    let format = MOSSWeightFormat(rawValue: UserDefaults.standard.string(forKey: "mossFormat") ?? "")
      ?? .q6kH256
    log("")
    log("== Parity vs PC reference: \(grid * 16)px, \(textLength) text tokens, t=\(Int(timestep))")
    let graph = DynamicGraph()
    var failure: Error?
    graph.withNoGrad {
      graph.openStore(ModelFiles.mossStore.path, flags: .readOnly) { store in
        do {
          let runner = Runner(graph: graph, store: store, grid: grid, textLength: textLength)
          runner.progress = log
          let inputs = try referenceInputs(
            reference, graph: graph, grid: grid, textLength: textLength, timestep: timestep)
          let (joint, modulation, headModulation) = try runner.runPre(inputs)
          let embeddings =
            try reference.floats("video_embedding") + reference.floats("text_embedding")
          log(compare(embeddings, joint, label: "embeddings (image+text)"))

          let fp16 = try runner.runBlocks(
            joint, rotary: inputs.rotary, modulation: modulation, layers: truncated,
            key: { "fp16layer.\($0)" }, codec: [])
          log(compare("hidden_after_\(truncated)_layers", fp16, reference, label: "\(truncated) blocks fp16"))

          // Cumulative: quantized blocks from the start, error after each block.
          var cumulative = [Double](repeating: .nan, count: MOSSConfig.layers)
          let full = try runner.runBlocks(
            joint, rotary: inputs.rotary, modulation: modulation, layers: MOSSConfig.layers,
            key: { "layer.\($0)" }, codec: format.codec
          ) { layer, x in
            if let expected = try? reference.floats("hidden_layer_\(layer)") {
              cumulative[layer] = relativeError(expected, x)
            }
          }
          log(compare("hidden_final", full, reference, label: "42 blocks \(format.rawValue)"))
          let output = try runner.runHead(full, headModulation: headModulation)
          log(compare("output", output, reference, label: "output \(format.rawValue)"))

          // Teacher-forced: each quantized block gets the reference input for that
          // block, so its error is its own, not inherited from earlier blocks. Repeated
          // under different engine settings to find unstable matmul paths.
          let pixels = grid * grid
          var inputsByLayer: [DynamicGraph.Tensor<Float16>] = []
          for layer in 0..<MOSSConfig.layers {
            let input: [Float] =
              layer == 0
              ? try reference.floats("video_embedding") + reference.floats("text_embedding")
              : try reference.floats("hidden_layer_\(layer - 1)")
            var cpu = Tensor<Float16>(.CPU, .WC(pixels + textLength, 3072))
            cpu.withUnsafeMutableBytes { raw in
              let p = raw.bindMemory(to: Float16.self)
              for i in 0..<input.count { p[i] = Float16(input[i]) }
            }
            inputsByLayer.append(graph.variable(cpu.toGPU(0)))
          }
          let defaultFlags = DynamicGraph.flags
          let noANE: DynamicGraph.EnableBits = [
            .disableMFAAppleNeuralEngine, .disableMFAAppleNeuralEngineAndGpu,
          ]
          let configurations: [(String, DynamicGraph.EnableBits)] = [
            ("default, run 1", []),
            ("default, run 2", []),
            ("no Neural Engine", noANE),
            ("no Neural Engine, run 2", noANE),
            ("no neural accel", noANE.union(.disableMFANeuralAccelerators)),
          ]
          var ownByConfig: [[Double]] = []
          for (_, extra) in configurations {
            DynamicGraph.flags = defaultFlags.union(extra)
            var own = [Double](repeating: .nan, count: MOSSConfig.layers)
            for layer in 0..<MOSSConfig.layers {
              try autoreleasepool {
                let y = try runner.runBlocks(
                  inputsByLayer[layer], rotary: inputs.rotary, modulation: modulation, layers: 1,
                  key: { _ in "layer.\(layer)" }, codec: format.codec)
                own[layer] = relativeError(try reference.floats("hidden_layer_\(layer)"), y)
              }
            }
            ownByConfig.append(own)
          }
          DynamicGraph.flags = defaultFlags
          log("")
          log("per-block own error (teacher-forced), \(format.rawValue)")
          for (index, (name, _)) in configurations.enumerated() {
            let own = ownByConfig[index]
            let sorted = own.sorted()
            let bad = own.indices.filter { own[$0] > 0.05 }
            log(
              "\(name.padding(toLength: 24, withPad: " ", startingAt: 0)) "
                + "median \(String(format: "%.4f", sorted[sorted.count / 2])), "
                + "max \(String(format: "%.4f", sorted.last ?? .nan)), >5%: "
                + (bad.isEmpty
                  ? "none"
                  : bad.map { String(format: "L%02d %.3f", $0, own[$0]) }.joined(separator: " ")))
          }
          log("")
          log("cumulative error after each block (default):")
          for row in stride(from: 0, to: MOSSConfig.layers, by: 6) {
            log(
              (row..<min(row + 6, MOSSConfig.layers)).map {
                String(format: "L%02d %.3f", $0, cumulative[$0])
              }.joined(separator: "  "))
          }
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
  }

  private static func speed(grid: Int, textLength: Int, log: @escaping (String) -> Void) throws {
    let format = MOSSWeightFormat(rawValue: UserDefaults.standard.string(forKey: "mossFormat") ?? "")
      ?? .q6kH256
    log("")
    log("== One forward pass at \(grid * 16)x\(grid * 16), \(textLength) text tokens, \(format.rawValue)")
    let graph = DynamicGraph()
    var failure: Error?
    graph.withNoGrad {
      graph.openStore(ModelFiles.mossStore.path, flags: .readOnly) { store in
        do {
          let runner = Runner(graph: graph, store: store, grid: grid, textLength: textLength)
          runner.progress = log
          let inputs = randomInputs(graph: graph, grid: grid, textLength: textLength)
          let t0 = DispatchTime.now().uptimeNanoseconds
          let (joint, modulation, headModulation) = try runner.runPre(inputs)
          joint.joined()
          let t1 = DispatchTime.now().uptimeNanoseconds
          log("pre: \(ms(t1 - t0)) ms, footprint \(DeviceInfo.footprintMB()) MB")
          var x = joint
          // Pass 1 includes compiling shaders for these shapes; pass 2 is a steady step.
          let defaultFlags = DynamicGraph.flags
          for pass in 1...3 {
            // Pass 3 repeats the steady step with the Neural Engine hybrid off.
            DynamicGraph.flags =
              pass == 3
              ? defaultFlags.union([.disableMFAAppleNeuralEngine, .disableMFAAppleNeuralEngineAndGpu])
              : defaultFlags
            runner.loadSeconds = 0
            runner.computeSeconds = 0
            var first = 0.0
            x = try runner.runBlocks(
              joint, rotary: inputs.rotary, modulation: modulation, layers: MOSSConfig.layers,
              key: { "layer.\($0)" }, codec: format.codec
            ) { layer, _ in
              if layer == 0 { first = runner.loadSeconds + runner.computeSeconds }
            }
            log(
              "pass \(pass)\(pass == 3 ? " (no Neural Engine)" : ""), 42 blocks: load \(String(format: "%.2f", runner.loadSeconds)) s, "
                + "compute \(String(format: "%.2f", runner.computeSeconds)) s "
                + "(block 1: \(String(format: "%.2f", first)) s), "
                + "footprint \(DeviceInfo.footprintMB()) MB, thermal \(DeviceInfo.thermalState())")
          }
          DynamicGraph.flags = defaultFlags
          let t2 = DispatchTime.now().uptimeNanoseconds
          let out = try runner.runHead(x, headModulation: headModulation)
          out.joined()
          let t3 = DispatchTime.now().uptimeNanoseconds
          log("head: \(ms(t3 - t2)) ms; total \(String(format: "%.2f", Double(t3 - t0) / 1e9)) s")
          log("thermal: \(DeviceInfo.thermalState())")
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
  }

  private static func ms(_ ns: UInt64) -> String { String(format: "%.0f", Double(ns) / 1e6) }

  private static func referenceInputs(
    _ reference: SafeTensorsFile, graph: DynamicGraph, grid: Int, textLength: Int,
    timestep: Double
  ) throws -> Inputs {
    let pixels = grid * grid
    // Reference latents are [1, 128, H, W]; the model takes token-major [H·W, 128].
    let latents = try reference.floats("input_latents")
    var tokens = Tensor<Float16>(.CPU, .WC(pixels, 128))
    for c in 0..<128 {
      for t in 0..<pixels { tokens[t, c] = Float16(latents[c * pixels + t]) }
    }
    let context = try reference.floats("input_context")
    var contextTensor = Tensor<Float16>(.CPU, .WC(textLength, 4096))
    for i in 0..<(textLength * 4096) { contextTensor[i / 4096, i % 4096] = Float16(context[i]) }
    return Inputs(
      latents: graph.variable(tokens.toGPU(0)),
      context: graph.variable(contextTensor.toGPU(0)),
      textRotary: graph.variable(mossRotary(grid: grid, textLength: textLength, textOnly: true).toGPU(0)),
      rotary: graph.variable(mossRotary(grid: grid, textLength: textLength).toGPU(0)),
      time: graph.variable(mossTimeSinusoid(timestep).toGPU(0)))
  }

  private static func randomInputs(graph: DynamicGraph, grid: Int, textLength: Int) -> Inputs {
    let pixels = grid * grid
    var latents = Tensor<Float16>(.CPU, .WC(pixels, 128))
    var context = Tensor<Float16>(.CPU, .WC(textLength, 4096))
    var rng = SystemRandomNumberGenerator()
    for i in 0..<pixels { for c in 0..<128 { latents[i, c] = Float16(Float.random(in: -2...2, using: &rng)) } }
    for i in 0..<textLength { for c in 0..<4096 { context[i, c] = Float16(Float.random(in: -2...2, using: &rng)) } }
    return Inputs(
      latents: graph.variable(latents.toGPU(0)),
      context: graph.variable(context.toGPU(0)),
      textRotary: graph.variable(mossRotary(grid: grid, textLength: textLength, textOnly: true).toGPU(0)),
      rotary: graph.variable(mossRotary(grid: grid, textLength: textLength).toGPU(0)),
      time: graph.variable(mossTimeSinusoid(500).toGPU(0)))
  }

  private static func relativeError(_ expected: [Float], _ actual: DynamicGraph.Tensor<Float16>)
    -> Double
  {
    let cpu = actual.rawValue.toCPU()
    var diff = 0.0
    var norm = 0.0
    cpu.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<min(p.count, expected.count) {
        let d = Double(p[i]) - Double(expected[i])
        diff += d * d
        norm += Double(expected[i]) * Double(expected[i])
      }
    }
    return (diff / max(norm, 1e-30)).squareRoot()
  }

  /// Relative L2 error and max abs difference against a reference tensor.
  private static func compare(
    _ name: String, _ actual: DynamicGraph.Tensor<Float16>, _ reference: SafeTensorsFile,
    label: String? = nil
  ) -> String {
    guard let expected = try? reference.floats(name) else { return "\(name): no reference" }
    return compare(expected, actual, label: label ?? name)
  }

  private static func compare(
    _ expected: [Float], _ actual: DynamicGraph.Tensor<Float16>, label: String
  ) -> String {
    let cpu = actual.rawValue.toCPU()
    var diff = 0.0
    var norm = 0.0
    var maxAbs = 0.0
    var nonFinite = 0
    cpu.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      let n = min(p.count, expected.count)
      for i in 0..<n {
        let a = Double(p[i])
        if !a.isFinite { nonFinite += 1; continue }
        let d = a - Double(expected[i])
        diff += d * d
        norm += Double(expected[i]) * Double(expected[i])
        maxAbs = max(maxAbs, abs(d))
      }
    }
    let rel = (diff / max(norm, 1e-30)).squareRoot()
    let verdict = nonFinite > 0 ? "NaN/Inf: \(nonFinite)" : String(format: "rel.err %.4f", rel)
    return "\(label.padding(toLength: 28, withPad: " ", startingAt: 0)) \(verdict)  max|d| \(String(format: "%.3g", maxAbs))"
  }
}
