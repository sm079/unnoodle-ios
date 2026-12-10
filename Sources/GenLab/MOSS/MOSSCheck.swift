import Foundation
import NNC

/// Runs the imported MOSS-Image transformer against reference activations from the
/// PC (tools/moss_reference.py), then times full forward passes at 1024x1024.
///
/// The model is one graph whose weights s4nnc streams from the external data file
/// as each is used (`.jit` + `.externalOnDemand`), as Draw Things does.
enum MOSSCheck {
  static func run(log: @escaping (String) -> Void) {
    EngineSettings.apply()
    log(DeviceInfo.summary())
    log(EngineSettings.summary)
    log("DiT weights: \(ModelFiles.ditWeights)")
    guard ModelFiles.ditWeights.isPresent else {
      log("No imported model. Import the MOSS safetensors file (it converts to q8p).")
      return
    }
    guard let reference = try? SafeTensorsFile(url: ModelFiles.mossReference) else {
      log("No reference file. Import moss-check-reference.safetensors.")
      return
    }
    do {
      // Parity for every weight format present, so their errors can be compared.
      for weights in [ModelFiles.DiTWeights.q8p, .i8x].filter(\.isPresent) {
        format = weights
        try parity(reference: reference, log: log)
      }
      format = ModelFiles.ditWeights
      try speed(grid: 64, textLength: 256, log: log)
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }

  /// The DiT weight format the check is running on.
  private static var format = ModelFiles.ditWeights

  /// Model inputs in order: latents, context, text rotary, joint rotary, time.
  typealias Inputs = [DynamicGraph.Tensor<Float16>]

  /// Builds, compiles and loads the model (or its first `layers` blocks).
  private static func load(
    store: DynamicGraph.Store, inputs: Inputs, pixels: Int, textLength: Int,
    layers: Int = MOSSConfig.layers, hiddenOutput: Bool = false
  ) throws -> Model {
    let (model, _) = MOSSDiT(
      pixels: pixels, textLength: textLength, layers: layers, hiddenOutput: hiddenOutput)
    model.compile(inputs: inputs.map { $0 as DynamicGraph_Any })
    try store.read("dit", model: model, strict: true, codec: format.codec)
    return model
  }

  private static func forward(_ model: Model, _ inputs: Inputs) -> DynamicGraph.Tensor<Float16> {
    model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self)
  }

  private static func withStore(
    graph: DynamicGraph, _ body: (DynamicGraph.Store) throws -> Void
  ) throws {
    var failure: Error?
    let store = ModelFiles.directory.appendingPathComponent(format.fileName)
    graph.openStore(
      store.path, flags: .readOnly, externalStore: ModelFiles.externalData(for: store).path
    ) { store in
      do { try body(store) } catch { failure = error }
    }
    if let failure { throw failure }
  }

  private static func parity(reference: SafeTensorsFile, log: @escaping (String) -> Void) throws {
    let grid = Int(reference.metadata["grid"] ?? "16") ?? 16
    let textLength = Int(reference.metadata["text_tokens"] ?? "32") ?? 32
    let timestep = Double(reference.metadata["timestep"] ?? "500") ?? 500
    let truncated = Int(reference.metadata["truncated_layers"] ?? "2") ?? 2
    let pixels = grid * grid
    log("")
    log("== Parity vs PC reference: \(grid * 16)px, \(textLength) text tokens, t=\(Int(timestep)), \(format)")
    let graph = DynamicGraph()
    var failure: Error?
    graph.withNoGrad {
      do {
        try withStore(graph: graph) { store in
          let inputs = try referenceInputs(
            reference, graph: graph, grid: grid, textLength: textLength, timestep: timestep)
          let partial = try load(
            store: store, inputs: inputs, pixels: pixels, textLength: textLength,
            layers: truncated, hiddenOutput: true)
          log(
            compare(
              "hidden_after_\(truncated)_layers", forward(partial, inputs), reference,
              label: "\(truncated) blocks"))
          let full = try load(store: store, inputs: inputs, pixels: pixels, textLength: textLength)
          let t0 = DispatchTime.now().uptimeNanoseconds
          let output = forward(full, inputs)
          output.joined()
          log(compare("output", output, reference, label: "42 blocks, output"))
          log(
            "forward \(ms(DispatchTime.now().uptimeNanoseconds - t0)) ms, "
              + "footprint \(DeviceInfo.footprintMB()) MB")
          // The same inputs again must give the same result.
          log(compare("output", forward(full, inputs), reference, label: "42 blocks, repeat"))
        }
      } catch {
        failure = error
      }
    }
    if let failure { throw failure }
  }

  private static func speed(grid: Int, textLength: Int, log: @escaping (String) -> Void) throws {
    log("")
    log("== Forward passes at \(grid * 16)x\(grid * 16), \(textLength) text tokens, \(format)")
    let graph = DynamicGraph()
    var failure: Error?
    graph.withNoGrad {
      do {
        try withStore(graph: graph) { store in
          let inputs = randomInputs(graph: graph, grid: grid, textLength: textLength)
          let t0 = DispatchTime.now().uptimeNanoseconds
          let model = try load(
            store: store, inputs: inputs, pixels: grid * grid, textLength: textLength)
          log("build + load: \(ms(DispatchTime.now().uptimeNanoseconds - t0)) ms")
          // Pass 1 includes compiling shaders for these shapes; later passes are steady steps.
          for pass in 1...3 {
            let start = DispatchTime.now().uptimeNanoseconds
            forward(model, inputs).joined()
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            log(
              "pass \(pass): \(String(format: "%.2f", seconds)) s, "
                + "footprint \(DeviceInfo.footprintMB()) MB, "
                + "available \(DeviceInfo.availableMemoryMB()) MB, "
                + "thermal \(DeviceInfo.thermalState())")
          }
        }
      } catch {
        failure = error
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
    tokens.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for c in 0..<128 {
        for t in 0..<pixels { p[t * 128 + c] = Float16(latents[c * pixels + t]) }
      }
    }
    let context = try reference.floats("input_context")
    var contextTensor = Tensor<Float16>(.CPU, .WC(textLength, 4096))
    contextTensor.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<(textLength * 4096) { p[i] = Float16(context[i]) }
    }
    return inputs(
      graph: graph, latents: tokens, context: contextTensor, grid: grid, textLength: textLength,
      timestep: timestep)
  }

  static func randomInputs(graph: DynamicGraph, grid: Int, textLength: Int) -> Inputs {
    var latents = Tensor<Float16>(.CPU, .WC(grid * grid, 128))
    var context = Tensor<Float16>(.CPU, .WC(textLength, 4096))
    var rng = SplitMix64(seed: 7)
    latents.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<p.count { p[i] = Float16(Float.random(in: -2...2, using: &rng)) }
    }
    context.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<p.count { p[i] = Float16(Float.random(in: -2...2, using: &rng)) }
    }
    return inputs(
      graph: graph, latents: latents, context: context, grid: grid, textLength: textLength,
      timestep: 500)
  }

  private static func inputs(
    graph: DynamicGraph, latents: Tensor<Float16>, context: Tensor<Float16>, grid: Int,
    textLength: Int, timestep: Double
  ) -> Inputs {
    [
      graph.variable(latents.toGPU(0)),
      graph.variable(context.toGPU(0)),
      graph.variable(mossRotary(grid: grid, textLength: textLength, textOnly: true).toGPU(0)),
      graph.variable(mossRotary(grid: grid, textLength: textLength).toGPU(0)),
      graph.variable(mossTimeSinusoid(timestep).toGPU(0)),
    ]
  }

  /// Relative L2 error and max abs difference against a reference tensor.
  private static func compare(
    _ name: String, _ actual: DynamicGraph.Tensor<Float16>, _ reference: SafeTensorsFile,
    label: String
  ) -> String {
    guard let expected = try? reference.floats(name) else { return "\(name): no reference" }
    let cpu = actual.rawValue.toCPU()
    var diff = 0.0
    var norm = 0.0
    var maxAbs = 0.0
    var nonFinite = 0
    cpu.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<min(p.count, expected.count) {
        let a = Double(p[i])
        if !a.isFinite {
          nonFinite += 1
          continue
        }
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

/// Seeded generator so repeated runs see the same random inputs.
struct SplitMix64: RandomNumberGenerator {
  private var state: UInt64
  init(seed: UInt64) { state = seed }
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
}
