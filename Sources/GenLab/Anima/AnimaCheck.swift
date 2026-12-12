import Foundation
import NNC

/// Checks the Anima port stage by stage against tools/anima_reference.py (bf16 weights,
/// fp32 math on the PC), each stage fed the reference's own input, then times a DiT step.
enum AnimaCheck {
  static func run(log: @escaping (String) -> Void) {
    EngineSettings.apply()
    log(DeviceInfo.summary())
    log(EngineSettings.summary)
    let missing = AnimaPipeline.missingFiles()
    guard missing.isEmpty else {
      log("Missing model files: \(missing.joined(separator: ", "))")
      return
    }
    do {
      let reference = try SafeTensorsFile(url: AnimaPipeline.path(AnimaPipeline.referenceFile))
      let prompt = reference.metadata["prompt"] ?? ""
      log("")
      log("== Parity vs PC reference (prompt: \(prompt))")

      let qwenExpected = try reference.floats("qwen_ids").map { Int32($0) }
      let t5Expected = try reference.floats("t5_ids").map { Int32($0) }
      let (qwen, t5) = try AnimaPipeline.tokenize(prompt)
      log("Qwen tokens: \(qwen == qwenExpected ? "match" : "DIFFER \(qwen) vs \(qwenExpected)")")
      log("T5 tokens:   \(t5 == t5Expected ? "match" : "DIFFER \(t5) vs \(t5Expected)")")

      var t = Date()
      let hidden = try autoreleasepool { try AnimaPipeline.encodeText(qwenExpected) }
      log(
        Parity.compare("text encoder", hidden, try reference.floats("te_hidden"))
          + String(format: "  (%.1f s)", Date().timeIntervalSince(t)))

      // Feed the adapter the reference's text states so its error is its own.
      var referenceHidden = Tensor<Float16>(.CPU, .WC(qwenExpected.count, 1_024))
      fill(&referenceHidden, try reference.floats("te_hidden"))
      t = Date()
      let context = try autoreleasepool { try AnimaPipeline.adapt(referenceHidden, t5: t5Expected) }
      log(
        Parity.compare("adapter context", context, try reference.floats("ctx"))
          + String(format: "  (%.1f s)", Date().timeIntervalSince(t)))

      try dit(reference: reference, log: log)

      let latent = try reference.floats("vae_latent")
      t = Date()
      let image = try autoreleasepool { try AnimaPipeline.decode(raw: latent, height: 64, width: 64) }
      let clamped = Parity.floats(image).map { min(1, max(-1, $0)) }
      log(
        Parity.compare("vae image", clamped, try reference.floats("vae_image"))
          + String(format: "  (%.1f s)", Date().timeIntervalSince(t)))

      try speed(log: log)
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }

  static func fill(_ tensor: inout Tensor<Float16>, _ values: [Float]) {
    tensor.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<min(p.count, values.count) { p[i] = Float16(values[i]) }
    }
  }

  /// First block and the full velocity at 512x512 from the reference's latent and context.
  static func dit(reference: SafeTensorsFile, log: (String) -> Void) throws {
    let h = 64
    let latent = try reference.floats("dit_latent")
    let sigma = Double(try reference.floats("dit_sigma")[0])
    var context = Tensor<Float16>(.CPU, .WC(AnimaConfig.contextLength, 1_024))
    fill(&context, try reference.floats("ctx"))
    EngineSettings.useStream(EngineSettings.ditStream)
    for layers in [1, AnimaConfig.ditLayers] {
      let t = Date()
      let out: Tensor<Float16> = try autoreleasepool {
        try AnimaPipeline.withStore(AnimaPipeline.ditStore, external: true) { graph, store in
          let inputs: [DynamicGraph.AnyTensor] = [
            graph.variable(AnimaPipeline.patchify(latent, height: h, width: h).toGPU(0)),
            graph.variable(animaTimeSinusoid(sigma).toGPU(0)), graph.variable(context.toGPU(0)),
            graph.variable(animaDiTRotary(height: h / 2, width: h / 2).toGPU(0)),
          ]
          let model = AnimaDiT(
            tokens: (h / 2) * (h / 2), layers: layers, hiddenOutput: layers < AnimaConfig.ditLayers)
          model.compile(inputs: inputs)
          try store.read("anima_dit", model: model, strict: true, codec: AnimaPipeline.streamed)
          return model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self)
            .rawValue.toCPU()
        }
      }
      let line: String
      if layers == 1 {
        line = Parity.compare("dit block 0", out, try reference.floats("dit_block0"))
      } else {
        line = Parity.compare(
          "dit velocity", AnimaPipeline.unpatchify(out, height: h, width: h),
          try reference.floats("dit_velocity"))
      }
      log(line + String(format: "  (%.1f s)", Date().timeIntervalSince(t)))
    }
  }

  /// Steady DiT steps at 1024x1024 (step 1 includes shader compile).
  static func speed(log: (String) -> Void) throws {
    log("")
    log("== DiT at 1024x1024, 3 steps, context from an empty prompt")
    var context = Tensor<Float16>(.CPU, .WC(AnimaConfig.contextLength, 1_024))
    fill(&context, [Float](repeating: 0, count: AnimaConfig.contextLength * 1_024))
    let t = Date()
    var steps: [String] = []
    _ = try autoreleasepool {
      try AnimaPipeline.sample(
        context: context, height: 128, width: 128,
        settings: SamplerSettings(scheduler: .simple, steps: 3, shift: 3, seed: 1)
      ) {
        steps.append($0.replacingOccurrences(of: "step ", with: ""))
      }
    }
    log(
      String(format: "total %.1f s", Date().timeIntervalSince(t)) + " [\(steps.joined(separator: ", "))]"
        + ", footprint \(DeviceInfo.footprintMB()) MB, thermal \(DeviceInfo.thermalState())")
  }
}
