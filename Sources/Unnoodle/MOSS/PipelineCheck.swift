import CoreGraphics
import Foundation
import NNC

/// Checks the tokenizer, text encoder and VAE decoder against outputs computed on
/// the PC with ComfyUI's own MOSS-Image components (tools/pipeline_reference.py).
enum PipelineCheck {
  static let referenceFile = "moss-pipeline-reference.safetensors"

  static func run(log: @escaping (String) -> Void) {
    EngineSettings.apply()
    log(DeviceInfo.summary())
    log(EngineSettings.summary)
    let missing = MOSSPipeline.missingFiles()
    if !missing.isEmpty { log("Missing model files: \(missing.joined(separator: ", "))") }
    guard let reference = try? SafeTensorsFile(url: MOSSPipeline.path(referenceFile)) else {
      log("No \(referenceFile) in the models folder.")
      return
    }
    let prompts = [
      "A red teapot on a wooden table beside a window, soft morning light.",
      "A neon sign reading \"OPEN 24H\" over a rainy street, 深夜食堂",
    ]
    do {
      log("")
      log("== Tokenizer and text encoder vs ComfyUI")
      let tokenizer = try MOSSPipeline.tokenizer()
      for (i, prompt) in prompts.enumerated() {
        let ids = tokenizer.mossPrompt(prompt)
        let expected = try reference.data("text_\(i)_tokens").withUnsafeBytes {
          Array($0.bindMemory(to: Int32.self))
        }
        log(
          "prompt \(i): \(ids.count) tokens, "
            + (ids == expected ? "tokens match" : "TOKENS DIFFER: \(ids) vs \(expected)"))
        let t0 = Date()
        let embeddings = try Int8EmbeddingTable(blob: "embedding", in: MOSSPipeline.path(MOSSPipeline.textStore))
          .lookup(expected)
        let hidden = try MOSSPipeline.encode(embeddings: embeddings) { _ in }
        log(
          "  hidden \(relativeError(hidden, try reference.floats("text_\(i)_hidden"))), "
            + String(format: "%.1f s, footprint %d MB", Date().timeIntervalSince(t0), DeviceInfo.footprintMB()))
      }

      log("")
      log("== VAE decoder vs ComfyUI")
      let grid = Int(reference.metadata["vae_grid"] ?? "16") ?? 16
      let latents = try reference.floats("vae_latents")  // [1, 128, grid, grid]
      var tokens = Tensor<Float16>(.CPU, .WC(grid * grid, 128))
      tokens.withUnsafeMutableBytes { raw in
        let p = raw.bindMemory(to: Float16.self)
        for c in 0..<128 {
          for t in 0..<(grid * grid) { p[t * 128 + c] = Float16(latents[c * grid * grid + t]) }
        }
      }
      let t0 = Date()
      let image = try MOSSPipeline.decode(latents: tokens, gridHeight: grid, gridWidth: grid)
      let expected = try reference.floats("vae_image")  // [3, H, W] in [-1, 1]
      log("image \(compareImage(image, expected)), " + String(format: "%.1f s", Date().timeIntervalSince(t0)))
      log("sigmas for 4 steps: \(MOSSPipeline.defaultSampler.sigmas.map { String(format: "%.3f", $0) })")
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }

  private static func relativeError(_ actual: Tensor<Float16>, _ expected: [Float]) -> String {
    var diff = 0.0
    var norm = 0.0
    var nonFinite = 0
    actual.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<min(p.count, expected.count) {
        let a = Double(p[i])
        if !a.isFinite {
          nonFinite += 1
          continue
        }
        diff += (a - Double(expected[i])) * (a - Double(expected[i]))
        norm += Double(expected[i]) * Double(expected[i])
      }
    }
    if nonFinite > 0 { return "NaN/Inf: \(nonFinite)" }
    return String(format: "rel.err %.4f", (diff / max(norm, 1e-30)).squareRoot())
  }

  /// Mean absolute difference in 0-255 pixel levels.
  private static func compareImage(_ image: CGImage, _ expected: [Float]) -> String {
    let side = image.width
    guard let data = image.dataProvider?.data as Data? else { return "unreadable" }
    var total = 0.0
    let plane = side * side
    data.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: UInt8.self)
      for i in 0..<plane {
        for c in 0..<3 {
          let reference = (Double(expected[c * plane + i]) + 1) * 127.5
          total += abs(Double(p[i * 4 + c]) - reference)
        }
      }
    }
    return String(format: "mean |diff| %.2f levels (of 255)", total / Double(plane * 3))
  }
}
