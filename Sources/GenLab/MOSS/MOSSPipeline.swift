import CoreGraphics
import Foundation
import ImageIO
import NNC
import UniformTypeIdentifiers

/// Text-to-image with MOSS-Image: Qwen3.5 text encoder -> MOSS DiT (+ few-step
/// LoRA) sampled with flow-matching Euler on MOSS's schedule -> FLUX.2 VAE decoder.
/// Each stage loads its weights (streamed on demand) and releases them when done.
enum MOSSPipeline {
  struct Request {
    var prompt: String
    var size: Int = 768
    var steps: Int = 4
    var seed: UInt64 = .random(in: 0..<1_000_000)
  }

  struct Result {
    let image: CGImage
    let file: URL
    let seconds: Double
  }

  static var ditStore: String { ModelFiles.ditWeights.fileName }
  static let loraStore = "moss_image_4step_lora_f16.ckpt"
  // v2: norm gains in fp16. Large weights are unchanged and stay in the v1 data file.
  static let textStore = "qwen3.5_9b_q8p_v2.ckpt"
  static let textData = "qwen3.5_9b_q8p.ckpt-tensordata"
  static let embeddingFile = "qwen3.5_9b_embed_i8.bin"
  static let vaeStore = "flux2_vae_decoder_f16.ckpt"
  static let tokenizerFile = "qwen3.5_tokenizer.json"

  static func path(_ name: String) -> URL { ModelFiles.directory.appendingPathComponent(name) }

  /// Model files the pipeline needs that are not in the models folder yet.
  static func missingFiles() -> [String] {
    let required = [
      ditStore, ditStore + "-tensordata", loraStore, textStore, textData,
      embeddingFile, vaeStore, tokenizerFile,
    ]
    return required.filter { !FileManager.default.fileExists(atPath: path($0).path) }
  }

  private static var cachedTokenizer: BPETokenizer?
  static func tokenizer() throws -> BPETokenizer {
    if let cachedTokenizer { return cachedTokenizer }
    let tokenizer = try BPETokenizer(url: path(tokenizerFile))
    cachedTokenizer = tokenizer
    return tokenizer
  }

  /// MOSS's sigma schedule: shift 5 over the 1000-step training grid, snapped to the
  /// nearest training sigma, then 0. For 4 steps: 1.0, 0.910, 0.717, 0.024, 0.
  static func sigmas(steps: Int, shift: Double = 5) -> [Double] {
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

  /// Recently encoded prompts, newest last: generating again with the same prompt and
  /// a new seed skips the text encoder.
  private static var encodedPrompts: [(prompt: String, hidden: Tensor<Float16>)] = []
  static let encodedPromptLimit = 4

  /// Encodes the prompt with Qwen3.5: hidden states [tokens, 4096] on the CPU. Reuses the
  /// result for a prompt encoded recently unless `cached` is false.
  static func encode(
    prompt: String, warm: Bool = false, cached: Bool = true, log: (String) -> Void
  ) throws -> Tensor<Float16> {
    if cached, let index = encodedPrompts.firstIndex(where: { $0.prompt == prompt }) {
      let entry = encodedPrompts.remove(at: index)
      encodedPrompts.append(entry)
      log("text: \(entry.hidden.shape[0]) tokens (same prompt as before, reused)")
      return entry.hidden
    }
    let hidden = try encodeUncached(prompt: prompt, warm: warm, log: log)
    encodedPrompts.removeAll { $0.prompt == prompt }
    encodedPrompts.append((prompt, hidden))
    if encodedPrompts.count > encodedPromptLimit { encodedPrompts.removeFirst() }
    return hidden
  }

  private static func encodeUncached(prompt: String, warm: Bool, log: (String) -> Void) throws
    -> Tensor<Float16>
  {
    let t0 = Date()
    let ids = try tokenizer().mossPrompt(prompt)
    let embeddings = try Int8EmbeddingTable(url: path(embeddingFile)).lookup(ids)
    log(String(format: "text stage: tokenize + embed %.2f s", Date().timeIntervalSince(t0)))
    return try encode(embeddings: embeddings, warm: warm, log: log)
  }

  static func encode(embeddings: Tensor<Float16>, warm: Bool = false, log: (String) -> Void) throws
    -> Tensor<Float16>
  {
    EngineSettings.useStream(EngineSettings.textStream)
    let warmer = warm ? FileWarmer(path: path(textData).path) : nil
    warmer?.start()
    defer { warmer?.stop() }
    let length = embeddings.shape[0]
    var hidden: Tensor<Float16>?
    var failure: Error?
    var stageLog = ""
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(
        path(textStore).path, flags: .readOnly, externalStore: path(textData).path
      ) { store in
        do {
          let inputs = textInputs(graph: graph, embeddings: embeddings)
          var t = Date()
          let model = Qwen35TextEncoder(length: length)
          model.compile(inputs: inputs)
          let compile = Date().timeIntervalSince(t)
          t = Date()
          try store.read("text", model: model, strict: true, codec: [.jit, .q8p, .externalOnDemand])
          let load = Date().timeIntervalSince(t)
          t = Date()
          let output = model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self)
          hidden = output.rawValue.toCPU()
          stageLog = String(
            format: "text stage: build + compile %.2f s, load %.2f s, forward %.2f s", compile, load,
            Date().timeIntervalSince(t))
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
    log(stageLog)
    log("text: \(length) tokens")
    return hidden!
  }

  /// Text encoder inputs: embeddings, rotary table, zero delta-rule state, conv padding
  /// and the lower-triangle masks.
  static func textInputs(graph: DynamicGraph, embeddings: Tensor<Float16>) -> [DynamicGraph.AnyTensor] {
    let length = embeddings.shape[0]
    return [
      graph.variable(embeddings.toGPU(0)),
      graph.variable(qwen35Rotary(length: length).toGPU(0)),
      graph.variable(Tensor<Float>(Array(repeating: 0, count: 32 * 128 * 128), .CPU, .HWC(32, 128, 128)).toGPU(0)),
      graph.variable(Tensor<Float16>(Array(repeating: 0, count: 3 * 8_192), .CPU, .NHWC(1, 3, 1, 8_192)).toGPU(0)),
      graph.variable(qwen35LowerTriangles().toGPU(0)),
    ]
  }

  /// Samples latents [pixels, 128] with the DiT (+ LoRA if present).
  static func sample(
    context: Tensor<Float16>, request: Request, useLoRA: Bool, warm: Bool = false,
    log: (String) -> Void
  ) throws -> Tensor<Float16> {
    EngineSettings.useStream(EngineSettings.ditStream)
    let warmer = warm ? FileWarmer(path: path(ditStore + "-tensordata").path) : nil
    defer { warmer?.stop() }
    let grid = MOSSConfig.grid(forPixels: request.size)
    let pixels = grid * grid
    let textLength = context.shape[0]
    var rng = SeededGaussian(seed: request.seed)
    var x = (0..<(pixels * 128)).map { _ in Float(rng.next()) }
    let sigmas = sigmas(steps: request.steps)
    var failure: Error?
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(
        path(ditStore).path, flags: .readOnly,
        externalStore: ModelFiles.externalData(for: path(ditStore)).path
      ) { store in
        do {
          let contextVariable = graph.variable(context.toGPU(0))
          let textRotary = graph.variable(
            mossRotary(grid: grid, textLength: textLength, textOnly: true).toGPU(0))
          let rotary = graph.variable(mossRotary(grid: grid, textLength: textLength).toGPU(0))
          func latents() -> DynamicGraph.Tensor<Float16> {
            var t = Tensor<Float16>(.CPU, .WC(pixels, 128))
            t.withUnsafeMutableBytes { raw in
              let p = raw.bindMemory(to: Float16.self)
              for i in 0..<x.count { p[i] = Float16(x[i]) }
            }
            return graph.variable(t.toGPU(0))
          }
          let (model, _) = MOSSDiT(pixels: pixels, textLength: textLength, lora: useLoRA)
          let first: [DynamicGraph.AnyTensor] = [
            latents(), contextVariable, textRotary, rotary,
            graph.variable(mossTimeSinusoid(sigmas[0] * 1_000).toGPU(0)),
          ]
          model.compile(inputs: first)
          try store.read("dit", model: model, strict: !useLoRA, codec: ModelFiles.ditWeights.codec)
          if useLoRA {
            graph.openStore(path(loraStore).path, flags: .readOnly) { lora in
              lora.read("dit", model: model, codec: [.jit])
            }
          }
          for step in 0..<(sigmas.count - 1) {
            let t0 = Date()
            // Each step reads every block's weights again, front to back.
            warmer?.start()
            let time = graph.variable(mossTimeSinusoid(sigmas[step] * 1_000).toGPU(0))
            let velocity = model(inputs: latents(), contextVariable, textRotary, rotary, time)[0]
              .as(of: Float16.self).rawValue.toCPU()
            let dt = Float(sigmas[step + 1] - sigmas[step])
            velocity.withUnsafeBytes { raw in
              let v = raw.bindMemory(to: Float16.self)
              for i in 0..<x.count { x[i] += dt * Float(v[i]) }
            }
            log(
              "step \(step + 1)/\(sigmas.count - 1): "
                + String(format: "%.1f s", Date().timeIntervalSince(t0)))
          }
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
    var out = Tensor<Float16>(.CPU, .WC(pixels, 128))
    out.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<x.count { p[i] = Float16(x[i]) }
    }
    return out
  }

  /// Decodes transformer latents [pixels, 128] to an image.
  static func decode(latents: Tensor<Float16>, grid: Int) throws -> CGImage {
    var image: Tensor<Float16>?
    var failure: Error?
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(path(vaeStore).path, flags: .readOnly) { store in
        do {
          guard let mean = store.read("bn.running_mean", kind: .CPU),
            let variance = store.read("bn.running_var", kind: .CPU)
          else { throw SafeTensorsFile.Failure.missing("bn statistics") }
          let m = Tensor<Float>(from: mean)
          let v = Tensor<Float>(from: variance)
          let z = mossLatentsToVAE(
            latents, grid: grid, mean: (0..<128).map { m[$0] }, variance: (0..<128).map { v[$0] })
          let input = graph.variable(z.toGPU(0))
          let decoder = FLUX2Decoder(latentHeight: 2 * grid, latentWidth: 2 * grid)
          decoder.compile(inputs: input)
          try store.read("decoder", model: decoder, strict: true, codec: [.jit])
          image = decoder(inputs: input)[0].as(of: Float16.self).rawValue.toCPU()
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
    return try rgbImage(image!, side: 16 * grid)
  }

  static func rgbImage(_ tensor: Tensor<Float16>, side: Int) throws -> CGImage {
    var pixels = [UInt8](repeating: 255, count: side * side * 4)
    tensor.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      let plane = side * side
      for i in 0..<plane {
        for c in 0..<3 {
          let v = (Float(p[c * plane + i]) + 1) * 127.5
          pixels[i * 4 + c] = UInt8(max(0, min(255, v.rounded())))
        }
      }
    }
    let provider = CGDataProvider(data: Data(pixels) as CFData)!
    guard
      let image = CGImage(
        width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw SafeTensorsFile.Failure.badHeader("cannot build image") }
    return image
  }

  /// Full text-to-image run. Saves the PNG to Documents/Images.
  static func generate(_ request: Request, log: @escaping (String) -> Void) throws -> Result {
    EngineSettings.apply()
    let start = Date()
    let missing = missingFiles()
    guard missing.isEmpty else {
      throw PipelineError("model files not in the models folder yet: \(missing.joined(separator: ", "))")
    }
    log("prompt: \(request.prompt)")
    log("\(request.size)x\(request.size), \(request.steps) steps, seed \(request.seed)")
    var t = Date()
    let context = try autoreleasepool { try encode(prompt: request.prompt, log: log) }
    log(String(format: "text encoder: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let latents = try autoreleasepool {
      try sample(context: context, request: request, useLoRA: true, log: log)
    }
    log(String(format: "sampling: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let image = try autoreleasepool {
      try decode(latents: latents, grid: MOSSConfig.grid(forPixels: request.size))
    }
    log(String(format: "decode: %.1f s", Date().timeIntervalSince(t)))
    let file = try save(image)
    let seconds = Date().timeIntervalSince(start)
    log(String(format: "total: %.1f s, footprint %d MB", seconds, DeviceInfo.footprintMB()))
    return Result(image: image, file: file, seconds: seconds)
  }

  static func save(_ image: CGImage) throws -> URL {
    let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Images", isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let formatter = DateFormatter()
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.dateFormat = "MMdd-HHmmss"
    let url = folder.appendingPathComponent("GenLab-\(formatter.string(from: Date())).png")
    guard
      let destination = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw SafeTensorsFile.Failure.badHeader("cannot write PNG") }
    CGImageDestinationAddImage(destination, image, nil)
    CGImageDestinationFinalize(destination)
    return url
  }
}

struct PipelineError: Error, CustomStringConvertible {
  let description: String
  init(_ description: String) { self.description = description }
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
