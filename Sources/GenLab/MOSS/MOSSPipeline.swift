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
  static let loraStore = "loras/moss_image_4step_lora_f16.ckpt"
  /// Single file (tools/repack_models.py): weights, the "embedding" table and the "tokenizer".
  static let textStore = "te/qwen3.5_9b_q8p.ckpt"
  /// FLUX.2 VAE, encoder and decoder in one store.
  static let vaeStore = "vae/flux2_vae_f16.ckpt"
  static let encoderStore = vaeStore
  /// Moss-Image-Edit's LoRA; stacked on the 4-step LoRA at load.
  static let editLoRAStore = "loras/moss_image_edit_lora_f16.ckpt"
  /// MOSS AnyPaint's LoRA (rank 32); stacked on the 4-step LoRA at load.
  static let anyPaintLoRAStore = "loras/moss_anypaint_lora_f16.ckpt"

  static func path(_ name: String) -> URL { ModelFiles.directory.appendingPathComponent(name) }

  /// Model files the pipeline needs that are not in the models folder yet.
  static func missingFiles() -> [String] {
    let required = [ditStore, loraStore, textStore, vaeStore]
    return required.filter { !FileManager.default.fileExists(atPath: path($0).path) }
  }

  private static var cachedTokenizer: BPETokenizer?
  static func tokenizer() throws -> BPETokenizer {
    if let cachedTokenizer { return cachedTokenizer }
    let tokenizer = try BPETokenizer(data: ModelArchive.data("tokenizer", in: path(textStore)))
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
    let embeddings = try Int8EmbeddingTable(blob: "embedding", in: path(textStore)).lookup(ids)
    log(String(format: "text stage: tokenize + embed %.2f s", Date().timeIntervalSince(t0)))
    return try encode(embeddings: embeddings, warm: warm, log: log)
  }

  static func encode(embeddings: Tensor<Float16>, warm: Bool = false, log: (String) -> Void) throws
    -> Tensor<Float16>
  {
    EngineSettings.useStream(EngineSettings.textStream)
    let warmer = warm ? FileWarmer(path: path(textStore).path) : nil
    warmer?.start()
    defer { warmer?.stop() }
    let length = embeddings.shape[0]
    var hidden: Tensor<Float16>?
    var failure: Error?
    var stageLog = ""
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(path(textStore).path, flags: .readOnly) { store in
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

  /// Samples latents [pixels, 128] with the DiT (+ LoRA if present), square.
  static func sample(
    context: Tensor<Float16>, request: Request, useLoRA: Bool, warm: Bool = false,
    log: (String) -> Void
  ) throws -> Tensor<Float16> {
    let grid = MOSSConfig.grid(forPixels: request.size)
    return try sample(
      context: context, gridHeight: grid, gridWidth: grid, steps: request.steps,
      seed: request.seed, lora: useLoRA ? ([loraStore], .fourStep) : nil, reference: nil,
      warm: warm, log: log)
  }

  /// Regional editing: source latents [tokens · 128] and, per token, whether it is kept
  /// (outside the region). Kept tokens are reset to the source, noised to each step's
  /// sigma, before every step, and set to it exactly after the last.
  struct Keep {
    let latents: [Float]
    let mask: [Bool]
  }

  /// An edit's reference image: normalized latents [tokens, 128] on a grid.
  struct Reference {
    let latents: Tensor<Float16>
    let gridHeight: Int
    let gridWidth: Int
  }

  /// Samples latents [gridHeight · gridWidth, 128] with the DiT, a LoRA store, and for an
  /// edit, a reference image whose per-block keys and values are computed first.
  static func sample(
    context: Tensor<Float16>, gridHeight: Int, gridWidth: Int, steps: Int, seed: UInt64,
    lora: (stores: [String], ranks: MOSSLoRARanks)?, reference: Reference?, keep: Keep? = nil,
    anyPaintLayout: Bool = false, warm: Bool = false,
    log: (String) -> Void
  ) throws -> Tensor<Float16> {
    EngineSettings.useStream(EngineSettings.ditStream)
    let warmer = warm ? FileWarmer(path: path(ditStore).path) : nil
    defer { warmer?.stop() }
    let pixels = gridHeight * gridWidth
    let textLength = context.shape[0]
    var rng = SeededGaussian(seed: seed)
    var x = (0..<(pixels * 128)).map { _ in Float(rng.next()) }
    let noise = x
    /// Kept cells follow the source latents, noised to `sigma` with the same noise.
    func applyKeep(_ sigma: Double) {
      guard let keep else { return }
      let s = Float(sigma)
      for token in 0..<pixels where keep.mask[token] {
        for c in 0..<128 {
          let i = token * 128 + c
          x[i] = (1 - s) * keep.latents[i] + s * noise[i]
        }
      }
    }
    let sigmas = sigmas(steps: steps)
    var failure: Error?
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(path(ditStore).path, flags: .readOnly) { store in
        do {
          func loadLoRA(_ model: Model) {
            guard let lora else { return }
            loadLoRAs(model, graph: graph, files: lora.stores)
          }
          // The reference's keys and values for every block, computed once at t = 0.
          var referenceKV: [DynamicGraph.AnyTensor] = []
          if let reference {
            let t0 = Date()
            referenceKV = try autoreleasepool {
              let tokens = reference.gridHeight * reference.gridWidth
              let inputs: [DynamicGraph.AnyTensor] = [
                graph.variable(reference.latents.toGPU(0)),
                graph.variable(
                  mossReferenceRotary(
                    gridHeight: reference.gridHeight, gridWidth: reference.gridWidth,
                    registeredTo: anyPaintLayout ? (gridHeight, gridWidth) : nil
                  ).toGPU(0)),
                graph.variable(mossTimeSinusoid(0).toGPU(0)),
              ]
              let model = MOSSReferenceKV(tokens: tokens, lora: lora?.ranks)
              model.compile(inputs: inputs)
              log("reference: compiled, footprint \(DeviceInfo.footprintMB()) MB")
              try store.read("dit", model: model, strict: lora == nil, codec: ModelFiles.ditWeights.codec)
              log("reference: DiT weights mapped, footprint \(DeviceInfo.footprintMB()) MB")
              loadLoRA(model)
              log("reference: LoRA loaded, footprint \(DeviceInfo.footprintMB()) MB")
              let kv = Array(model(inputs: inputs[0], Array(inputs.dropFirst())).dropLast())
              log("reference: keys and values computed, footprint \(DeviceInfo.footprintMB()) MB")
              // Reading results back waits for the GPU. It must finish before this model,
              // and the LoRA weights it holds, are released at the end of this scope:
              // without the wait the first on-device edit decoded to a white image.
              log("reference latents: " + Parity.stats(reference.latents))
              for index in [0, 1, kv.count - 2, kv.count - 1] {
                let t = DynamicGraph.Tensor<Float16>(kv[index]).rawValue.toCPU()
                log("reference \(index % 2 == 0 ? "keys" : "values") block \(index / 2): " + Parity.stats(t))
              }
              return kv
            }
            log(String(format: "reference: %d tokens, %.1f s", reference.gridHeight * reference.gridWidth, Date().timeIntervalSince(t0)))
          }
          let contextVariable = graph.variable(context.toGPU(0))
          // AnyPaint's references use ComfyUI's default layout: the image at f = 0, the
          // text before it; Moss-Image-Edit's keep the text first ("text_start").
          let fOffset = anyPaintLayout ? -textLength : 0
          let textRotary = graph.variable(
            mossRotary(
              gridHeight: gridHeight, gridWidth: gridWidth, textLength: textLength, textOnly: true,
              fOffset: fOffset
            ).toGPU(0))
          let rotary = graph.variable(
            mossRotary(gridHeight: gridHeight, gridWidth: gridWidth, textLength: textLength, fOffset: fOffset)
              .toGPU(0))
          func latents() -> DynamicGraph.Tensor<Float16> {
            var t = Tensor<Float16>(.CPU, .WC(pixels, 128))
            t.withUnsafeMutableBytes { raw in
              let p = raw.bindMemory(to: Float16.self)
              for i in 0..<x.count { p[i] = Float16(x[i]) }
            }
            return graph.variable(t.toGPU(0))
          }
          let (model, _) = MOSSDiT(
            pixels: pixels, textLength: textLength, lora: lora != nil,
            loraRanks: lora?.ranks ?? .fourStep,
            references: reference.map { $0.gridHeight * $0.gridWidth } ?? 0)
          func inputs(_ sigma: Double) -> [DynamicGraph.AnyTensor] {
            [
              latents(), contextVariable, textRotary, rotary,
              graph.variable(mossTimeSinusoid(sigma * 1_000).toGPU(0)),
            ] + referenceKV
          }
          model.compile(inputs: inputs(sigmas[0]))
          try store.read("dit", model: model, strict: lora == nil, codec: ModelFiles.ditWeights.codec)
          loadLoRA(model)
          if reference != nil { log("sampling: model ready, footprint \(DeviceInfo.footprintMB()) MB") }
          for step in 0..<(sigmas.count - 1) {
            let t0 = Date()
            // Each step reads every block's weights again, front to back.
            warmer?.start()
            applyKeep(sigmas[step])
            let stepInputs = inputs(sigmas[step])
            let velocity = model(inputs: stepInputs[0], Array(stepInputs.dropFirst()))[0]
              .as(of: Float16.self).rawValue.toCPU()
            if reference != nil { log("velocity step \(step + 1): " + Parity.stats(velocity)) }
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
    applyKeep(0)
    var out = Tensor<Float16>(.CPU, .WC(pixels, 128))
    out.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<x.count { p[i] = Float16(x[i]) }
    }
    return out
  }

  /// Loads LoRA side paths from one or more LoRA files. With several, each side path is
  /// the files' paths stacked: lora_down rows and lora_up columns concatenated, so the
  /// LoRAs add up (the ranks in MOSSLoRARanks are the sums).
  static func loadLoRAs(_ model: Model, graph: DynamicGraph, files: [String]) {
    func withStores(_ index: Int, _ opened: [DynamicGraph.Store], _ body: ([DynamicGraph.Store]) -> Void) {
      guard index < files.count else { return body(opened) }
      graph.openStore(path(files[index]).path, flags: .readOnly) { store in
        withStores(index + 1, opened + [store], body)
      }
    }
    withStores(0, []) { stores in
      guard stores.count > 1 else {
        stores.first?.read("dit", model: model, codec: [.jit])
        return
      }
      stores[0].read("dit", model: model, codec: [.jit]) { name, _, _, _ in
        let down = name.contains(".lora_down")
        guard down || name.contains(".lora_up") else { return .continue(name) }
        let parts = stores.compactMap { $0.read(name, kind: .CPU) }.map { Tensor<Float16>(from: $0) }
        guard parts.count == stores.count else { return .fail }
        return .final(stackLoRA(parts, down: down))
      }
    }
  }

  /// lora_down [rank, in] parts stacked by rows, lora_up [out, rank] parts by columns.
  static func stackLoRA(_ parts: [Tensor<Float16>], down: Bool) -> Tensor<Float16> {
    let ranks = parts.map { down ? $0.shape[0] : $0.shape[1] }
    let other = down ? parts[0].shape[1] : parts[0].shape[0]
    let total = ranks.reduce(0, +)
    var out = Tensor<Float16>(.CPU, .NC(down ? total : other, down ? other : total))
    out.withUnsafeMutableBytes { outRaw in
      let o = outRaw.bindMemory(to: Float16.self)
      var column = 0
      for (part, rank) in zip(parts, ranks) {
        part.withUnsafeBytes { raw in
          let p = raw.bindMemory(to: Float16.self)
          if down {
            // Rows follow each other.
            for i in 0..<(rank * other) { o[column * other + i] = p[i] }
          } else {
            for row in 0..<other {
              for r in 0..<rank { o[row * total + column + r] = p[row * rank + r] }
            }
          }
        }
        column += rank
      }
    }
    return out
  }

  /// Latent batch-norm statistics (mean, variance) per transformer channel, from a VAE store.
  static func latentStatistics(_ store: DynamicGraph.Store) throws -> (mean: [Float], variance: [Float]) {
    guard let mean = store.read("bn.running_mean", kind: .CPU),
      let variance = store.read("bn.running_var", kind: .CPU)
    else { throw SafeTensorsFile.Failure.missing("bn statistics") }
    let m = Tensor<Float>(from: mean)
    let v = Tensor<Float>(from: variance)
    return ((0..<128).map { m[$0] }, (0..<128).map { v[$0] })
  }

  /// Decodes transformer latents [pixels, 128] to an image, square.
  static func decode(latents: Tensor<Float16>, grid: Int) throws -> CGImage {
    try decode(latents: latents, gridHeight: grid, gridWidth: grid)
  }

  /// Decodes transformer latents [gridHeight · gridWidth, 128] to an image.
  static func decode(latents: Tensor<Float16>, gridHeight: Int, gridWidth: Int) throws -> CGImage {
    var image: Tensor<Float16>?
    var failure: Error?
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(path(vaeStore).path, flags: .readOnly) { store in
        do {
          let statistics = try latentStatistics(store)
          let z = mossLatentsToVAE(
            latents, gridHeight: gridHeight, gridWidth: gridWidth, mean: statistics.mean,
            variance: statistics.variance)
          let input = graph.variable(z.toGPU(0))
          let decoder = FLUX2Decoder(latentHeight: 2 * gridHeight, latentWidth: 2 * gridWidth)
          decoder.compile(inputs: input)
          try store.read("decoder", model: decoder, strict: true, codec: [.jit])
          image = decoder(inputs: input)[0].as(of: Float16.self).rawValue.toCPU()
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
    return try rgbImage(image!, width: 16 * gridWidth, height: 16 * gridHeight)
  }

  /// Encodes an image (sides multiples of 16) to normalized transformer latents.
  static func encodeImage(_ image: CGImage, width: Int, height: Int) throws -> Reference {
    var pixels = [UInt8](repeating: 0, count: width * height * 4)
    guard
      let context = CGContext(
        data: &pixels, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw PipelineError("cannot draw the input image") }
    context.interpolationQuality = .high
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    var input = Tensor<Float16>(.CPU, .NCHW(1, 3, height, width))
    input.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      let plane = width * height
      for i in 0..<plane {
        for c in 0..<3 { p[c * plane + i] = Float16(Float(pixels[i * 4 + c]) / 127.5 - 1) }
      }
    }
    var result: Reference?
    var failure: Error?
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(path(encoderStore).path, flags: .readOnly) { store in
        do {
          let statistics = try latentStatistics(store)
          let x = graph.variable(input.toGPU(0))
          let encoder = FLUX2Encoder(height: height, width: width)
          encoder.compile(inputs: x)
          try store.read("encoder", model: encoder, strict: true, codec: [.jit])
          let encoded = encoder(inputs: x)[0].as(of: Float16.self).rawValue.toCPU()
          result = Reference(
            latents: vaeToMossLatents(
              encoded, gridHeight: height / 16, gridWidth: width / 16, mean: statistics.mean,
              variance: statistics.variance),
            gridHeight: height / 16, gridWidth: width / 16)
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
    return result!
  }

  /// Sides (multiples of 16) for an aspect ratio, about `area` pixels in total.
  static func dimensions(width: Int, height: Int, area: Double) -> (width: Int, height: Int) {
    let scale = (area / Double(width * height)).squareRoot()
    func round16(_ v: Double) -> Int { max(16, Int((v / 16).rounded()) * 16) }
    return (round16(Double(width) * scale), round16(Double(height) * scale))
  }

  /// Edits an image with an instruction (Moss-Image-Edit LoRA stacked on the 4-step LoRA):
  /// the image is encoded as a reference with its long side at most 512 pixels, the output
  /// keeps its aspect ratio at about size x size pixels. Saves the PNG to Documents/Images.
  static func edit(
    image: CGImage, prompt: String, size: Int = 768, steps: Int = 4, seed: UInt64,
    region: CGRect? = nil, log: @escaping (String) -> Void
  ) throws -> Result {
    EngineSettings.apply()
    let start = Date()
    let missing = (missingFiles() + [editLoRAStore, encoderStore]).filter {
      !FileManager.default.fileExists(atPath: path($0).path)
    }
    guard missing.isEmpty else {
      throw PipelineError("model files not in the models folder yet: \(missing.joined(separator: ", "))")
    }
    let longest = max(image.width, image.height)
    let referenceScale = min(1, 512 / Double(longest))
    let reference = dimensions(
      width: image.width, height: image.height,
      area: Double(image.width * image.height) * referenceScale * referenceScale)
    let output = dimensions(width: image.width, height: image.height, area: Double(size * size))
    log("edit: \(prompt)")
    log("input \(image.width)x\(image.height), reference \(reference.width)x\(reference.height), output \(output.width)x\(output.height), \(steps) steps, seed \(seed)")
    var t = Date()
    let context = try autoreleasepool { try encode(prompt: prompt, log: log) }
    log(String(format: "text encoder: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let encoded = try autoreleasepool { try encodeImage(image, width: reference.width, height: reference.height) }
    log(String(format: "image encoder: %.1f s", Date().timeIntervalSince(t)))
    // Regional edits: the whole image is edited and the original pasted back outside the
    // region (below). Keeping the region's surroundings in the latents as well (as
    // ComfyUI's noise mask does) broke 4-step edits: at the first step (sigma 1) the kept
    // cells are pure noise, so the model lays out a new scene inside the region that does
    // not line up with its surroundings. The edit LoRA keeps the layout on its own.
    var keep: Keep?
    if let region, useLatentKeep {
      t = Date()
      let source = try autoreleasepool { try encodeImage(image, width: output.width, height: output.height) }
      let mask = keepMask(region: region, gridHeight: output.height / 16, gridWidth: output.width / 16)
      keep = Keep(latents: Parity.floats(source.latents), mask: mask)
      log(
        String(format: "region %.2f,%.2f to %.2f,%.2f: %d of %d cells regenerated, source encoded in %.1f s",
          region.minX, region.minY, region.maxX, region.maxY, mask.filter { !$0 }.count, mask.count,
          Date().timeIntervalSince(t)))
    }
    t = Date()
    let latents = try autoreleasepool {
      try sample(
        context: context, gridHeight: output.height / 16, gridWidth: output.width / 16,
        steps: steps, seed: seed, lora: ([loraStore, editLoRAStore], .edit), reference: encoded, keep: keep,
        log: log)
    }
    log(String(format: "sampling: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    var result = try autoreleasepool {
      try decode(latents: latents, gridHeight: output.height / 16, gridWidth: output.width / 16)
    }
    if let region {
      result = try composite(result, over: image, region: region)
      log("region \(region.minX),\(region.minY) to \(region.maxX),\(region.maxY): edited image kept inside, original pasted outside")
    }
    log(String(format: "decode: %.1f s", Date().timeIntervalSince(t)))
    let file = try save(result)
    let seconds = Date().timeIntervalSince(start)
    log(String(format: "total: %.1f s, footprint %d MB", seconds, DeviceInfo.footprintMB()))
    return Result(image: result, file: file, seconds: seconds)
  }

  /// RGBA bytes of an image drawn at width x height (row 0 at the top).
  static func drawPixels(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
    var data = [UInt8](repeating: 0, count: width * height * 4)
    guard
      let context = CGContext(
        data: &data, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw PipelineError("cannot draw the image") }
    context.interpolationQuality = .high
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    return data
  }

  static func makeImage(_ pixels: [UInt8], width: Int, height: Int) throws -> CGImage {
    let provider = CGDataProvider(data: Data(pixels) as CFData)!
    guard
      let image = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw PipelineError("cannot build an image") }
    return image
  }

  /// Repaints a region with MOSS AnyPaint (stacked on the 4-step LoRA), as the
  /// ComfyUI-MOSS-AnyPaint node prepares it: the source stretched over the output canvas,
  /// the region generated (latent cells touching it; the rest held to the source each
  /// step), and a clean reference with the region filled with the median colour of the
  /// rest, at most 384 pixels on its long side, registered to the output grid. `prompt`
  /// describes the whole finished image. `region` is normalized, origin top left.
  static func paint(
    image: CGImage, region: CGRect, prompt: String, size: Int = 768, steps: Int = 4, seed: UInt64,
    log: @escaping (String) -> Void
  ) throws -> Result {
    EngineSettings.apply()
    let start = Date()
    let missing = (missingFiles() + [anyPaintLoRAStore, encoderStore]).filter {
      !FileManager.default.fileExists(atPath: path($0).path)
    }
    guard missing.isEmpty else {
      throw PipelineError("model files not in the models folder yet: \(missing.joined(separator: ", "))")
    }
    let output = dimensions(width: image.width, height: image.height, area: Double(size * size))
    let gridHeight = output.height / 16
    let gridWidth = output.width / 16
    // The canvas: the source stretched to the output; region pixels are generated.
    var known = try drawPixels(image, width: output.width, height: output.height)
    let box = CGRect(
      x: region.minX * Double(output.width), y: region.minY * Double(output.height),
      width: region.width * Double(output.width), height: region.height * Double(output.height))
    func generated(_ x: Int, _ y: Int) -> Bool { box.contains(CGPoint(x: Double(x) + 0.5, y: Double(y) + 0.5)) }
    // Median colour of the kept pixels, per channel.
    var histograms = [[Int]](repeating: [Int](repeating: 0, count: 256), count: 3)
    var keptCount = 0
    for y in 0..<output.height {
      for x in 0..<output.width where !generated(x, y) {
        let i = (y * output.width + x) * 4
        for c in 0..<3 { histograms[c][Int(known[i + c])] += 1 }
        keptCount += 1
      }
    }
    let median = histograms.map { histogram -> UInt8 in
      var seen = 0
      for (value, count) in histogram.enumerated() {
        seen += count
        if 2 * seen >= keptCount { return UInt8(value) }
      }
      return 127
    }
    let source = try makeImage(known, width: output.width, height: output.height)
    for y in 0..<output.height {
      for x in 0..<output.width where generated(x, y) {
        let i = (y * output.width + x) * 4
        for c in 0..<3 { known[i + c] = keptCount > 0 ? median[c] : 127 }
      }
    }
    let condition = try makeImage(known, width: output.width, height: output.height)
    let scale = min(1, 384 / Double(max(output.width, output.height)))
    let referenceWidth = max(16, Int((Double(output.width) * scale).rounded()) / 16 * 16)
    let referenceHeight = max(16, Int((Double(output.height) * scale).rounded()) / 16 * 16)
    log("paint: \(prompt)")
    log(
      "input \(image.width)x\(image.height), output \(output.width)x\(output.height), reference \(referenceWidth)x\(referenceHeight), "
        + String(format: "region %.2f,%.2f to %.2f,%.2f, ", region.minX, region.minY, region.maxX, region.maxY)
        + "\(steps) steps, seed \(seed)")
    var t = Date()
    let context = try autoreleasepool { try encode(prompt: prompt, log: log) }
    log(String(format: "text encoder: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let sourceLatents = try autoreleasepool { try encodeImage(source, width: output.width, height: output.height) }
    let reference = try autoreleasepool { try encodeImage(condition, width: referenceWidth, height: referenceHeight) }
    let mask = keepMask(region: region, gridHeight: gridHeight, gridWidth: gridWidth)
    log(
      String(format: "image encoder: %.1f s, ", Date().timeIntervalSince(t))
        + "\(mask.filter { !$0 }.count) of \(mask.count) cells regenerated")
    t = Date()
    let latents = try autoreleasepool {
      try sample(
        context: context, gridHeight: gridHeight, gridWidth: gridWidth, steps: steps, seed: seed,
        lora: ([loraStore, anyPaintLoRAStore], .anyPaint), reference: reference,
        keep: Keep(latents: Parity.floats(sourceLatents.latents), mask: mask), anyPaintLayout: true,
        log: log)
    }
    log(String(format: "sampling: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let result = try autoreleasepool { try decode(latents: latents, gridHeight: gridHeight, gridWidth: gridWidth) }
    log(String(format: "decode: %.1f s", Date().timeIntervalSince(t)))
    let file = try save(result)
    let seconds = Date().timeIntervalSince(start)
    log(String(format: "total: %.1f s, footprint %d MB", seconds, DeviceInfo.footprintMB()))
    return Result(image: result, file: file, seconds: seconds)
  }

  /// Whether regional edits also hold the latents outside the region (off: see `edit`).
  static var useLatentKeep = false

  /// Per latent cell (16x16 pixels), true when the cell is kept: it does not touch the
  /// region (normalized 0-1, origin top left). A cell is regenerated if any of its
  /// pixels is in the region.
  static func keepMask(region: CGRect, gridHeight: Int, gridWidth: Int) -> [Bool] {
    (0..<(gridHeight * gridWidth)).map { token in
      let y = token / gridWidth
      let x = token % gridWidth
      let cell = CGRect(
        x: Double(x) / Double(gridWidth), y: Double(y) / Double(gridHeight),
        width: 1 / Double(gridWidth), height: 1 / Double(gridHeight))
      return !cell.intersects(region)
    }
  }

  /// The edited image inside the region, the original outside it, blended over a soft
  /// edge (24 px) just inside the region, so pixels outside it are exactly the original.
  static func composite(_ edited: CGImage, over original: CGImage, region: CGRect) throws -> CGImage {
    let width = edited.width
    let height = edited.height
    func pixels(_ image: CGImage) throws -> [UInt8] {
      var data = [UInt8](repeating: 0, count: width * height * 4)
      guard
        let context = CGContext(
          data: &data, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
      else { throw PipelineError("cannot draw for the composite") }
      context.interpolationQuality = .high
      context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
      return data
    }
    let a = try pixels(edited)
    let b = try pixels(original)
    var out = [UInt8](repeating: 255, count: width * height * 4)
    let feather = 24.0
    let rect = CGRect(
      x: region.minX * Double(width), y: region.minY * Double(height),
      width: region.width * Double(width), height: region.height * Double(height))
    for y in 0..<height {
      for x in 0..<width {
        let px = Double(x) + 0.5
        let py = Double(y) + 0.5
        // Distance inside the region's nearest edge; 0 or less is outside.
        let inside = min(px - rect.minX, rect.maxX - px, py - rect.minY, rect.maxY - py)
        let w = max(0, min(1, inside / feather))
        let i = (y * width + x) * 4
        for c in 0..<3 {
          out[i + c] = UInt8((Double(a[i + c]) * w + Double(b[i + c]) * (1 - w)).rounded())
        }
      }
    }
    let provider = CGDataProvider(data: Data(out) as CFData)!
    guard
      let image = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw PipelineError("cannot build the composite") }
    return image
  }

  static func rgbImage(_ tensor: Tensor<Float16>, side: Int) throws -> CGImage {
    try rgbImage(tensor, width: side, height: side)
  }

  static func rgbImage(_ tensor: Tensor<Float16>, width: Int, height: Int) throws -> CGImage {
    var pixels = [UInt8](repeating: 255, count: width * height * 4)
    tensor.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      let plane = width * height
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
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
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
