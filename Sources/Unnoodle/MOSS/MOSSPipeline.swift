import CoreGraphics
import Foundation
import NNC

/// MOSS-Image's stages: Qwen3.5 text encoder, the MOSS DiT (with any stack of LoRAs, and
/// for edits a reference image), the FLUX.2 VAE encoder and decoder. Each stage loads its
/// weights (streamed on demand) and releases them when done. Workflows chains them.
enum MOSSPipeline {
  /// The defaults MOSS's 4-step LoRA was trained for, with a new random seed each time.
  static var defaultSampler: SamplerSettings { SamplerSettings(scheduler: .snapped, steps: 4, shift: 5) }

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
  /// The LoRAs the pipelines load by themselves (speed, edit, AnyPaint): never offered to add.
  static let builtInLoRAs: Set<String> = [loraStore, editLoRAStore, anyPaintLoRAStore]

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
      RunProgress.current?.markPromptCached()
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

  /// Samples latents [gridHeight · gridWidth, 128] with the DiT, any stack of LoRAs, and for
  /// an edit, a reference image whose per-block keys and values are computed first.
  /// `anyPaintLayout` places the reference as MOSS AnyPaint expects (see below).
  static func sample(
    context: Tensor<Float16>, gridHeight: Int, gridWidth: Int, settings: SamplerSettings,
    loras: [LoRA], reference: Reference?, keep: Keep? = nil,
    anyPaintLayout: Bool = false, warm: Bool = false,
    log: (String) -> Void
  ) throws -> Tensor<Float16> {
    EngineSettings.useStream(EngineSettings.ditStream)
    let warmer = warm ? FileWarmer(path: path(ditStore).path) : nil
    defer { warmer?.stop() }
    let pixels = gridHeight * gridWidth
    let textLength = context.shape[0]
    let sigmas = settings.sigmas
    let lora = loras.isEmpty ? nil : (loras: loras, ranks: try loraRanks(loras))
    let noise = Sampling.noise(count: pixels * 128, seed: settings.seed)
    var x = noise.map { $0 * Float(sigmas[0]) }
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
    var failure: Error?
    let graph = DynamicGraph()
    graph.withNoGrad {
      graph.openStore(path(ditStore).path, flags: .readOnly) { store in
        do {
          func loadLoRA(_ model: Model) {
            guard let lora else { return }
            loadLoRAs(model, graph: graph, loras: lora.loras)
          }
          // The reference's keys and values for every block, computed once at t = 0.
          var referenceKV: [DynamicGraph.AnyTensor] = []
          if let reference {
            RunProgress.current?.stage("reference")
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
          RunProgress.current?.stage("sampling")
          for step in 0..<(sigmas.count - 1) {
            try RunProgress.current?.checkCancelled()
            let t0 = Date()
            // Each step reads every block's weights again, front to back.
            warmer?.start()
            applyKeep(sigmas[step])
            let stepInputs = inputs(sigmas[step])
            let velocity = model(inputs: stepInputs[0], Array(stepInputs.dropFirst()))[0]
              .as(of: Float16.self).rawValue.toCPU()
            if reference != nil { log("velocity step \(step + 1): " + Parity.stats(velocity)) }
            let v = Parity.floats(velocity)
            if let progress = RunProgress.current, progress.wantsPreview {
              progress.preview(
                LatentPreview.moss(
                  LatentPreview.denoised(x, velocity: v, sigma: sigmas[step]), gridHeight: gridHeight, gridWidth: gridWidth))
            }
            Sampling.step(&x, velocity: v, from: sigmas[step], to: sigmas[step + 1], sampler: settings.sampler)
            RunProgress.current?.step(step + 1, of: sigmas.count - 1)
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

  /// Latent batch-norm statistics (mean, variance) per transformer channel, from a VAE store.
  static func latentStatistics(_ store: DynamicGraph.Store) throws -> (mean: [Float], variance: [Float]) {
    guard let mean = store.read("bn.running_mean", kind: .CPU),
      let variance = store.read("bn.running_var", kind: .CPU)
    else { throw SafeTensorsFile.Failure.missing("bn statistics") }
    let m = Tensor<Float>(from: mean)
    let v = Tensor<Float>(from: variance)
    return ((0..<128).map { m[$0] }, (0..<128).map { v[$0] })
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
    return try ImageOps.rgbImage(image!, width: 16 * gridWidth, height: 16 * gridHeight)
  }

  /// Encodes an image (sides multiples of 16) to normalized transformer latents.
  static func encodeImage(_ image: CGImage, width: Int, height: Int) throws -> Reference {
    let input = try ImageOps.planarTensor(image, width: width, height: height)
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
}
