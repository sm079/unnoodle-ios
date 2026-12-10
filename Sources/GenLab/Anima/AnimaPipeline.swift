import CoreGraphics
import Foundation
import NNC

/// Text-to-image with Anima Turbo v1.2: Qwen3-0.6B -> LLM adapter (with T5 token ids) ->
/// DiT, sampled with Euler on the "simple" schedule (shift 3) -> Qwen-Image VAE decoder.
/// Each stage loads its weights and releases them when done.
enum AnimaPipeline {
  static let ditStore = "anima_turbo_v1.2_i8x.ckpt"
  static let adapterStore = "anima_adapter_f16.ckpt"
  static let adapterEmbedding = "anima_adapter_embed_i8.bin"
  // q8p, not i8x: int8 matmuls round activations, and Qwen3's outlier channels suffer.
  static let textStore = "anima_qwen3_0.6b_q8p.ckpt"
  static let textEmbedding = "anima_qwen3_embed_i8.bin"
  static let vaeStore = "anima_vae_decoder_f16.ckpt"
  static let qwenTokenizerFile = "anima_qwen_tokenizer.json"
  static let t5TokenizerFile = "anima_t5_tokenizer.json"
  static let referenceFile = "anima-reference.safetensors"
  static let streamed: DynamicGraph.Store.Codec = [.jit, .i8x, .externalOnDemand]

  static func path(_ name: String) -> URL { ModelFiles.directory.appendingPathComponent(name) }

  static func missingFiles() -> [String] {
    [
      ditStore, ditStore + "-tensordata", adapterStore, adapterEmbedding, textStore,
      textStore + "-tensordata", textEmbedding, vaeStore, qwenTokenizerFile, t5TokenizerFile,
    ].filter { !FileManager.default.fileExists(atPath: path($0).path) }
  }

  private static var tokenizers: (BPETokenizer, UnigramTokenizer)?
  static func tokenize(_ prompt: String) throws -> (qwen: [Int32], t5: [Int32]) {
    if tokenizers == nil {
      tokenizers = (
        try BPETokenizer(url: path(qwenTokenizerFile)),
        try UnigramTokenizer(url: path(t5TokenizerFile))
      )
    }
    let (qwen, t5) = tokenizers!
    let ids = qwen.encode(prompt)
    return (ids.isEmpty ? [151_643] : ids, t5.encode(prompt))
  }

  /// Runs `body` with a store open, inside a fresh graph without gradients.
  static func withStore<T>(_ name: String, external: Bool, _ body: (DynamicGraph, DynamicGraph.Store) throws -> T)
    throws -> T
  {
    var result: Result<T, Error> = .failure(PipelineError("store \(name) did not open"))
    let graph = DynamicGraph()
    let file = path(name).path
    graph.withNoGrad {
      let opened = graph.openStore(
        file, flags: .readOnly, externalStore: external ? file + "-tensordata" : nil
      ) { store in
        result = Result { try body(graph, store) }
      }
      if case .failure(let error) = opened { result = .failure(PipelineError("cannot open \(name): \(error)")) }
    }
    return try result.get()
  }

  /// Qwen3 hidden states [Lq, 1024] for the prompt's Qwen token ids.
  static func encodeText(_ ids: [Int32]) throws -> Tensor<Float16> {
    EngineSettings.useStream(EngineSettings.textStream)
    let embeddings = try Int8EmbeddingTable(url: path(textEmbedding)).lookup(ids)
    return try withStore(textStore, external: true) { graph, store in
      let inputs: [DynamicGraph.AnyTensor] = [
        graph.variable(embeddings.toGPU(0)),
        graph.variable(animaRotary(length: ids.count, headDim: 128, theta: 1_000_000).toGPU(0)),
      ]
      let model = AnimaTextEncoder(length: ids.count)
      model.compile(inputs: inputs)
      try store.read("anima_te", model: model, strict: true, codec: [.jit, .q8p, .externalOnDemand])
      return model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self).rawValue
        .toCPU()
    }
  }

  /// DiT context [512, 1024]: the adapter's output for the T5 ids, zero padded.
  static func adapt(_ hidden: Tensor<Float16>, t5: [Int32]) throws -> Tensor<Float16> {
    let tokens = try Int8EmbeddingTable(url: path(adapterEmbedding)).lookup(t5)
    let lt = t5.count
    let ls = hidden.shape[0]
    let out: Tensor<Float16> = try withStore(adapterStore, external: false) { graph, store in
      let inputs: [DynamicGraph.AnyTensor] = [
        graph.variable(tokens.toGPU(0)), graph.variable(hidden.toGPU(0)),
        graph.variable(animaRotary(length: lt, headDim: 64, theta: 10_000).toGPU(0)),
        graph.variable(animaRotary(length: ls, headDim: 64, theta: 10_000).toGPU(0)),
      ]
      let model = AnimaAdapter(targetLength: lt, sourceLength: ls)
      model.compile(inputs: inputs)
      try store.read("anima_adapter", model: model, strict: true, codec: [.jit])
      return model(inputs: inputs[0], Array(inputs.dropFirst()))[0].as(of: Float16.self).rawValue
        .toCPU()
    }
    var context = Tensor<Float16>(.CPU, .WC(AnimaConfig.contextLength, 1_024))
    context.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<p.count { p[i] = 0 }
      out.withUnsafeBytes { source in
        let s = source.bindMemory(to: Float16.self)
        for i in 0..<min(s.count, p.count) { p[i] = s[i] }
      }
    }
    return context
  }

  /// 2x2 patches [L, 68] of a latent [16, h, w] plus a zero mask channel, (c, p1, p2) order.
  static func patchify(_ x: [Float], height h: Int, width w: Int) -> Tensor<Float16> {
    let hp = h / 2
    let wp = w / 2
    var t = Tensor<Float16>(.CPU, .WC(hp * wp, 68))
    t.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<p.count { p[i] = 0 }
      for y in 0..<hp {
        for xx in 0..<wp {
          let row = (y * wp + xx) * 68
          for c in 0..<16 {
            for m in 0..<2 {
              for n in 0..<2 {
                p[row + c * 4 + m * 2 + n] = Float16(x[(c * h + 2 * y + m) * w + 2 * xx + n])
              }
            }
          }
        }
      }
    }
    return t
  }

  /// Velocity [16, h, w] from the DiT output [L, 64] in (p1, p2, c) order.
  static func unpatchify(_ out: Tensor<Float16>, height h: Int, width w: Int) -> [Float] {
    let wp = w / 2
    var v = [Float](repeating: 0, count: 16 * h * w)
    out.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for y in 0..<(h / 2) {
        for xx in 0..<wp {
          let row = (y * wp + xx) * 64
          for m in 0..<2 {
            for n in 0..<2 {
              for c in 0..<16 {
                v[(c * h + 2 * y + m) * w + 2 * xx + n] = Float(p[row + m * 32 + n * 16 + c])
              }
            }
          }
        }
      }
    }
    return v
  }

  /// The "simple" sigma schedule with shift 3, as ComfyUI: `steps` sigmas, then 0.
  static func sigmas(steps: Int, shift: Double = 3) -> [Double] {
    let table = (1...1_000).map { i -> Double in
      let t = Double(i) / 1_000
      return shift * t / (1 + (shift - 1) * t)
    }
    let stride = 1_000 / Double(steps)
    return (0..<steps).map { Double(Float(table[table.count - 1 - Int(Double($0) * stride)])) } + [0]
  }

  /// Samples a latent [16, h, w] (normalized) with Euler.
  static func sample(
    context: Tensor<Float16>, height h: Int, width w: Int, steps: Int, seed: UInt64,
    log: (String) -> Void
  ) throws -> [Float] {
    EngineSettings.useStream(EngineSettings.ditStream)
    let tokens = (h / 2) * (w / 2)
    var rng = SeededGaussian(seed: seed)
    let schedule = sigmas(steps: steps)
    var x = (0..<(16 * h * w)).map { _ in Float(rng.next()) * Float(schedule[0]) }
    try withStore(ditStore, external: true) { graph, store in
      let contextVariable = graph.variable(context.toGPU(0))
      let rotary = graph.variable(animaDiTRotary(height: h / 2, width: w / 2).toGPU(0))
      let model = AnimaDiT(tokens: tokens)
      model.compile(inputs: [
        graph.variable(patchify(x, height: h, width: w).toGPU(0)),
        graph.variable(animaTimeSinusoid(schedule[0]).toGPU(0)), contextVariable, rotary,
      ].map { $0 as DynamicGraph_Any })
      try store.read("anima_dit", model: model, strict: true, codec: streamed)
      for step in 0..<steps {
        let t0 = Date()
        let sigma = schedule[step]
        let out = model(
          inputs: graph.variable(patchify(x, height: h, width: w).toGPU(0)),
          graph.variable(animaTimeSinusoid(sigma).toGPU(0)), contextVariable, rotary
        )[0].as(of: Float16.self).rawValue.toCPU()
        let v = unpatchify(out, height: h, width: w)
        let next = schedule[step + 1]
        for i in 0..<x.count {
          let denoised = x[i] - v[i] * Float(sigma)
          x[i] = next == 0 ? denoised : x[i] + (x[i] - denoised) / Float(sigma) * Float(next - sigma)
        }
        log("step \(step + 1)/\(steps): " + String(format: "%.1f s", Date().timeIntervalSince(t0)))
      }
    }
    return x
  }

  /// Image [3, 8h, 8w] in about [-1, 1] from a raw latent [16, h, w].
  static func decode(raw z: [Float], height h: Int, width w: Int) throws -> Tensor<Float16> {
    var latent = Tensor<Float16>(.CPU, .NCHW(1, 16, h, w))
    latent.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<z.count { p[i] = Float16(z[i]) }
    }
    return try withStore(vaeStore, external: false) { graph, store in
      let input = graph.variable(latent.toGPU(0))
      let decoder = AnimaVAEDecoder(latentHeight: h, latentWidth: w)
      decoder.compile(inputs: input)
      try store.read("anima_vae", model: decoder, strict: true, codec: [.jit])
      return decoder(inputs: input)[0].as(of: Float16.self).rawValue.toCPU()
    }
  }

  /// Full text-to-image run; saves the PNG to Documents/Images.
  static func generate(prompt: String, size: Int = 1_024, steps: Int = 8, seed: UInt64, log: @escaping (String) -> Void)
    throws -> MOSSPipeline.Result
  {
    EngineSettings.apply()
    let start = Date()
    let missing = missingFiles()
    guard missing.isEmpty else {
      throw PipelineError("model files not in the models folder yet: \(missing.joined(separator: ", "))")
    }
    log("model: Anima Turbo v1.2")
    log("prompt: \(prompt)")
    log("\(size)x\(size), \(steps) steps, seed \(seed)")
    var t = Date()
    let (qwen, t5) = try tokenize(prompt)
    let hidden = try autoreleasepool { try encodeText(qwen) }
    let context = try autoreleasepool { try adapt(hidden, t5: t5) }
    log("text: \(qwen.count) Qwen + \(t5.count) T5 tokens, " + String(format: "%.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let h = size / 8
    let latent = try autoreleasepool {
      try sample(context: context, height: h, width: h, steps: steps, seed: seed, log: log)
    }
    log(String(format: "sampling: %.1f s", Date().timeIntervalSince(t)))
    t = Date()
    let raw = latent.enumerated().map { i, v in
      let c = i / (h * h)
      return v * AnimaConfig.latentStd[c] + AnimaConfig.latentMean[c]
    }
    let pixels = try autoreleasepool { try decode(raw: raw, height: h, width: h) }
    let image = try MOSSPipeline.rgbImage(pixels, side: size)
    log(String(format: "decode: %.1f s", Date().timeIntervalSince(t)))
    let file = try MOSSPipeline.save(image)
    let seconds = Date().timeIntervalSince(start)
    log(String(format: "total: %.1f s, footprint %d MB", seconds, DeviceInfo.footprintMB()))
    return MOSSPipeline.Result(image: image, file: file, seconds: seconds)
  }
}
