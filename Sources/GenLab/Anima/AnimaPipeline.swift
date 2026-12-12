import CoreGraphics
import Foundation
import NNC

/// Anima Turbo v1.2's stages: Qwen3-0.6B -> LLM adapter (with T5 token ids) -> DiT ->
/// Qwen-Image VAE decoder. Each stage loads its weights and releases them when done.
/// Workflows chains them.
enum AnimaPipeline {
  /// Anima Turbo's defaults: 8 steps on ComfyUI's "simple" schedule, shift 3.
  static var defaultSampler: SamplerSettings { SamplerSettings(scheduler: .simple, steps: 8, shift: 3) }

  static let ditStore = "unet/anima_turbo_v1.2_i8x.ckpt"
  /// The LLM adapter lives in the DiT's file (graph "anima_adapter", blob "adapter_embedding").
  static var adapterStore: String { ditStore }
  // q8p, not i8x: int8 matmuls round activations, and Qwen3's outlier channels suffer.
  static let textStore = "te/anima_qwen3_0.6b_q8p.ckpt"
  /// The text encoder's file also holds the "embedding" table and both tokenizers
  /// ("tokenizer" for Qwen3, "t5_tokenizer" for the adapter's T5 ids).
  static let vaeStore = "vae/anima_vae_f16.ckpt"
  static let referenceFile = "anima-reference.safetensors"
  static let streamed: DynamicGraph.Store.Codec = [.jit, .i8x, .externalOnDemand]

  static func path(_ name: String) -> URL { ModelFiles.directory.appendingPathComponent(name) }

  static func missingFiles() -> [String] {
    [ditStore, textStore, vaeStore].filter { !FileManager.default.fileExists(atPath: path($0).path) }
  }

  private static var tokenizers: (BPETokenizer, UnigramTokenizer)?
  static func tokenize(_ prompt: String) throws -> (qwen: [Int32], t5: [Int32]) {
    if tokenizers == nil {
      tokenizers = (
        try BPETokenizer(data: ModelArchive.data("tokenizer", in: path(textStore))),
        try UnigramTokenizer(data: ModelArchive.data("t5_tokenizer", in: path(textStore)))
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
        file, flags: .readOnly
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
    let embeddings = try Int8EmbeddingTable(blob: "embedding", in: path(textStore)).lookup(ids)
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
    let tokens = try Int8EmbeddingTable(blob: "adapter_embedding", in: path(ditStore)).lookup(t5)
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

  /// Samples a latent [16, h, w] (normalized).
  static func sample(
    context: Tensor<Float16>, height h: Int, width w: Int, settings: SamplerSettings, loras: [LoRA] = [],
    log: (String) -> Void
  ) throws -> [Float] {
    let loraRank = loras.isEmpty ? nil : try Self.loraRank(loras)
    EngineSettings.useStream(EngineSettings.ditStream)
    let tokens = (h / 2) * (w / 2)
    let schedule = settings.sigmas
    let steps = schedule.count - 1
    var x = Sampling.noise(count: 16 * h * w, seed: settings.seed, sigma: schedule[0])
    try withStore(ditStore, external: true) { graph, store in
      let contextVariable = graph.variable(context.toGPU(0))
      let rotary = graph.variable(animaDiTRotary(height: h / 2, width: w / 2).toGPU(0))
      let model = AnimaDiT(tokens: tokens, loraRank: loraRank)
      model.compile(inputs: [
        graph.variable(patchify(x, height: h, width: w).toGPU(0)),
        graph.variable(animaTimeSinusoid(schedule[0]).toGPU(0)), contextVariable, rotary,
      ].map { $0 as DynamicGraph_Any })
      try store.read("anima_dit", model: model, strict: loraRank == nil, codec: streamed)
      if !loras.isEmpty { MOSSPipeline.loadLoRAs(model, graph: graph, loras: loras, graphName: "anima_dit") }
      RunProgress.current?.stage("sampling")
      for step in 0..<steps {
        try RunProgress.current?.checkCancelled()
        let t0 = Date()
        let sigma = schedule[step]
        let out = model(
          inputs: graph.variable(patchify(x, height: h, width: w).toGPU(0)),
          graph.variable(animaTimeSinusoid(sigma).toGPU(0)), contextVariable, rotary
        )[0].as(of: Float16.self).rawValue.toCPU()
        let v = unpatchify(out, height: h, width: w)
        if let progress = RunProgress.current, progress.wantsPreview {
          progress.preview(LatentPreview.anima(LatentPreview.denoised(x, velocity: v, sigma: sigma), height: h, width: w))
        }
        Sampling.step(&x, velocity: v, from: sigma, to: schedule[step + 1], sampler: settings.sampler)
        RunProgress.current?.step(step + 1, of: steps)
        log("step \(step + 1)/\(steps): " + String(format: "%.1f s", Date().timeIntervalSince(t0)))
      }
    }
    return x
  }

  /// The side-path rank for these LoRA stores stacked: each file's rank (from its first
  /// projection; imported LoRAs have one rank throughout) added up.
  static func loraRank(_ loras: [LoRA]) throws -> Int {
    var total = 0
    for lora in loras {
      var rank: Int?
      DynamicGraph().openStore(path(lora.file).path, flags: .readOnly) { store in
        rank = store.read("__anima_dit__[t-blocks.0.self_attn.q_proj.lora_down-0-0]", kind: .CPU)?.shape[0]
      }
      guard let rank else { throw PipelineError("\(lora.file) is not an Anima LoRA") }
      total += rank
    }
    return total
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
}
