import Foundation
import NNC

/// The model a LoRA file is for.
enum LoRAFamily: String {
  case moss, anima

  /// The DiT graph the LoRA side paths load into.
  var graph: String { self == .moss ? "dit" : "anima_dit" }

  /// Imported files are named "<name>.<family>.ckpt"; files synced from the PC are MOSS
  /// unless their name says Anima.
  static func of(file: String) -> LoRAFamily {
    let name = (file as NSString).lastPathComponent.lowercased()
    if name.hasSuffix(".anima.ckpt") || name.contains("anima") { return .anima }
    return .moss
  }
}

/// Converts a LoRA from the formats people share (kohya `lora_down`/`lora_up`/`alpha`,
/// PEFT `lora_A`/`lora_B`, with ComfyUI or diffusers prefixes) into the app's store, once,
/// on import. The result has the layout of the app's graphs: MOSS's q/k/v fused (downs
/// stacked, ups block-diagonal), rotary q/k rows interleaved like the base weights, alpha /
/// rank folded into lora_up, every block present (zeros where the LoRA had nothing) at one
/// rank. The original file is not kept: converting at every load would cost each run time
/// and memory, and the original stays wherever it was picked from.
enum LoRAImport {
  struct Result {
    let file: String
    let family: LoRAFamily
    let modules: Int
    let rank: Int
    let skipped: Int
  }

  /// Converted imports; not mirrored from the share folder, so syncing never deletes them.
  static var folder: URL { ModelFiles.directory.appendingPathComponent("imported-loras", isDirectory: true) }

  // MARK: Modules

  /// A projection a LoRA can target: its name in the app's graph and its shape.
  struct Module {
    let name: String
    let input: Int
    let output: Int
  }

  static func modules(_ family: LoRAFamily) -> [Module] {
    switch family {
    case .moss:
      let w = MOSSConfig.width, f = MOSSConfig.ffn
      return (0..<MOSSConfig.layers).flatMap { n -> [Module] in
        let p = "layers.\(n).proj."
        return [
          // Some MOSS LoRAs train the fused projection directly.
          Module(name: p + "qkv", input: w, output: 3 * w),
          Module(name: p + "q", input: w, output: w), Module(name: p + "k", input: w, output: w),
          Module(name: p + "v", input: w, output: w), Module(name: p + "o", input: w, output: w),
          Module(name: p + "ffn_up_gate", input: w, output: 2 * f), Module(name: p + "ffn_down", input: f, output: w),
        ]
      }
    case .anima:
      let w = AnimaConfig.ditWidth, c = AnimaConfig.teWidth, f = AnimaConfig.ditFFN
      return (0..<AnimaConfig.ditLayers).flatMap { n -> [Module] in
        let p = "blocks.\(n)."
        var out: [Module] = []
        for proj in ["q_proj", "k_proj", "v_proj", "output_proj"] {
          out.append(Module(name: p + "self_attn." + proj, input: w, output: w))
        }
        out.append(Module(name: p + "cross_attn.q_proj", input: w, output: w))
        out.append(Module(name: p + "cross_attn.k_proj", input: c, output: w))
        out.append(Module(name: p + "cross_attn.v_proj", input: c, output: w))
        out.append(Module(name: p + "cross_attn.output_proj", input: w, output: w))
        out.append(Module(name: p + "mlp.layer1", input: w, output: f))
        out.append(Module(name: p + "mlp.layer2", input: f, output: w))
        return out
      }
    }
  }

  /// "layers.0.proj.q" and "lora_unet_layers_0_proj_q" compare equal.
  private static func flat(_ s: String) -> String {
    s.lowercased().replacingOccurrences(of: ".", with: "_").replacingOccurrences(of: "-", with: "_")
  }

  private static let prefixes = [
    "model.diffusion_model.", "diffusion_model.", "base_model.model.", "transformer.", "net.", "lora_unet_",
    "lora_transformer_", "unet.",
  ]

  /// Source key → (module part, role) for the LoRA suffixes we know.
  private static func split(_ key: String) -> (module: String, role: String)? {
    let suffixes: [(String, String)] = [
      (".lora_down.weight", "down"), (".lora_up.weight", "up"), (".alpha", "alpha"),
      (".lora_A.default.weight", "down"), (".lora_B.default.weight", "up"),
      (".lora_A.weight", "down"), (".lora_B.weight", "up"),
    ]
    for (suffix, role) in suffixes where key.hasSuffix(suffix) {
      var module = String(key.dropLast(suffix.count))
      for prefix in prefixes where module.hasPrefix(prefix) { module = String(module.dropFirst(prefix.count)) }
      return (module, role)
    }
    return nil
  }

  // MARK: Import

  /// Converts `url` into the imported folder and returns what was written.
  static func importFile(_ url: URL, log: (String) -> Void = { _ in }) throws -> Result {
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let source = try SafeTensorsFile(url: url)

    // Group the file's tensors by module.
    var groups: [String: [String: String]] = [:]  // flat module → role → key
    for key in source.entries.keys {
      guard let (module, role) = split(key) else { continue }
      groups[flat(module), default: [:]][role] = key
    }
    guard !groups.isEmpty else { throw PipelineError("\(url.lastPathComponent) has no LoRA weights") }

    // Which model: the one whose projections the file names most.
    let candidates: [(LoRAFamily, Int)] = [LoRAFamily.moss, .anima].map { family in
      (family, modules(family).filter { groups[flat($0.name)] != nil }.count)
    }
    guard let (family, matched) = candidates.max(by: { $0.1 < $1.1 }), matched > 0 else {
      throw PipelineError("\(url.lastPathComponent) isn't a LoRA for MOSS-Image or Anima")
    }
    let targets = modules(family)
    let known = Set(targets.map { flat($0.name) })
    let skipped = groups.keys.filter { !known.contains($0) }.count
    log("\(url.lastPathComponent): \(family.rawValue) LoRA, \(matched) of \(targets.count) projections")

    // Read each module's (down, up · alpha / rank) and check its shape.
    var pairs: [String: (down: [Float], up: [Float], rank: Int)] = [:]
    for m in targets {
      guard let g = groups[flat(m.name)], let downKey = g["down"], let upKey = g["up"] else { continue }
      let downEntry = try source.entry(downKey), upEntry = try source.entry(upKey)
      let rank = downEntry.shape.first ?? 0
      guard downEntry.shape.count == 2, upEntry.shape.count == 2, downEntry.shape[1] == m.input,
        upEntry.shape[0] == m.output, upEntry.shape[1] == rank, rank > 0
      else {
        throw PipelineError(
          "\(m.name): shapes \(downEntry.shape) / \(upEntry.shape) don't match \(family.rawValue) (\(m.input) → \(m.output))")
      }
      var up = try source.floats(upKey)
      if let alphaKey = g["alpha"], let alpha = try source.floats(alphaKey).first {
        let scale = alpha / Float(rank)
        for i in 0..<up.count { up[i] *= scale }
      }
      pairs[m.name] = (try source.floats(downKey), up, rank)
    }
    let rank = pairs.values.map(\.rank).max() ?? 0

    // Write the store.
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let base = (url.deletingPathExtension().lastPathComponent)
      .replacingOccurrences(of: " ", with: "_").replacingOccurrences(of: "/", with: "_")
    let fileName = "\(base).\(family.rawValue).ckpt"
    let target = folder.appendingPathComponent(fileName)
    try? FileManager.default.removeItem(at: target)
    var failure: Error?
    let graph = DynamicGraph()
    graph.openStore(target.path) { store in
      do {
        switch family {
        case .moss: try writeMOSS(store, pairs: pairs, rank: rank)
        case .anima: try writeAnima(store, pairs: pairs, rank: rank)
        }
      } catch {
        failure = error
      }
    }
    if let failure {
      try? FileManager.default.removeItem(at: target)
      throw failure
    }
    return Result(file: "imported-loras/\(fileName)", family: family, modules: matched, rank: rank, skipped: skipped)
  }

  // MARK: Writing

  private static func tensor(_ values: [Float], rows: Int, cols: Int) -> Tensor<Float16> {
    var t = Tensor<Float16>(.CPU, .NC(rows, cols))
    t.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<(rows * cols) { p[i] = Float16(values[i]) }
    }
    return t
  }

  /// down [rank, in] padded with zero rows to `rank`.
  private static func paddedDown(_ pair: (down: [Float], up: [Float], rank: Int)?, input: Int, rank: Int) -> [Float] {
    var out = [Float](repeating: 0, count: rank * input)
    if let pair { for i in 0..<(pair.rank * input) { out[i] = pair.down[i] } }
    return out
  }

  /// up [out, rank] padded with zero columns to `rank`, written into `dst` at row `rowOffset`
  /// and column `colOffset` of a [dstRows, dstCols] matrix.
  private static func place(
    _ pair: (down: [Float], up: [Float], rank: Int)?, output: Int, into dst: inout [Float], dstCols: Int,
    rowOffset: Int, colOffset: Int
  ) {
    guard let pair else { return }
    for row in 0..<output {
      for r in 0..<pair.rank { dst[(rowOffset + row) * dstCols + colOffset + r] = pair.up[row * pair.rank + r] }
    }
  }

  /// Rotary pairs (j, j + headDim/2) of each head become adjacent rows (2j, 2j + 1), as the
  /// converters do for the base q/k weights.
  private static func interleaveRows(_ m: inout [Float], cols: Int, rowStart: Int, heads: Int, headDim: Int) {
    let half = headDim / 2
    for h in 0..<heads {
      let base = rowStart + h * headDim
      let block = Array(m[(base * cols)..<((base + headDim) * cols)])
      for j in 0..<half {
        for c in 0..<cols {
          m[(base + 2 * j) * cols + c] = block[j * cols + c]
          m[(base + 2 * j + 1) * cols + c] = block[(j + half) * cols + c]
        }
      }
    }
  }

  private static func writeMOSS(_ store: DynamicGraph.Store, pairs: [String: (down: [Float], up: [Float], rank: Int)], rank r: Int) throws {
    let w = MOSSConfig.width
    func key(_ name: String, _ part: String) -> String { "__dit__[t-\(name).\(part)-0-0]" }
    for n in 0..<MOSSConfig.layers {
      let p = "layers.\(n).proj."
      // Fused qkv: downs stacked [3r, w]; up block-diagonal [3w, 3r], q/k rows interleaved.
      // A LoRA on the fused projection fills the first of the three slots across all rows.
      var down: [Float] = []
      var up = [Float](repeating: 0, count: 3 * w * 3 * r)
      if let fused = pairs[p + "qkv"] {
        down = paddedDown(fused, input: w, rank: 3 * r)
        place(fused, output: 3 * w, into: &up, dstCols: 3 * r, rowOffset: 0, colOffset: 0)
      } else {
        for (i, part) in ["q", "k", "v"].enumerated() {
          let pair = pairs[p + part]
          down += paddedDown(pair, input: w, rank: r)
          place(pair, output: w, into: &up, dstCols: 3 * r, rowOffset: i * w, colOffset: i * r)
        }
      }
      interleaveRows(&up, cols: 3 * r, rowStart: 0, heads: MOSSConfig.heads, headDim: MOSSConfig.headDim)
      interleaveRows(&up, cols: 3 * r, rowStart: w, heads: MOSSConfig.heads, headDim: MOSSConfig.headDim)
      try store.write(key(p + "qkv", "lora_down"), tensor: tensor(down, rows: 3 * r, cols: w), strict: true)
      try store.write(key(p + "qkv", "lora_up"), tensor: tensor(up, rows: 3 * w, cols: 3 * r), strict: true)
      for (part, input, output) in [("o", w, w), ("ffn_up_gate", w, 2 * MOSSConfig.ffn), ("ffn_down", MOSSConfig.ffn, w)] {
        let pair = pairs[p + part]
        var u = [Float](repeating: 0, count: output * r)
        place(pair, output: output, into: &u, dstCols: r, rowOffset: 0, colOffset: 0)
        try store.write(key(p + part, "lora_down"), tensor: tensor(paddedDown(pair, input: input, rank: r), rows: r, cols: input), strict: true)
        try store.write(key(p + part, "lora_up"), tensor: tensor(u, rows: output, cols: r), strict: true)
      }
    }
  }

  private static func writeAnima(_ store: DynamicGraph.Store, pairs: [String: (down: [Float], up: [Float], rank: Int)], rank r: Int) throws {
    for m in modules(.anima) {
      let pair = pairs[m.name]
      var up = [Float](repeating: 0, count: m.output * r)
      place(pair, output: m.output, into: &up, dstCols: r, rowOffset: 0, colOffset: 0)
      if m.name.hasSuffix("self_attn.q_proj") || m.name.hasSuffix("self_attn.k_proj") {
        interleaveRows(&up, cols: r, rowStart: 0, heads: AnimaConfig.ditHeads, headDim: AnimaConfig.ditHeadDim)
      }
      try store.write("__anima_dit__[t-\(m.name).lora_down-0-0]", tensor: tensor(paddedDown(pair, input: m.input, rank: r), rows: r, cols: m.input), strict: true)
      try store.write("__anima_dit__[t-\(m.name).lora_up-0-0]", tensor: tensor(up, rows: m.output, cols: r), strict: true)
    }
  }
}
