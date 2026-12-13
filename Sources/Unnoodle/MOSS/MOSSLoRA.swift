import Foundation
import NNC

/// A LoRA file (path inside the models folder) and how strongly it applies.
struct LoRA: Codable, Hashable {
  var file: String
  var strength: Float = 1
}

extension LoRA {
  private enum Keys: String, CodingKey { case file, strength }
  init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: Keys.self)
    file = try c.decode(String.self, forKey: .file)
    strength = try c.decodeIfPresent(Float.self, forKey: .strength) ?? 1
  }
}

extension MOSSPipeline {
  /// The DiT's LoRA side-path ranks for these files stacked: each file's ranks, read from
  /// its first block, added up.
  static func loraRanks(_ loras: [LoRA]) throws -> MOSSLoRARanks {
    var ranks = MOSSLoRARanks(qkv: 0, other: 0)
    for lora in loras {
      var found: (qkv: Int, other: Int)?
      let graph = DynamicGraph()
      graph.openStore(path(lora.file).path, flags: .readOnly) { store in
        guard let qkv = store.read("__dit__[t-layers.0.proj.qkv.lora_down-0-0]", kind: .CPU),
          let other = store.read("__dit__[t-layers.0.proj.o.lora_down-0-0]", kind: .CPU)
        else { return }
        found = (qkv.shape[0], other.shape[0])
      }
      guard let found else { throw PipelineError("\(lora.file) is not a MOSS LoRA file") }
      ranks.qkv += found.qkv
      ranks.other += found.other
    }
    return ranks
  }

  /// Loads LoRA side paths from one or more LoRA files. With several, each side path is
  /// the files' paths stacked: lora_down rows and lora_up columns concatenated, so the
  /// LoRAs add up. Each file's lora_up is scaled by its strength.
  static func loadLoRAs(_ model: Model, graph: DynamicGraph, loras: [LoRA], graphName: String = "dit") {
    func withStores(_ index: Int, _ opened: [DynamicGraph.Store], _ body: ([DynamicGraph.Store]) -> Void) {
      guard index < loras.count else { return body(opened) }
      graph.openStore(path(loras[index].file).path, flags: .readOnly) { store in
        withStores(index + 1, opened + [store], body)
      }
    }
    let strengths = loras.map(\.strength)
    withStores(0, []) { stores in
      guard let first = stores.first else { return }
      if stores.count == 1, strengths[0] == 1 {
        first.read(graphName, model: model, codec: [.jit])
        return
      }
      first.read(graphName, model: model, codec: [.jit]) { name, _, _, _ in
        let down = name.contains(".lora_down")
        guard down || name.contains(".lora_up") else { return .continue(name) }
        var parts = stores.compactMap { $0.read(name, kind: .CPU) }.map { Tensor<Float16>(from: $0) }
        guard parts.count == stores.count else { return .fail }
        if !down {
          for (index, strength) in strengths.enumerated() where strength != 1 {
            parts[index] = scaled(parts[index], by: strength)
          }
        }
        return .final(parts.count == 1 ? parts[0] : stackLoRA(parts, down: down))
      }
    }
  }

  static func scaled(_ tensor: Tensor<Float16>, by factor: Float) -> Tensor<Float16> {
    var out = tensor
    out.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for i in 0..<p.count { p[i] = Float16(Float(p[i]) * factor) }
    }
    return out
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
}
