// Adapted from swift-diffusion (examples/moss_image/text.swift).
// Copyright (c) 2022, Liu Liu. All rights reserved.
// Licensed under the BSD 3-Clause License; see THIRD_PARTY_NOTICES.md.
//
// Changes: takes token embeddings as input (looked up from a raw int8 table),
// computes in fp16 only, uses causal scaled dot product attention, applies norm
// gains as separate parameters, and names every model after its source tensor so
// parameter ids are predictable for the PC converter.

import Foundation
import NNC

/// Qwen3.5-9B (language model) as used by MOSS-Image: all tokens at once, no
/// generation cache; output is the final-norm hidden state of every token.
enum Qwen35Config {
  static let width = 4_096
  static let layers = 32
  static let heads = 16
  static let kvHeads = 4
  static let headDim = 256
  static let rotaryDim = 64
  static let ropeTheta: Double = 10_000_000
}

/// Gated delta rule over 64-token chunks (unit-lower-triangular inverse by blocks),
/// fp32 state. Inputs are [length, 32, 128] (q, k, v) and [length, 32] (decay, beta).
private func gatedDelta(
  q: Model.IO, k: Model.IO, v: Model.IO, logDecay: Model.IO, beta: Model.IO,
  initialState: Model.IO, lowerTriangle: Model.IO, length: Int
) -> Model.IO {
  var current = initialState.transposed(1, 2)
  var outputs = [Model.IO]()
  for start in stride(from: 0, to: length, by: 64) {
    let count = min(64, length - start)
    func chunk(_ x: Model.IO, width: Int) -> Model.IO {
      x.reshaped([32, count, width], offset: [0, start, 0], strides: [width, 32 * width, 1])
        .contiguous()
    }
    let query = chunk(q, width: 128)
    let key = chunk(k, width: 128)
    let value = chunk(v, width: 128)
    let b = chunk(beta, width: 1)
    let lower = lowerTriangle.reshaped([32, count, count], strides: [4_096, 64, 1]).contiguous()
    let identity = lower .* lower.transposed(1, 2)
    let cumulative = Matmul()(lower, chunk(logDecay, width: 1))
    let differences = (cumulative - cumulative.transposed(1, 2)) .* lower
    let decay = differences.exp() .* lower
    let keyBeta = key .* b
    var inverse = identity
    if count > 1 {
      let a = (Matmul(transposeB: (1, 2))(keyBeta, key) .* decay) .* (lower - identity) * -1
      var span = 2
      var maskIndex = 1
      while span / 2 < count {
        let blockMask = lowerTriangle.reshaped(
          [32, count, count], offset: [maskIndex * 32, 0, 0], strides: [4_096, 64, 1]
        ).contiguous()
        inverse = inverse + Matmul()(Matmul()(inverse, a .* blockMask), inverse)
        span *= 2
        maskIndex += 1
      }
    }
    let values = Matmul()(inverse, value .* b)
    let keyDecay = Matmul()(inverse, keyBeta .* cumulative.exp())
    let correctedValues = values - Matmul()(keyDecay, current)
    let attention = Matmul(transposeB: (1, 2))(query, key) .* decay
    let output =
      Matmul()(query .* cumulative.exp(), current) + Matmul()(attention, correctedValues)
    outputs.append(output.transposed(0, 1).contiguous())
    if start + count < length {
      let last = cumulative.reshaped([32, 1, 1], offset: [0, count - 1, 0], strides: [count, 1, 1])
        .contiguous()
      current =
        current .* last.exp()
        + Matmul(transposeA: (1, 2))(key .* (last - cumulative).exp(), correctedValues)
    }
  }
  var result = outputs[0]
  for output in outputs.dropFirst() { result = Functional.concat(axis: 0, result, output) }
  return result
}

/// Inputs: embeddings [length, 4096] fp16, rotary [1, length, 1, 256] fp16,
/// zero state [32, 128, 128] fp32, conv padding [1, 3, 1, 8192] fp16,
/// lower-triangle masks [7, 32, 64, 64] fp32. Output: hidden [length, 4096] fp16.
/// `layers` below 32 builds only the first layers (for timing).
func Qwen35TextEncoder(length: Int, layers: Int = Qwen35Config.layers) -> Model {
  let embeddings = Input()
  let rotary = Input()
  let zeroState = Input()
  let convPadding = Input()
  let lowerTriangle = Input()
  let lp = "model.language_model"

  func dense(_ count: Int, _ name: String) -> Model {
    Dense(count: count, noBias: true, name: name)
  }
  /// RMS norm in fp32 times a gain (1 + weight, folded in by the converter).
  func norm(_ x: Model.IO, _ name: String, axis: Int, channels: Int) -> Model.IO {
    let shape: TensorShapeFormat = axis == 3 ? .NHWC(1, 1, 1, channels) : .WC(1, channels)
    let gain = Parameter<Float16>(.GPU(0), shape, name: name)
    return (RMSNorm(epsilon: 1e-6, axis: [axis], elementwiseAffine: false)(x.to(.Float32))
      .* gain().to(.Float32)).to(.Float16)
  }
  func silu(_ x: Model.IO) -> Model.IO { Swish()(x.to(.Float32)).to(.Float16) }

  var x: Model.IO = embeddings
  for layer in 0..<layers {
    let p = "\(lp).layers.\(layer)"
    let u = norm(x, p + ".input_layernorm", axis: 1, channels: 4_096)
    let attention: Model.IO
    if (layer + 1) % 4 == 0 {
      let a = p + ".self_attn"
      let q = dense(4_096, a + ".q_proj")
      let gate = dense(4_096, a + ".q_gate_proj")
      let k = dense(1_024, a + ".k_proj")
      let v = dense(1_024, a + ".v_proj")
      let queries = Functional.cmul(
        left: norm(q(u).reshaped([1, length, 16, 256]), a + ".q_norm", axis: 3, channels: 256),
        right: rotary)
      let keys = Functional.cmul(
        left: norm(k(u).reshaped([1, length, 4, 256]), a + ".k_norm", axis: 3, channels: 256),
        right: rotary)
      let attended = ScaledDotProductAttention(scale: 1 / Float(256).squareRoot(), isCausal: true)(
        queries, keys, v(u).reshaped([1, length, 4, 256])
      ).reshaped([length, 4_096])
      attention = dense(4_096, a + ".o_proj")(
        attended .* gate(u).to(.Float32).sigmoid().to(.Float16))
    } else {
      let a = p + ".linear_attn"
      let qkv = dense(8_192, a + ".in_proj_qkv")
      let z = dense(4_096, a + ".in_proj_z")
      let alphaIn = dense(32, a + ".in_proj_a")
      let betaIn = dense(32, a + ".in_proj_b")
      let conv = Convolution(
        groups: 8_192, filters: 8_192, filterSize: [4, 1], noBias: true,
        hint: Hint(stride: [1, 1]), format: .OIHW, name: a + ".conv1d")
      let padded = Functional.concat(
        axis: 1, convPadding, qkv(u).reshaped(.NHWC(1, length, 1, 8_192)))
      let mixed = silu(conv(padded)).reshaped([length, 8_192])
      func columns(_ start: Int, _ count: Int) -> Model.IO {
        mixed.reshaped([length, count], offset: [0, start], strides: [8_192, 1]).contiguous()
      }
      // l2-normalize q and k per head (q also scaled by 1/sqrt(128)), in fp32.
      func l2norm(_ source: Model.IO, query: Bool) -> Model.IO {
        let squares = source .* source
        let sum = ReduceSum(axis: [2])(squares.to(.Float32)).to(.Float16)
        let inverse = (sum.to(.Float32) + 1e-6).pow(-0.5).to(.Float16)
        let unit = (source .* inverse).to(.Float32)
        return query ? unit * (1 / Float(128).squareRoot()) : unit
      }
      let qn = l2norm(columns(0, 2_048).reshaped([length, 16, 128]), query: true)
        .reshaped([length, 16, 1, 128])
      let kn = l2norm(columns(2_048, 2_048).reshaped([length, 16, 128]), query: false)
        .reshaped([length, 16, 1, 128])
      // 16 key heads serve 32 value heads.
      let query = Functional.concat(axis: 2, qn, qn).reshaped([length, 32, 128])
      let key = Functional.concat(axis: 2, kn, kn).reshaped([length, 32, 128])
      let decayRate = Parameter<Float16>(.GPU(0), .C(32), name: a + ".A_log")  // stored as exp(A_log)
      let dtBias = Parameter<Float16>(.GPU(0), .C(32), name: a + ".dt_bias")
      let decay =
        (decayRate().to(.Float32).reshaped([1, 32])
          .* (alphaIn(u).to(.Float32) + dtBias().to(.Float32).reshaped([1, 32])).softplus()) * -1
      let beta = betaIn(u).to(.Float32).sigmoid()
      let core = gatedDelta(
        q: query, k: key, v: columns(4_096, 4_096).to(.Float32).reshaped([length, 32, 128]),
        logDecay: decay, beta: beta, initialState: zeroState, lowerTriangle: lowerTriangle,
        length: length
      ).to(.Float16).reshaped([length * 32, 128])
      let gain = Parameter<Float16>(.GPU(0), .WC(1, 128), name: a + ".norm")
      let normalized =
        RMSNorm(epsilon: 1e-6, axis: [1], elementwiseAffine: false)(core.to(.Float32))
        .to(.Float16) .* gain()
      let gated =
        (normalized.to(.Float32) .* Swish()(z(u).reshaped([length * 32, 128]).to(.Float32)))
        .to(.Float16).reshaped([length, 4_096])
      attention = dense(4_096, a + ".out_proj")(gated)
    }
    x = x + attention
    let h = norm(x, p + ".post_attention_layernorm", axis: 1, channels: 4_096)
    let gate = dense(12_288, p + ".mlp.gate_proj")
    let up = dense(12_288, p + ".mlp.up_proj")
    let down = dense(4_096, p + ".mlp.down_proj")
    x = x + down(silu(gate(h)) .* up(h))
  }
  let output = norm(x, "\(lp).norm", axis: 1, channels: 4_096)
  return Model([embeddings, rotary, zeroState, convPadding, lowerTriangle], [output])
}

/// Rotary table [1, length, 1, 256]: the first 64 channels of each head rotate in
/// interleaved pairs (cos, sin); the rest pass through (cos 1, sin 0).
func qwen35Rotary(length: Int) -> Tensor<Float16> {
  var tensor = Tensor<Float16>(.CPU, .NHWC(1, length, 1, 256))
  for token in 0..<length {
    for pair in 0..<128 {
      let angle =
        pair < 32
        ? Double(token) / pow(Qwen35Config.ropeTheta, Double(2 * pair) / Double(Qwen35Config.rotaryDim))
        : 0
      tensor[0, token, 0, pair * 2] = Float16(cos(angle))
      tensor[0, token, 0, pair * 2 + 1] = Float16(sin(angle))
    }
  }
  return tensor
}

/// Masks for `gatedDelta`: [0] the lower triangle (inclusive), [1...6] the
/// off-diagonal blocks for each doubling step of the blockwise inverse.
func qwen35LowerTriangles() -> Tensor<Float> {
  var triangle = Tensor<Float>(.CPU, .NHWC(7, 32, 64, 64))
  for level in 0..<7 {
    let span = 1 << level
    for head in 0..<32 {
      for i in 0..<64 {
        for j in 0..<64 {
          let include =
            level == 0
            ? j <= i : i / span == j / span && i % span >= span / 2 && j % span < span / 2
          triangle[level, head, i, j] = include ? 1 : 0
        }
      }
    }
  }
  return triangle
}

/// Token embedding table written by tools/convert_pipeline.py: int8 rows with fp32
/// row scales, optionally ConvRot-256 rotated. Memory-mapped; rows looked up on CPU.
final class Int8EmbeddingTable {
  /// The table stored as blob `name` in a single-file model.
  convenience init(blob name: String, in url: URL) throws {
    try self.init(url: url, offset: ModelArchive.blob(name, in: url).offset)
  }

  let vocab: Int
  let width: Int
  private let url: URL
  private let rotated: Bool
  private let rowsOffset: Int

  /// The table in its own file, or at `offset` inside a larger file (a single-file
  /// model's blob, see ModelArchive). Only the header is read here and only the needed
  /// rows on lookup: mapping a whole multi-GB file fails on iOS ("Cannot allocate memory").
  init(url: URL, offset: Int = 0) throws {
    self.url = url
    let header = try Self.read(url, at: offset, count: 16)
    guard header.prefix(4) == Data("QEMB".utf8) else {
      throw SafeTensorsFile.Failure.badHeader("not an embedding table")
    }
    let fields = header.withUnsafeBytes { raw in
      (
        raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self),
        raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self),
        raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self)
      )
    }
    vocab = Int(fields.0)
    width = Int(fields.1)
    rotated = fields.2 & 1 != 0
    rowsOffset = offset + 16
  }

  private static func read(_ url: URL, at offset: Int, count: Int) throws -> Data {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    try handle.seek(toOffset: UInt64(offset))
    guard let data = try handle.read(upToCount: count), data.count == count else {
      throw SafeTensorsFile.Failure.badHeader("embedding table is truncated")
    }
    return data
  }

  /// Embeddings [tokens, width] in fp16.
  func lookup(_ ids: [Int32]) throws -> Tensor<Float16> {
    var out = Tensor<Float16>(.CPU, .WC(ids.count, width))
    let hadamard = rotated ? MOSSLayout.hadamard256Floats() : []
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    try out.withUnsafeMutableBytes { outRaw in
      let o = outRaw.bindMemory(to: Float16.self)
      var row = [Float](repeating: 0, count: width)
      for (t, id) in ids.enumerated() {
        let index = min(max(Int(id), 0), vocab - 1)
        try handle.seek(toOffset: UInt64(rowsOffset + vocab * width + index * 4))
        let scale = (try handle.read(upToCount: 4) ?? Data(count: 4)).withUnsafeBytes {
          $0.loadUnaligned(as: Float.self)
        }
        try handle.seek(toOffset: UInt64(rowsOffset + index * width))
        let bytes = try handle.read(upToCount: width) ?? Data(count: width)
        bytes.withUnsafeBytes { raw in
          let q = raw.bindMemory(to: Int8.self)
          for c in 0..<width { row[c] = Float(q[c]) * scale }
        }
        if rotated {
          // Stored rows are W·Hᵀ per 256-wide group; H is symmetric and orthonormal.
          for g in stride(from: 0, to: width, by: 256) {
            for j in 0..<256 {
              var sum: Float = 0
              for i in 0..<256 { sum += row[g + i] * hadamard[i * 256 + j] }
              o[t * width + g + j] = Float16(sum)
            }
          }
        } else {
          for c in 0..<width { o[t * width + c] = Float16(row[c]) }
        }
      }
    }
    return out
  }
}
