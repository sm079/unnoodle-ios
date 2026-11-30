import Foundation
import NNC

/// MOSS-Image transformer (5B DiT) for s4nnc, written from OpenMOSS's reference
/// pipeline_moss_image.py.
///
/// The network is split into three graphs so weights can be streamed one block
/// at a time within the phone's memory budget:
///   - `MOSSPre`: time embedding, shared modulation, video/text embedders and the
///     two text refinement blocks; outputs the joint sequence [image; text].
///   - `MOSSBlock`: one transformer block; compiled once and reloaded with each
///     layer's weights.
///   - `MOSSHead`: final norm, head modulation and projection to latents.
///
/// Rotary embeddings use interleaved pairs (2p, 2p+1) so `cmul` can apply them;
/// the reference pairs channel p with p+64 inside each head, so q/k projection
/// rows and q/k norm weights are permuted at import (see `MOSSLayout`).
enum MOSSConfig {
  static let width = 3_072
  static let ffn = 8_192
  static let layers = 42
  static let heads = 24
  static let headDim = 128
  static let latentChannels = 128
  static let textWidth = 4_096
  static let timeWidth = 256
  /// Latent tokens per side for a given pixel size (VAE /8, patch /2).
  static func grid(forPixels pixels: Int) -> Int { pixels / 16 }
}

/// A trainable tensor in one of the graphs, and where its weights come from.
struct MOSSBinding {
  enum Slot { case weight, bias, parameter }
  enum Transform {
    case identity
    /// Permute rows [rowStart, rowStart + 3072) head by head for interleaved rotary.
    case qkRows(rowStart: Int)
    /// Permute a 128-entry q/k norm weight the same way.
    case qkNorm
  }
  let model: Model
  let slot: Slot
  /// Source tensor name in the reference checkpoint.
  let source: String
  var transforms: [Transform] = [.identity]
  /// Whether this tensor is large enough to store quantized.
  var quantize = false

  /// The id s4nnc uses for this tensor in a store, once its graph is compiled.
  var parameterName: String {
    switch slot {
    case .weight: return model.weight.name
    case .bias: return model.bias.name
    case .parameter: return model.parameters.name
    }
  }
}

/// Collects bindings while a graph is being built.
final class MOSSBindings {
  var all: [MOSSBinding] = []

  func dense(
    _ count: Int, _ source: String, bias: Bool, name: String,
    transforms: [MOSSBinding.Transform] = [.identity], quantize: Bool = false
  ) -> Dense {
    let model = Dense(count: count, noBias: !bias, name: name)
    all.append(
      MOSSBinding(
        model: model, slot: .weight, source: source + ".weight", transforms: transforms,
        quantize: quantize))
    if bias {
      all.append(
        MOSSBinding(model: model, slot: .bias, source: source + ".bias", transforms: transforms))
    }
    return model
  }

  /// RMS norm (computed in fp32) times a learned per-channel gain.
  func norm(
    _ x: Model.IO, _ source: String, channels: Int, perHead: Bool, name: String
  ) -> Model.IO {
    let shape: TensorShapeFormat = perHead ? .NHWC(1, 1, 1, channels) : .WC(1, channels)
    let gain = Parameter<Float16>(.GPU(0), shape, name: name)
    all.append(
      MOSSBinding(
        model: gain, slot: .parameter, source: source + ".weight",
        transforms: [perHead ? .qkNorm : .identity]))
    let axis = perHead ? 3 : 1
    let normalized = RMSNorm(epsilon: 1e-6, axis: [axis], elementwiseAffine: false)(
      x.to(.Float32)
    ).to(.Float16)
    return normalized .* gain()
  }
}

/// SiTU gate: 4·tanh(g/4)·sigmoid(g) · 25·tanh(h/25).
private func situ(_ hidden: Model.IO, _ gate: Model.IO) -> Model.IO {
  let capGate = gate.to(.Float32).tanh(softCap: 4).to(.Float16)
  let sigmoid = gate.to(.Float32).sigmoid().to(.Float16)
  let capHidden = hidden.to(.Float32).tanh(softCap: 25).to(.Float16)
  return (capGate .* sigmoid) .* capHidden
}

/// Columns [start, start + count) of a [rows, total] IO, made contiguous.
private func columns(_ x: Model.IO, rows: Int, total: Int, start: Int, count: Int) -> Model.IO {
  x.reshaped([rows, count], offset: [0, start], strides: [total, 1]).contiguous()
}

/// Multi-head attention over a [length, 3072] packed q|k|v projection.
private func attend(
  qkv: Model.IO, length: Int, rotary: Model.IO, bindings: MOSSBindings, prefix: String,
  name: String
) -> Model.IO {
  let w = MOSSConfig.width
  func heads(_ start: Int) -> Model.IO {
    columns(qkv, rows: length, total: 3 * w, start: start, count: w)
      .reshaped([1, length, MOSSConfig.heads, MOSSConfig.headDim])
  }
  let q = Functional.cmul(
    left: bindings.norm(
      heads(0), prefix + ".q_norm", channels: MOSSConfig.headDim, perHead: true,
      name: name + "_q_norm"),
    right: rotary)
  let k = Functional.cmul(
    left: bindings.norm(
      heads(w), prefix + ".k_norm", channels: MOSSConfig.headDim, perHead: true,
      name: name + "_k_norm"),
    right: rotary)
  let v = heads(2 * w)
  return ScaledDotProductAttention(scale: 1 / Float(MOSSConfig.headDim).squareRoot())(q, k, v)
    .reshaped([length, w])
}

/// Embedders, modulation and text refinement.
/// Inputs: latents [pixels, 128], context [text, 4096], text rotary [1, text, 1, 128],
/// time sinusoid [1, 256].
/// Outputs: joint sequence [pixels + text, 3072], block modulation [1, 6·3072],
/// head modulation [1, 2·3072] (shift then scale).
func MOSSPre(pixels: Int, textLength: Int) -> (Model, [MOSSBinding]) {
  let b = MOSSBindings()
  let w = MOSSConfig.width
  let latents = Input()
  let context = Input()
  let textRotary = Input()
  let time = Input()

  let timeHidden = b.dense(w, "time_embedding.0", bias: true, name: "time_0")(time)
  let timeVector = b.dense(w, "time_embedding.2", bias: true, name: "time_2")(
    Swish()(timeHidden.to(.Float32)).to(.Float16))
  let blockModulation = b.dense(
    6 * w, "shared_block_modulation", bias: true, name: "block_modulation")(timeVector)
  let headModulation = b.dense(
    2 * w, "video_head_modulation", bias: true, name: "head_modulation")(timeVector)

  let video = b.dense(w, "video_embedder", bias: true, name: "video_embedder")(latents)
  var text = b.dense(w, "text_embedder.proj", bias: true, name: "text_proj")(context)
  for index in 0..<2 {
    let p = "text_embedder.blocks.\(index)"
    let qkv = b.dense(
      3 * w, p + ".qkv", bias: true, name: "text_qkv",
      transforms: [.qkRows(rowStart: 0), .qkRows(rowStart: w)])(
        b.norm(text, p + ".norm1", channels: w, perHead: false, name: "text_norm1"))
    text =
      text
      + b.dense(w, p + ".proj", bias: true, name: "text_out")(
        attend(
          qkv: qkv, length: textLength, rotary: textRotary, bindings: b, prefix: p,
          name: "text"))
    let y = b.norm(text, p + ".norm2", channels: w, perHead: false, name: "text_norm2")
    let hidden = b.dense(MOSSConfig.ffn, p + ".ffn_up", bias: true, name: "text_ffn_up")(y)
    let gate = b.dense(MOSSConfig.ffn, p + ".ffn_gate", bias: true, name: "text_ffn_gate")(y)
    text = text + b.dense(w, p + ".ffn_down", bias: true, name: "text_ffn_down")(situ(hidden, gate))
  }
  let joint = Functional.concat(axis: 0, video, text)
  let model = Model(
    [latents, context, textRotary, time], [joint, blockModulation, headModulation])
  return (model, b.all)
}

/// One transformer block. Inputs: x [length, 3072], rotary [1, length, 1, 128],
/// block modulation [1, 6·3072]. Output: x after the block.
func MOSSBlock(length: Int) -> (Model, [MOSSBinding]) {
  let b = MOSSBindings()
  let w = MOSSConfig.width
  let x = Input()
  let rotary = Input()
  let modulation = Input()
  func mod(_ index: Int) -> Model.IO {
    modulation.reshaped([1, w], offset: [0, index * w], strides: [6 * w, 1])
  }
  // Source order: attention shift, scale, gate; FFN shift, scale, gate.
  let p = "layers"  // per-layer prefix is applied by the importer
  let h =
    b.norm(x, p + ".norm1", channels: w, perHead: false, name: "norm1")
    .* (1 + mod(1).to(.Float32)).to(.Float16) + mod(0)
  let qkv = b.dense(
    3 * w, p + ".proj.qkv", bias: false, name: "qkv",
    transforms: [.qkRows(rowStart: 0), .qkRows(rowStart: w)], quantize: true)(h)
  let attended = attend(
    qkv: qkv, length: length, rotary: rotary, bindings: b, prefix: p, name: "x")
  var out =
    x + b.dense(w, p + ".proj.o", bias: false, name: "out", quantize: true)(attended) .* mod(2)
  let f =
    b.norm(out, p + ".norm2", channels: w, perHead: false, name: "norm2")
    .* (1 + mod(4).to(.Float32)).to(.Float16) + mod(3)
  let upGate = b.dense(
    2 * MOSSConfig.ffn, p + ".proj.ffn_up_gate", bias: false, name: "ffn_up_gate",
    quantize: true)(f)
  let hidden = columns(upGate, rows: length, total: 2 * MOSSConfig.ffn, start: 0, count: MOSSConfig.ffn)
  let gate = columns(
    upGate, rows: length, total: 2 * MOSSConfig.ffn, start: MOSSConfig.ffn,
    count: MOSSConfig.ffn)
  out =
    out
    + b.dense(w, p + ".proj.ffn_down", bias: false, name: "ffn_down", quantize: true)(
      situ(hidden, gate)) .* mod(5)
  return (Model([x, rotary, modulation], [out]), b.all)
}

/// Final norm, head modulation and projection. Inputs: x [length, 3072],
/// head modulation [1, 2·3072]. Output: velocity [pixels, 128].
func MOSSHead(pixels: Int, length: Int) -> (Model, [MOSSBinding]) {
  let b = MOSSBindings()
  let w = MOSSConfig.width
  let x = Input()
  let headModulation = Input()
  let shift = headModulation.reshaped([1, w], offset: [0, 0], strides: [2 * w, 1])
  let scale = headModulation.reshaped([1, w], offset: [0, w], strides: [2 * w, 1])
  let video = x.reshaped([pixels, w], offset: [0, 0], strides: [w, 1]).contiguous()
  let normed =
    b.norm(video, "final_norm_video", channels: w, perHead: false, name: "final_norm")
    .* (1 + scale.to(.Float32)).to(.Float16) + shift
  let output = b.dense(
    MOSSConfig.latentChannels, "final_linear_video", bias: false, name: "final_linear")(normed)
  return (Model([x, headModulation], [output]), b.all)
}

/// Rotary table [1, length, 1, 128] with interleaved (cos, sin) pairs, image tokens
/// first then text, matching the reference's (r, f, h, w) coordinates.
func mossRotary(grid: Int, textLength: Int, textOnly: Bool = false) -> Tensor<Float16> {
  let pixels = textOnly ? 0 : grid * grid
  let length = pixels + textLength
  var table = Tensor<Float16>(.CPU, .NHWC(1, length, 1, 128))
  var bands = [Double](repeating: 0, count: 16)
  for band in 0..<16 {
    // The reference builds frequencies in fp32: 1 / base ** (band / 16).
    bands[band] = Double(1 / Float(pow(10_000, Double(Float(band) / 16))))
  }
  let half = Double(grid - 1) / 2
  for token in 0..<length {
    let coordinates: [Double]
    if token < pixels {
      coordinates = [
        0, Double(textLength), Double(token / grid) - half, Double(token % grid) - half,
      ]
    } else {
      coordinates = [0, Double(token - pixels), 0, 0]
    }
    for axis in 0..<4 {
      for band in 0..<16 {
        let angle = Float(coordinates[axis] * bands[band])
        let pair = axis * 16 + band
        table[0, token, 0, 2 * pair] = Float16(cos(angle))
        table[0, token, 0, 2 * pair + 1] = Float16(sin(angle))
      }
    }
  }
  return table
}

/// Timestep sinusoid [1, 256]: cos then sin, computed in fp64 as the reference does.
func mossTimeSinusoid(_ timestep: Double) -> Tensor<Float16> {
  var tensor = Tensor<Float16>(.CPU, .WC(1, MOSSConfig.timeWidth))
  let half = MOSSConfig.timeWidth / 2
  for band in 0..<half {
    let angle = timestep * pow(10_000, -Double(band) / Double(half))
    tensor[0, band] = Float16(cos(angle))
    tensor[0, band + half] = Float16(sin(angle))
  }
  return tensor
}
