import Foundation
import NNC

/// MOSS-Image transformer (5B DiT) for s4nnc, written from OpenMOSS's reference
/// pipeline_moss_image.py.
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

/// Ways to compute parts of the block that trade a little precision for speed.
struct MOSSOptions: CustomStringConvertible {
  /// scale1 is Draw Things' default for MOSS: queries pre-scaled by 1/sqrt(128), fp16
  /// attention (the .Float16 flag). fp16 is plain attention without the flag.
  enum Attention: String { case scale1, fp16, hadamard, int8 }
  /// The SiTU gate in fp16 instead of converting both halves to fp32 (same output to
  /// 4 digits on phone, 4% faster per block).
  var fp16Gate = true
  /// q/k RMS norms in fp16 instead of fp32.
  var fp16QKNorm = true
  var attention = Attention.scale1

  static var current = MOSSOptions()

  var description: String {
    "gate \(fp16Gate ? "fp16" : "fp32"), qk norm \(fp16QKNorm ? "fp16" : "fp32"), attention \(attention)"
  }

  func attentionModel() -> ScaledDotProductAttention {
    let scale = 1 / Float(MOSSConfig.headDim).squareRoot()
    switch attention {
    case .scale1: return ScaledDotProductAttention(scale: 1, flags: [.Float16])
    case .fp16: return ScaledDotProductAttention(scale: scale)
    case .hadamard: return ScaledDotProductAttention(scale: scale, useHadamard: true, flags: [.Float16])
    case .int8: return ScaledDotProductAttention(scale: scale, useHadamard: true, flags: [.Int8])
    }
  }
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
  let options: MOSSOptions
  init(options: MOSSOptions = .current) { self.options = options }

  func dense(
    _ count: Int, _ source: String, bias: Bool, name: String,
    transforms: [MOSSBinding.Transform] = [.identity], quantize: Bool = false
  ) -> Dense {
    // Named after the source tensor so every parameter id is unique and predictable
    // ("t-<source>-0-0" weight, "-0-1" bias); the PC converter writes the same ids.
    let model = Dense(count: count, noBias: !bias, name: source)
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
    let gain = Parameter<Float16>(.GPU(0), shape, name: source)
    all.append(
      MOSSBinding(
        model: gain, slot: .parameter, source: source + ".weight",
        transforms: [perHead ? .qkNorm : .identity]))
    let axis = perHead ? 3 : 1
    let rms = RMSNorm(epsilon: 1e-6, axis: [axis], elementwiseAffine: false)
    let normalized = perHead && options.fp16QKNorm ? rms(x) : rms(x.to(.Float32)).to(.Float16)
    return normalized .* gain()
  }
}

/// SiTU gate: 4·tanh(g/4)·sigmoid(g) · 25·tanh(h/25).
private func situ(_ hidden: Model.IO, _ gate: Model.IO, fp16: Bool) -> Model.IO {
  if fp16 { return (gate.tanh(softCap: 4) .* gate.sigmoid()) .* hidden.tanh(softCap: 25) }
  let capGate = gate.to(.Float32).tanh(softCap: 4).to(.Float16)
  let sigmoid = gate.to(.Float32).sigmoid().to(.Float16)
  let capHidden = hidden.to(.Float32).tanh(softCap: 25).to(.Float16)
  return (capGate .* sigmoid) .* capHidden
}

/// Columns [start, start + count) of a [rows, total] IO, made contiguous.
private func columns(_ x: Model.IO, rows: Int, total: Int, start: Int, count: Int) -> Model.IO {
  x.reshaped([rows, count], offset: [0, start], strides: [total, 1]).contiguous()
}

/// Multi-head attention over a [length, 3072] packed q|k|v projection. With `reference`,
/// the queries also attend to those keys and values (an edit's reference images, computed
/// once). Returns the attended values [length, 3072] and this sequence's keys (normed and
/// rotated) and values, [1, length, 24, 128] each.
private func attend(
  qkv: Model.IO, length: Int, rotary: Model.IO, bindings: MOSSBindings, prefix: String,
  name: String, reference: (keys: Model.IO, values: Model.IO)? = nil
) -> (out: Model.IO, keys: Model.IO, values: Model.IO) {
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
  var keys = k
  var values = v
  if let reference {
    keys = Functional.concat(axis: 1, k, reference.keys)
    values = Functional.concat(axis: 1, v, reference.values)
  }
  let query = bindings.options.attention == .scale1 ? (1 / Float(MOSSConfig.headDim).squareRoot()) * q : q
  let out = bindings.options.attentionModel()(query, keys, values).reshaped([length, w])
  return (out, k, v)
}

/// Ranks of the LoRA side paths (q|k|v fused, and the other projections). The 4-step
/// LoRA alone is (384, 128); with the edit LoRA stacked, (576, 192).
struct MOSSLoRARanks {
  var qkv = 384
  var other = 128
  static let fourStep = MOSSLoRARanks()
  static let edit = MOSSLoRARanks(qkv: 576, other: 192)
  /// The 4-step LoRA with MOSS AnyPaint (rank 32) stacked.
  static let anyPaint = MOSSLoRARanks(qkv: 480, other: 160)
}

/// Time embedding [1, 3072] and the modulation shared by all blocks [1, 6 · 3072].
private func mossModulation(_ b: MOSSBindings, time: Model.IO) -> (vector: Model.IO, modulation: Model.IO) {
  let w = MOSSConfig.width
  let timeHidden = b.dense(w, "time_embedding.0", bias: true, name: "time_0")(time)
  let timeVector = b.dense(w, "time_embedding.2", bias: true, name: "time_2")(
    Swish()(timeHidden.to(.Float32)).to(.Float16))
  let modulation = b.dense(
    6 * w, "shared_block_modulation", bias: true, name: "block_modulation")(timeVector)
  return (timeVector, modulation)
}

/// The joint transformer blocks over a sequence [length, 3072]. Returns the new sequence
/// and each block's keys and values. `references`, when given, are per-block keys and
/// values the sequence also attends to.
private func mossBlocks(
  _ input: Model.IO, length: Int, layers: Int, rotary: Model.IO, modulation: Model.IO,
  bindings b: MOSSBindings, lora: MOSSLoRARanks?, references: [(keys: Model.IO, values: Model.IO)]?
) -> (Model.IO, [(keys: Model.IO, values: Model.IO)]) {
  let w = MOSSConfig.width
  let options = b.options
  func mod(_ index: Int) -> Model.IO {
    modulation.reshaped([1, w], offset: [0, index * w], strides: [6 * w, 1])
  }
  /// A block projection, plus the LoRA side path `up(down(x))` when loaded (fp16 Dense
  /// models named "<source>.lora_down" / ".lora_up").
  func projection(
    _ count: Int, _ source: String, _ input: Model.IO,
    transforms: [MOSSBinding.Transform] = [.identity]
  ) -> Model.IO {
    let base = b.dense(count, source, bias: false, name: "", transforms: transforms, quantize: true)(
      input)
    guard let lora else { return base }
    let down = Dense(
      count: source.hasSuffix(".qkv") ? lora.qkv : lora.other, noBias: true, name: source + ".lora_down")
    let up = Dense(count: count, noBias: true, name: source + ".lora_up")
    return base + up(down(input))
  }
  // Source order of the modulation: attention shift, scale, gate; FFN shift, scale, gate.
  let attentionScale = (1 + mod(1).to(.Float32)).to(.Float16)
  let ffnScale = (1 + mod(4).to(.Float32)).to(.Float16)
  var x = input
  var kv: [(keys: Model.IO, values: Model.IO)] = []
  for layer in 0..<layers {
    let p = "layers.\(layer)"
    let h =
      b.norm(x, p + ".norm1", channels: w, perHead: false, name: "norm1") .* attentionScale
      + mod(0)
    let qkv = projection(
      3 * w, p + ".proj.qkv", h, transforms: [.qkRows(rowStart: 0), .qkRows(rowStart: w)])
    let attended = attend(
      qkv: qkv, length: length, rotary: rotary, bindings: b, prefix: p, name: "x",
      reference: references?[layer])
    kv.append((attended.keys, attended.values))
    x = x + projection(w, p + ".proj.o", attended.out) .* mod(2)
    let f =
      b.norm(x, p + ".norm2", channels: w, perHead: false, name: "norm2") .* ffnScale + mod(3)
    let upGate = projection(2 * MOSSConfig.ffn, p + ".proj.ffn_up_gate", f)
    let ffn = MOSSConfig.ffn
    let hidden = columns(upGate, rows: length, total: 2 * ffn, start: 0, count: ffn)
    let gate = columns(upGate, rows: length, total: 2 * ffn, start: ffn, count: ffn)
    x = x + projection(w, p + ".proj.ffn_down", situ(hidden, gate, fp16: options.fp16Gate)) .* mod(5)
  }
  return (x, kv)
}

/// An edit's reference images through every block at t = 0, attending only to each other
/// (Moss-Image-Edit's "index_timestep_zero_text_start" layout). Their keys and values do
/// not depend on the image being generated, so they are computed once per edit.
/// Inputs: reference latents [tokens, 128], their rotary table [1, tokens, 1, 128] (see
/// `mossReferenceRotary`), time sinusoid of 0 [1, 256].
/// Outputs: keys and values of every block, [1, tokens, 24, 128] each, alternating, then
/// the final hidden state (unused).
func MOSSReferenceKV(
  tokens: Int, layers: Int = MOSSConfig.layers, lora: MOSSLoRARanks?, options: MOSSOptions = .current
) -> Model {
  let b = MOSSBindings(options: options)
  let latents = Input()
  let rotary = Input()
  let time = Input()
  let (_, modulation) = mossModulation(b, time: time)
  let video = b.dense(MOSSConfig.width, "video_embedder", bias: true, name: "video_embedder")(latents)
  let (x, kv) = mossBlocks(
    video, length: tokens, layers: layers, rotary: rotary, modulation: modulation, bindings: b,
    lora: lora, references: nil)
  // The final hidden state is output too, unused: s4nnc models must not have nodes that
  // lead nowhere (the last block's output projection and FFN would).
  return Model([latents, rotary, time], kv.flatMap { [$0.keys, $0.values] } + [x])
}

/// The whole MOSS-Image transformer as one graph, the way Draw Things runs it:
/// weights stay in an external data file and s4nnc streams each one in when it
/// is used (`.externalOnDemand`), so the model never has to fit in memory at once.
///
/// Inputs: latents [pixels, 128], context [text, 4096], text rotary [1, text, 1, 128],
/// joint rotary [1, pixels + text, 1, 128], time sinusoid [1, 256].
/// Output: velocity [pixels, 128]; with `layers` < 42 and `hiddenOutput`, the joint
/// hidden state after that many blocks instead (for checking against the reference).
func MOSSDiT(
  pixels: Int, textLength: Int, layers: Int = MOSSConfig.layers, hiddenOutput: Bool = false,
  lora: Bool = false, loraRanks: MOSSLoRARanks = .fourStep, references: Int = 0,
  options: MOSSOptions = .current
) -> (Model, [MOSSBinding]) {
  let b = MOSSBindings(options: options)
  let w = MOSSConfig.width
  let length = pixels + textLength
  let latents = Input()
  let context = Input()
  let textRotary = Input()
  let rotary = Input()
  let time = Input()
  // With references: each block's reference keys and values, from MOSSReferenceKV.
  let referenceInputs = references > 0 ? (0..<layers).map { _ in (keys: Input(), values: Input()) } : []

  let (timeVector, modulation) = mossModulation(b, time: time)

  // Embedders and the two text refinement blocks.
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
          name: "text"
        ).out)
    let y = b.norm(text, p + ".norm2", channels: w, perHead: false, name: "text_norm2")
    let hidden = b.dense(MOSSConfig.ffn, p + ".ffn_up", bias: true, name: "text_ffn_up")(y)
    let gate = b.dense(MOSSConfig.ffn, p + ".ffn_gate", bias: true, name: "text_ffn_gate")(y)
    text = text + b.dense(w, p + ".ffn_down", bias: true, name: "text_ffn_down")(situ(hidden, gate, fp16: options.fp16Gate))
  }

  // Transformer blocks over the joint [image; text] sequence.
  let (x, _) = mossBlocks(
    Functional.concat(axis: 0, video, text), length: length, layers: layers, rotary: rotary,
    modulation: modulation, bindings: b, lora: lora ? loraRanks : nil,
    references: referenceInputs.isEmpty ? nil : referenceInputs.map { ($0.keys as Model.IO, $0.values as Model.IO) })
  let inputs = [latents, context, textRotary, rotary, time] + referenceInputs.flatMap { [$0.keys, $0.values] }
  if hiddenOutput {
    return (Model(inputs, [x]), b.all)
  }

  // Head: final norm, head modulation (shift, scale) and projection to latents.
  let headModulation = b.dense(
    2 * w, "video_head_modulation", bias: true, name: "head_modulation")(timeVector)
  let shift = headModulation.reshaped([1, w], offset: [0, 0], strides: [2 * w, 1])
  let scale = headModulation.reshaped([1, w], offset: [0, w], strides: [2 * w, 1])
  let videoOut = x.reshaped([pixels, w], offset: [0, 0], strides: [w, 1]).contiguous()
  let normed =
    b.norm(videoOut, "final_norm_video", channels: w, perHead: false, name: "final_norm")
    .* (1 + scale.to(.Float32)).to(.Float16) + shift
  let output = b.dense(
    MOSSConfig.latentChannels, "final_linear_video", bias: false, name: "final_linear")(normed)
  return (Model(inputs, [output]), b.all)
}

/// Rotary table [1, length, 1, 128] with interleaved (cos, sin) pairs, image tokens
/// first then text, matching the reference's (r, f, h, w) coordinates.
func mossRotary(grid: Int, textLength: Int, textOnly: Bool = false) -> Tensor<Float16> {
  mossRotary(gridHeight: grid, gridWidth: grid, textLength: textLength, textOnly: textOnly)
}

/// Rotary table for a gridHeight x gridWidth image followed by the text: coordinates
/// (r, f, h, w) = (0, text length, row, column) for the image (rows and columns centered),
/// (0, i, 0, 0) for text token i; `fOffset` shifts f for both (ComfyUI's f_offset: MOSS
/// AnyPaint's reference layout uses -text length, putting the image at f = 0).
func mossRotary(
  gridHeight: Int, gridWidth: Int, textLength: Int, textOnly: Bool = false, fOffset: Int = 0
) -> Tensor<Float16> {
  let pixels = textOnly ? 0 : gridHeight * gridWidth
  let halfH = Double(gridHeight - 1) / 2
  let halfW = Double(gridWidth - 1) / 2
  let coordinates = (0..<(pixels + textLength)).map { token -> [Double] in
    token < pixels
      ? [0, Double(textLength + fOffset), Double(token / gridWidth) - halfH, Double(token % gridWidth) - halfW]
      : [0, Double(token - pixels + fOffset), 0, 0]
  }
  return mossRotaryTable(coordinates)
}

/// Rotary table for reference image `index` (0-based) of an edit, as Moss-Image-Edit places
/// them: (r, f, h, w) = (index + 1, 0, row, column), rows and columns centered. With
/// `registeredTo` (MOSS AnyPaint), rows and columns are stretched over that target grid,
/// so each reference token sits where its pixels land in the output.
func mossReferenceRotary(
  gridHeight: Int, gridWidth: Int, index: Int = 0, registeredTo target: (height: Int, width: Int)? = nil
) -> Tensor<Float16> {
  let halfH = Double(gridHeight - 1) / 2
  let halfW = Double(gridWidth - 1) / 2
  let scaleH = target.map { Double($0.height) / Double(gridHeight) } ?? 1
  let scaleW = target.map { Double($0.width) / Double(gridWidth) } ?? 1
  return mossRotaryTable(
    (0..<(gridHeight * gridWidth)).map {
      [
        Double(index + 1), 0, (Double($0 / gridWidth) - halfH) * scaleH,
        (Double($0 % gridWidth) - halfW) * scaleW,
      ]
    })
}

/// [1, tokens, 1, 128] interleaved (cos, sin): 16 bands on each of the 4 axes.
private func mossRotaryTable(_ coordinates: [[Double]]) -> Tensor<Float16> {
  var table = Tensor<Float16>(.CPU, .NHWC(1, coordinates.count, 1, 128))
  var bands = [Double](repeating: 0, count: 16)
  for band in 0..<16 {
    // The reference builds frequencies in fp32: 1 / base ** (band / 16).
    bands[band] = Double(1 / Float(pow(10_000, Double(Float(band) / 16))))
  }
  for (token, position) in coordinates.enumerated() {
    for axis in 0..<4 {
      for band in 0..<16 {
        let angle = Float(position[axis] * bands[band])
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
