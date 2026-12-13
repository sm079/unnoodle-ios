import Foundation
import NNC

/// Anima (CircleStone Labs, 2B anime text-to-image), ported from the PyTorch reference in
/// tools/anima_reference.py. Every model is named after its source tensor, so the stores
/// written by tools/convert_anima.py load directly. Rotary q/k rows were reordered by the
/// converter so rotary pairs are adjacent: rotation is a `cmul` with an interleaved table.
enum AnimaConfig {
  static let ditWidth = 2_048
  static let ditLayers = 28
  static let ditHeads = 16
  static let ditHeadDim = 128
  static let ditFFN = 8_192
  static let contextLength = 512
  static let latentChannels = 16
  static let teWidth = 1_024
  static let teLayers = 28
  static let adapterLayers = 6
  /// Latent mean and std per channel (Wan 2.1 / Qwen-Image VAE).
  static let latentMean: [Float] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715,
    0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
  ]
  static let latentStd: [Float] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652,
    1.5579, 1.6382, 1.1253, 2.8251, 1.916,
  ]
}

/// RMS norm in fp32 times a learned gain, named after its source tensor.
private func rmsNorm(
  _ x: Model.IO, _ name: String, channels: Int, perHead: Bool = false, fp16: Bool = false
) -> Model.IO {
  let shape: TensorShapeFormat = perHead ? .NHWC(1, 1, 1, channels) : .WC(1, channels)
  let gain = Parameter<Float16>(.GPU(0), shape, name: name)
  let rms = RMSNorm(epsilon: 1e-6, axis: [perHead ? 3 : 1], elementwiseAffine: false)
  let normalized = fp16 ? rms(x) : rms(x.to(.Float32)).to(.Float16)
  return normalized .* gain()
}

private func dense(_ count: Int, _ name: String, bias: Bool = false) -> Dense {
  Dense(count: count, noBias: !bias, name: name)
}

/// Rotary table [1, length, 1, headDim] of interleaved (cos, sin) pairs; pair j turns by
/// position · theta^(-2j / headDim).
func animaRotary(length: Int, headDim: Int, theta: Double) -> Tensor<Float16> {
  var table = Tensor<Float16>(.CPU, .NHWC(1, length, 1, headDim))
  for position in 0..<length {
    for j in 0..<(headDim / 2) {
      let angle = Double(position) * pow(theta, -Double(2 * j) / Double(headDim))
      table[0, position, 0, 2 * j] = Float16(cos(angle))
      table[0, position, 0, 2 * j + 1] = Float16(sin(angle))
    }
  }
  return table
}

// MARK: - Text encoder

/// Qwen3-0.6B base: 28 layers, width 1024, 16 query heads and 8 key/value heads of 128,
/// causal. Inputs: token embeddings [L, 1024], rotary [1, L, 1, 128] (theta 1e6).
/// Output: final normalized hidden states [L, 1024].
func AnimaTextEncoder(length: Int) -> Model {
  let embeddings = Input()
  let rotary = Input()
  // The residual stream stays in fp32: Qwen3 has a few channels with very large values.
  var x: Model.IO = embeddings.to(.Float32)
  for layer in 0..<AnimaConfig.teLayers {
    let p = "model.layers.\(layer)."
    let u = rmsNorm(x, p + "input_layernorm", channels: 1_024)
    let a = p + "self_attn."
    let q = Functional.cmul(
      left: rmsNorm(
        dense(2_048, a + "q_proj")(u).reshaped([1, length, 16, 128]), a + "q_norm", channels: 128,
        perHead: true),
      right: rotary)
    let k = Functional.cmul(
      left: rmsNorm(
        dense(1_024, a + "k_proj")(u).reshaped([1, length, 8, 128]), a + "k_norm", channels: 128,
        perHead: true),
      right: rotary)
    let v = dense(1_024, a + "v_proj")(u).reshaped([1, length, 8, 128])
    let attended = ScaledDotProductAttention(scale: 1 / Float(128).squareRoot(), isCausal: true)(
      q, k, v
    ).reshaped([length, 2_048])
    x = x + dense(1_024, a + "o_proj")(attended).to(.Float32)
    let h = rmsNorm(x, p + "post_attention_layernorm", channels: 1_024)
    let gate = dense(3_072, p + "mlp.gate_proj")(h)
    let up = dense(3_072, p + "mlp.up_proj")(h)
    x = x + dense(1_024, p + "mlp.down_proj")(
      (Swish()(gate.to(.Float32)) .* up.to(.Float32)).to(.Float16)).to(.Float32)
  }
  return Model([embeddings, rotary], [rmsNorm(x, "model.norm", channels: 1_024)])
}

// MARK: - LLM adapter

/// Maps the text encoder's states to the DiT context: 6 blocks of self attention over T5
/// token embeddings, cross attention to the Qwen3 states, and a GELU MLP; width 1024, 16
/// heads of 64, rotary theta 1e4 on queries and keys.
/// Inputs: T5 token embeddings [Lt, 1024], Qwen3 states [Ls, 1024], rotary tables
/// [1, Lt, 1, 64] and [1, Ls, 1, 64]. Output [Lt, 1024] (the pipeline pads to 512 rows).
func AnimaAdapter(targetLength lt: Int, sourceLength ls: Int) -> Model {
  let tokens = Input()
  let source = Input()
  let targetRotary = Input()
  let sourceRotary = Input()

  func attention(
    _ p: String, query: Model.IO, context: Model.IO, queryLength: Int, contextLength: Int,
    queryRotary: Model.IO, contextRotary: Model.IO
  ) -> Model.IO {
    let q = Functional.cmul(
      left: rmsNorm(
        dense(1_024, p + "q_proj")(query).reshaped([1, queryLength, 16, 64]), p + "q_norm",
        channels: 64, perHead: true),
      right: queryRotary)
    let k = Functional.cmul(
      left: rmsNorm(
        dense(1_024, p + "k_proj")(context).reshaped([1, contextLength, 16, 64]), p + "k_norm",
        channels: 64, perHead: true),
      right: contextRotary)
    let v = dense(1_024, p + "v_proj")(context).reshaped([1, contextLength, 16, 64])
    let out = ScaledDotProductAttention(scale: 1 / Float(64).squareRoot())(q, k, v)
      .reshaped([queryLength, 1_024])
    return dense(1_024, p + "o_proj")(out)
  }

  var x: Model.IO = tokens
  for block in 0..<AnimaConfig.adapterLayers {
    let p = "blocks.\(block)."
    let n = rmsNorm(x, p + "norm_self_attn", channels: 1_024)
    x =
      x
      + attention(
        p + "self_attn.", query: n, context: n, queryLength: lt, contextLength: lt,
        queryRotary: targetRotary, contextRotary: targetRotary)
    x =
      x
      + attention(
        p + "cross_attn.", query: rmsNorm(x, p + "norm_cross_attn", channels: 1_024),
        context: source, queryLength: lt, contextLength: ls, queryRotary: targetRotary,
        contextRotary: sourceRotary)
    let h = rmsNorm(x, p + "norm_mlp", channels: 1_024)
    let hidden = GELU()(dense(4_096, p + "mlp.0", bias: true)(h).to(.Float32)).to(.Float16)
    x = x + dense(1_024, p + "mlp.2", bias: true)(hidden)
  }
  let out = rmsNorm(dense(1_024, "out_proj", bias: true)(x), "norm", channels: 1_024)
  return Model([tokens, source, targetRotary, sourceRotary], [out])
}

// MARK: - DiT

/// Anima's DiT (Cosmos-Predict2 2B style): 28 blocks of width 2048 with self attention
/// (3-D rotary), cross attention to the 512-token context and a GELU MLP, each modulated
/// (shift, scale, gate) by adaLN with a shared low-rank term.
/// Inputs: patches [L, 68] (2x2 patches of 16 latent channels + a zero mask channel,
/// (c, p1, p2) order), time sinusoid [1, 2048], context [512, 1024], rotary [1, L, 1, 128].
/// Output [L, 64] in (p1, p2, c) order; with `layers` < 28 and `hiddenOutput`, the hidden
/// state after those blocks instead (for checking).
/// With `loraRank`, the attention and MLP projections get LoRA side paths `up(down(x))`
/// (fp16 Dense models named "<source>.lora_down" / ".lora_up", loaded from LoRA stores).
func AnimaDiT(tokens: Int, layers: Int = AnimaConfig.ditLayers, hiddenOutput: Bool = false, loraRank: Int? = nil)
  -> Model
{
  let patches = Input()
  let time = Input()
  let context = Input()
  let rotary = Input()
  let w = AnimaConfig.ditWidth

  /// A projection a LoRA can target.
  func projection(_ count: Int, _ name: String, _ input: Model.IO) -> Model.IO {
    let base = dense(count, name)(input)
    guard let loraRank else { return base }
    let down = Dense(count: loraRank, noBias: true, name: name + ".lora_down")
    let up = Dense(count: count, noBias: true, name: name + ".lora_up")
    return base + up(down(input))
  }

  // The residual stream stays in fp32: it outgrows fp16 for a few tokens in later blocks.
  var x = dense(w, "x_embedder.proj.1")(patches).to(.Float32)
  let timeHidden = Swish()(dense(w, "t_embedder.1.linear_1")(time).to(.Float32)).to(.Float16)
  let adalnLoRA = dense(3 * w, "t_embedder.1.linear_2")(timeHidden)  // [1, 6144]
  let emb = rmsNorm(time, "t_embedding_norm", channels: w)
  let embActivated = Swish()(emb.to(.Float32)).to(.Float16)

  /// (shift, scale + 1, gate) for one modulation, each [1, 2048]; the gate in fp32,
  /// because gate x block output reaches ~250,000 from block 12 on (fp16 tops at 65,504).
  func modulation(_ p: String) -> (Model.IO, Model.IO, Model.IO) {
    let m = dense(3 * w, p + ".2")(dense(256, p + ".1")(embActivated)) + adalnLoRA
    func part(_ i: Int) -> Model.IO { m.reshaped([1, w], offset: [0, i * w], strides: [3 * w, 1]) }
    return (part(0), (1 + part(1).to(.Float32)).to(.Float16), part(2).to(.Float32))
  }
  func layerNorm(_ x: Model.IO) -> Model.IO {
    LayerNorm(epsilon: 1e-6, axis: [1], elementwiseAffine: false)(x).to(.Float16)
  }
  func attention(_ p: String, _ query: Model.IO, _ ctx: Model.IO, contextLength: Int, rope: Bool)
    -> Model.IO
  {
    func heads(_ t: Model.IO, _ length: Int, _ norm: String) -> Model.IO {
      let normed = rmsNorm(
        t.reshaped([1, length, AnimaConfig.ditHeads, AnimaConfig.ditHeadDim]), p + norm,
        channels: AnimaConfig.ditHeadDim, perHead: true)
      return rope ? Functional.cmul(left: normed, right: rotary) : normed
    }
    let q = heads(projection(w, p + "q_proj", query), tokens, "q_norm")
    let k = heads(projection(w, p + "k_proj", ctx), contextLength, "k_norm")
    let v = projection(w, p + "v_proj", ctx).reshaped([
      1, contextLength, AnimaConfig.ditHeads, AnimaConfig.ditHeadDim,
    ])
    // As Draw Things runs Cosmos: queries pre-scaled, fp16 attention.
    let out = ScaledDotProductAttention(scale: 1, flags: [.Float16])(
      (1 / Float(AnimaConfig.ditHeadDim).squareRoot()) * q, k, v
    ).reshaped([tokens, w])
    return projection(w, p + "output_proj", out)
  }

  for block in 0..<layers {
    let p = "blocks.\(block)."
    var (shift, scale, gate) = modulation(p + "adaln_modulation_self_attn")
    var n = layerNorm(x) .* scale + shift
    x = x + attention(p + "self_attn.", n, n, contextLength: tokens, rope: true).to(.Float32) .* gate
    (shift, scale, gate) = modulation(p + "adaln_modulation_cross_attn")
    n = layerNorm(x) .* scale + shift
    x =
      x
      + attention(p + "cross_attn.", n, context, contextLength: AnimaConfig.contextLength, rope: false)
      .to(.Float32) .* gate
    (shift, scale, gate) = modulation(p + "adaln_modulation_mlp")
    n = layerNorm(x) .* scale + shift
    let hidden = GELU()(projection(AnimaConfig.ditFFN, p + "mlp.layer1", n).to(.Float32)).to(.Float16)
    x = x + projection(w, p + "mlp.layer2", hidden).to(.Float32) .* gate
  }
  if hiddenOutput { return Model([patches, time, context, rotary], [x.to(.Float16)]) }

  let m =
    dense(2 * w, "final_layer.adaln_modulation.2")(
      dense(256, "final_layer.adaln_modulation.1")(embActivated))
    + adalnLoRA.reshaped([1, 2 * w], offset: [0, 0], strides: [3 * w, 1])
  let shift = m.reshaped([1, w], offset: [0, 0], strides: [2 * w, 1])
  let scale = (1 + m.reshaped([1, w], offset: [0, w], strides: [2 * w, 1]).to(.Float32)).to(.Float16)
  let out = dense(64, "final_layer.linear")(layerNorm(x) .* scale + shift)
  return Model([patches, time, context, rotary], [out])
}

/// Time sinusoid [1, 2048] for sigma: cos then sin of sigma · 10000^(-i/1024).
func animaTimeSinusoid(_ sigma: Double) -> Tensor<Float16> {
  var t = Tensor<Float16>(.CPU, .WC(1, AnimaConfig.ditWidth))
  let half = AnimaConfig.ditWidth / 2
  for i in 0..<half {
    // The reference computes these in fp32.
    let frequency = Float(exp(-log(10_000.0) * Double(i) / Double(half)))
    let angle = Float(sigma) * frequency
    t[0, i] = Float16(cos(angle))
    t[0, i + half] = Float16(sin(angle))
  }
  return t
}

/// DiT rotary table [1, H·W, 1, 128] for a single frame: 64 frequency slots per token,
/// 22 temporal (angle 0 for one frame), 21 along height, 21 along width.
func animaDiTRotary(height: Int, width: Int) -> Tensor<Float16> {
  let headDim = 128
  let dimH = headDim / 6 * 2  // 42
  let dimT = headDim - 2 * dimH  // 44
  let hTheta = 10_000.0 * pow(4.0, Double(dimH) / Double(dimH - 2))
  let spatial = (0..<(dimH / 2)).map { 1 / pow(hTheta, Double(2 * $0) / Double(dimH)) }
  var table = Tensor<Float16>(.CPU, .NHWC(1, height * width, 1, headDim))
  for y in 0..<height {
    for x in 0..<width {
      let token = y * width + x
      var angles = [Double](repeating: 0, count: dimT / 2)
      angles += spatial.map { Double(y) * $0 }
      angles += spatial.map { Double(x) * $0 }
      for (j, angle) in angles.enumerated() {
        table[0, token, 0, 2 * j] = Float16(Float(cos(Float(angle))))
        table[0, token, 0, 2 * j + 1] = Float16(Float(sin(Float(angle))))
      }
    }
  }
  return table
}

// MARK: - VAE decoder

/// Qwen-Image (Wan 2.1) VAE decoder for one frame, NCHW. Input: raw latent [1, 16, h, w].
/// Output [1, 3, 8h, 8w] in about [-1, 1]. Norms are RMS over channels times a gain.
func AnimaVAEDecoder(latentHeight: Int, latentWidth: Int) -> Model {
  let z = Input()
  func conv(_ filters: Int, _ name: String, size: Int = 3) -> Convolution {
    let pad = size / 2
    return Convolution(
      groups: 1, filters: filters, filterSize: [size, size],
      hint: Hint(stride: [1, 1], border: Hint.Border(begin: [pad, pad], end: [pad, pad])),
      format: .OIHW, name: name)
  }
  func norm(_ x: Model.IO, _ name: String, channels: Int) -> Model.IO {
    let gamma = Parameter<Float16>(.GPU(0), .NCHW(1, channels, 1, 1), name: name + ".gamma")
    return RMSNorm(epsilon: 1e-12, axis: [1], elementwiseAffine: false)(x.to(.Float32))
      .to(.Float16) .* gamma()
  }
  func residual(_ x: Model.IO, _ p: String, inChannels: Int, outChannels: Int) -> Model.IO {
    var h = conv(outChannels, p + ".residual.2")(Swish()(norm(x, p + ".residual.0", channels: inChannels)))
    h = conv(outChannels, p + ".residual.6")(Swish()(norm(h, p + ".residual.3", channels: outChannels)))
    let shortcut = inChannels == outChannels ? x : conv(outChannels, p + ".shortcut", size: 1)(x)
    return h + shortcut
  }
  func attention(_ x: Model.IO, _ p: String, channels c: Int, height: Int, width: Int) -> Model.IO {
    let hw = height * width
    let qkv = conv(3 * c, p + ".to_qkv", size: 1)(norm(x, p + ".norm", channels: c))
      .reshaped([3, c, hw])
    func part(_ i: Int) -> Model.IO {
      qkv.reshaped([1, c, hw], offset: [i, 0, 0], strides: [c * hw, hw, 1]).contiguous()
    }
    let q = part(0) * (1 / Float(c).squareRoot())
    let k = part(1)
    let v = part(2)
    // A full hw x hw score matrix is 512 MB at 1024x1024; work in query chunks.
    let chunk = 4_096
    var pieces: [Model.IO] = []
    for start in stride(from: 0, to: hw, by: chunk) {
      let count = min(chunk, hw - start)
      let qc = q.reshaped([1, c, count], offset: [0, 0, start], strides: [c * hw, hw, 1])
        .contiguous()
      let scores = Matmul(transposeA: (1, 2))(qc, k).reshaped([count, hw]).softmax()
        .reshaped([1, count, hw])
      pieces.append(Matmul(transposeB: (1, 2))(v, scores))  // [1, c, count]
    }
    var attended = pieces[0]
    for piece in pieces.dropFirst() { attended = Functional.concat(axis: 2, attended, piece) }
    attended = attended.reshaped([1, c, height, width])
    return conv(c, p + ".proj", size: 1)(attended) + x
  }

  var x = conv(16, "conv2", size: 1)(z)
  x = conv(384, "decoder.conv1")(x)
  x = residual(x, "decoder.middle.0", inChannels: 384, outChannels: 384)
  x = attention(x, "decoder.middle.1", channels: 384, height: latentHeight, width: latentWidth)
  x = residual(x, "decoder.middle.2", inChannels: 384, outChannels: 384)
  // (index, kind, in, out): resample doubles the size and convolves to `out` channels.
  let stages: [(Int, Bool, Int, Int)] = [
    (0, false, 384, 384), (1, false, 384, 384), (2, false, 384, 384), (3, true, 384, 192),
    (4, false, 192, 384), (5, false, 384, 384), (6, false, 384, 384), (7, true, 384, 192),
    (8, false, 192, 192), (9, false, 192, 192), (10, false, 192, 192), (11, true, 192, 96),
    (12, false, 96, 96), (13, false, 96, 96), (14, false, 96, 96),
  ]
  for (index, resample, inChannels, outChannels) in stages {
    let p = "decoder.upsamples.\(index)"
    if resample {
      x = conv(outChannels, p + ".resample.1")(
        Upsample(.nearest, widthScale: 2, heightScale: 2)(x))
    } else {
      x = residual(x, p, inChannels: inChannels, outChannels: outChannels)
    }
  }
  x = conv(3, "decoder.head.2")(Swish()(norm(x, "decoder.head.0", channels: 96)))
  return Model([z], [x])  // about [-1, 1]; clamped when converted to pixels
}
