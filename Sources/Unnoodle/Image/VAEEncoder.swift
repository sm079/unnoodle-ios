import Foundation
import NNC

/// FLUX.2 VAE encoder (channels 128/256/512/512, /8), the counterpart of FLUX2Decoder
/// and built from the same pieces. Input [1, 3, H, W] fp16 in [-1, 1] (NCHW), H and W
/// multiples of 16. Output [1, 64, H/8, W/8]: the latent mean (channels 0-31) and log
/// variance (32-63), after quant_conv.
func FLUX2Encoder(height: Int, width: Int) -> Model {
  let channels = [128, 256, 512, 512]
  let x = Input()

  func conv(_ filters: Int, _ name: String, size: Int = 3) -> Convolution {
    let pad = size / 2
    return Convolution(
      groups: 1, filters: filters, filterSize: [size, size],
      hint: Hint(stride: [1, 1], border: Hint.Border(begin: [pad, pad], end: [pad, pad])),
      format: .OIHW, name: name)
  }
  func groupNorm(_ x: Model.IO, _ name: String, channels: Int) -> Model.IO {
    let gamma = Parameter<Float16>(.GPU(0), .NCHW(1, channels, 1, 1), name: name + ".gamma")
    let beta = Parameter<Float16>(.GPU(0), .NCHW(1, channels, 1, 1), name: name + ".beta")
    let normalized = GroupNorm(
      axis: 1, groups: 32, epsilon: 1e-6, reduce: [2, 3], elementwiseAffine: false)(x)
    return normalized .* gamma() + beta()
  }
  func resnet(_ x: Model.IO, _ prefix: String, inChannels: Int, outChannels: Int) -> Model.IO {
    var out = Swish()(groupNorm(x, prefix + ".norm1", channels: inChannels))
    out = conv(outChannels, prefix + ".conv1")(out)
    out = Swish()(groupNorm(out, prefix + ".norm2", channels: outChannels))
    out = conv(outChannels, prefix + ".conv2")(out)
    if inChannels != outChannels {
      return conv(outChannels, prefix + ".nin_shortcut", size: 1)(x) + out
    }
    return x + out
  }
  func attention(_ x: Model.IO, _ prefix: String, channels c: Int, height: Int, width: Int)
    -> Model.IO
  {
    let hw = height * width
    let normed = groupNorm(x, prefix + ".norm", channels: c)
    let k = conv(c, prefix + ".k", size: 1)(normed).reshaped([1, c, hw])
    let q = (conv(c, prefix + ".q", size: 1)(normed) * (1 / Float(c).squareRoot()))
      .reshaped([1, c, hw])
    let v = conv(c, prefix + ".v", size: 1)(normed).reshaped([1, c, hw])
    let chunk = 4_096
    var out: Model.IO? = nil
    for start in stride(from: 0, to: hw, by: chunk) {
      let count = min(chunk, hw - start)
      let qc = q.reshaped([1, c, count], offset: [0, 0, start], strides: [c * hw, hw, 1])
        .contiguous()
      let scores = Matmul(transposeA: (1, 2))(qc, k).reshaped([count, hw]).softmax()
        .reshaped([1, count, hw])
      let piece = Matmul(transposeB: (1, 2))(v, scores)  // [1, c, count]
      out = out.map { Functional.concat(axis: 2, $0, piece) } ?? piece
    }
    return x + conv(c, prefix + ".proj_out", size: 1)(out!.reshaped([1, c, height, width]))
  }

  var out = conv(channels[0], "encoder.conv_in")(x)
  var previous = channels[0]
  var h = height
  var w = width
  for (i, channel) in channels.enumerated() {
    for j in 0..<2 {
      out = resnet(out, "encoder.down.\(i).block.\(j)", inChannels: previous, outChannels: channel)
      previous = channel
    }
    if i < channels.count - 1 {
      // Pad one row and column at the end, then a stride-2 3x3 convolution.
      out = Convolution(
        groups: 1, filters: channel, filterSize: [3, 3],
        hint: Hint(stride: [2, 2], border: Hint.Border(begin: [0, 0], end: [1, 1])),
        format: .OIHW, name: "encoder.down.\(i).downsample.conv")(out)
      h /= 2
      w /= 2
    }
  }
  out = resnet(out, "encoder.mid.block_1", inChannels: previous, outChannels: previous)
  out = attention(out, "encoder.mid.attn_1", channels: previous, height: h, width: w)
  out = resnet(out, "encoder.mid.block_2", inChannels: previous, outChannels: previous)
  out = Swish()(groupNorm(out, "encoder.norm_out", channels: previous))
  out = conv(64, "encoder.conv_out")(out)
  out = conv(64, "encoder.quant_conv", size: 1)(out)
  return Model([x], [out])
}
