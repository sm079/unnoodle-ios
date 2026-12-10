// Adapted from swift-diffusion (examples/flux2/main.swift, Decoder).
// Copyright (c) 2022, Liu Liu. All rights reserved.
// Licensed under the BSD 3-Clause License; see THIRD_PARTY_NOTICES.md.
//
// Changes: weights come from an s4nnc store (models named after source tensors,
// group-norm gain/shift as separate parameters), and the mid-block attention is
// computed in query chunks so 1024x1024 decodes stay within memory.

import Foundation
import NNC

/// FLUX.2 VAE decoder (channels 128/256/512/512, 32 latent channels, /8).
/// Input [1, 32, H/8, W/8] fp16 (NCHW). Output [1, 3, H, W] in about [-1, 1].
func FLUX2Decoder(latentHeight: Int, latentWidth: Int) -> Model {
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
    // A full hw x hw score matrix is 512 MB at 1024x1024; do it in query chunks.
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
    var out = pieces[0]
    for piece in pieces.dropFirst() { out = Functional.concat(axis: 2, out, piece) }
    return x + conv(c, prefix + ".proj_out", size: 1)(out.reshaped([1, c, height, width]))
  }

  var previous = channels.last!
  var out = conv(32, "decoder.post_quant_conv", size: 1)(x)
  out = conv(previous, "decoder.conv_in")(out)
  out = resnet(out, "decoder.mid.block_1", inChannels: previous, outChannels: previous)
  out = attention(
    out, "decoder.mid.attn_1", channels: previous, height: latentHeight, width: latentWidth)
  out = resnet(out, "decoder.mid.block_2", inChannels: previous, outChannels: previous)
  for (i, channel) in channels.enumerated().reversed() {
    for j in 0..<3 {
      out = resnet(
        out, "decoder.up.\(i).block.\(j)", inChannels: previous, outChannels: channel)
      previous = channel
    }
    if i > 0 {
      out = Upsample(.nearest, widthScale: 2, heightScale: 2)(out)
      out = conv(channel, "decoder.up.\(i).upsample.conv")(out)
    }
  }
  out = Swish()(groupNorm(out, "decoder.norm_out", channels: previous))
  out = conv(3, "decoder.conv_out")(out)
  return Model([x], [out])
}

/// Transformer latents [pixels, 128] (token-major, grid x grid) to VAE latents
/// [1, 32, 2·grid, 2·grid]: undo the latent batch norm, then 2x2 un-patchify.
func mossLatentsToVAE(
  _ latents: Tensor<Float16>, grid: Int, mean: [Float], variance: [Float]
) -> Tensor<Float16> {
  mossLatentsToVAE(latents, gridHeight: grid, gridWidth: grid, mean: mean, variance: variance)
}

/// Transformer latents [gridHeight · gridWidth, 128] to VAE latents
/// [1, 32, 2·gridHeight, 2·gridWidth]: undo the latent batch norm, then 2x2 un-patchify.
func mossLatentsToVAE(
  _ latents: Tensor<Float16>, gridHeight: Int, gridWidth: Int, mean: [Float], variance: [Float]
) -> Tensor<Float16> {
  let height = 2 * gridHeight
  let width = 2 * gridWidth
  var out = Tensor<Float16>(.CPU, .NCHW(1, 32, height, width))
  latents.withUnsafeBytes { inRaw in
    let input = inRaw.bindMemory(to: Float16.self)
    out.withUnsafeMutableBytes { outRaw in
      let o = outRaw.bindMemory(to: Float16.self)
      for y in 0..<gridHeight {
        for x in 0..<gridWidth {
          let token = y * gridWidth + x
          for channel in 0..<128 {
            let std = (variance[channel] + 1e-4).squareRoot()
            let value = Float(input[token * 128 + channel]) * std + mean[channel]
            // Channel c·4 + i·2 + j of the patch goes to pixel (2y + i, 2x + j) of c.
            let c = channel / 4
            let i = (channel / 2) % 2
            let j = channel % 2
            o[(c * height + 2 * y + i) * width + 2 * x + j] = Float16(value)
          }
        }
      }
    }
  }
  return out
}

/// The inverse: VAE encoder output [1, 64, 2·gridHeight, 2·gridWidth] (the first 32
/// channels are the latent mean) to normalized transformer latents
/// [gridHeight · gridWidth, 128] (2x2 patchify, then the latent batch norm).
func vaeToMossLatents(
  _ encoded: Tensor<Float16>, gridHeight: Int, gridWidth: Int, mean: [Float], variance: [Float]
) -> Tensor<Float16> {
  let height = 2 * gridHeight
  let width = 2 * gridWidth
  var out = Tensor<Float16>(.CPU, .WC(gridHeight * gridWidth, 128))
  encoded.withUnsafeBytes { inRaw in
    let input = inRaw.bindMemory(to: Float16.self)
    out.withUnsafeMutableBytes { outRaw in
      let o = outRaw.bindMemory(to: Float16.self)
      for y in 0..<gridHeight {
        for x in 0..<gridWidth {
          let token = y * gridWidth + x
          for channel in 0..<128 {
            let c = channel / 4
            let i = (channel / 2) % 2
            let j = channel % 2
            let value = Float(input[(c * height + 2 * y + i) * width + 2 * x + j])
            o[token * 128 + channel] = Float16(
              (value - mean[channel]) / (variance[channel] + 1e-4).squareRoot())
          }
        }
      }
    }
  }
  return out
}
