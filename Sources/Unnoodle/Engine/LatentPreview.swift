import CoreGraphics
import Foundation

/// Cheap previews while sampling: the model's current estimate of the clean latents,
/// mapped to RGB by a fixed linear projection per latent channel (ComfyUI's
/// latent_rgb_factors). No VAE: a preview costs a few milliseconds on the CPU and comes
/// out at the latent resolution (1/8 of the output's side).
enum LatentPreview {
  /// The clean-latent estimate for flow matching: x - sigma · velocity.
  static func denoised(_ x: [Float], velocity: [Float], sigma: Double) -> [Float] {
    let s = Float(sigma)
    return zip(x, velocity).map { $0 - s * $1 }
  }

  /// MOSS (FLUX.2 VAE): normalized transformer latents [gridHeight · gridWidth, 128], each
  /// token a 2x2 patch of 32 channels (channel c·4 + i·2 + j is pixel (i, j) of c).
  static func moss(_ latents: [Float], gridHeight: Int, gridWidth: Int) -> CGImage? {
    let width = 2 * gridWidth
    let height = 2 * gridHeight
    var pixels = [UInt8](repeating: 255, count: width * height * 4)
    for y in 0..<gridHeight {
      for x in 0..<gridWidth {
        let base = (y * gridWidth + x) * 128
        for i in 0..<2 {
          for j in 0..<2 {
            var rgb = flux2Bias
            for c in 0..<32 {
              let v = latents[base + c * 4 + i * 2 + j]
              rgb.0 += v * flux2Factors[c].0
              rgb.1 += v * flux2Factors[c].1
              rgb.2 += v * flux2Factors[c].2
            }
            write(rgb, to: &pixels, at: ((2 * y + i) * width + 2 * x + j) * 4)
          }
        }
      }
    }
    return try? ImageOps.makeImage(pixels, width: width, height: height)
  }

  /// Anima (Qwen-Image / Wan 2.1 VAE): normalized latents [16, height, width].
  static func anima(_ latents: [Float], height: Int, width: Int) -> CGImage? {
    let plane = height * width
    var pixels = [UInt8](repeating: 255, count: plane * 4)
    for p in 0..<plane {
      var rgb = wanBias
      for c in 0..<16 {
        let v = latents[c * plane + p]
        rgb.0 += v * wanFactors[c].0
        rgb.1 += v * wanFactors[c].1
        rgb.2 += v * wanFactors[c].2
      }
      write(rgb, to: &pixels, at: p * 4)
    }
    return try? ImageOps.makeImage(pixels, width: width, height: height)
  }

  /// [-1, 1] to bytes.
  private static func write(_ rgb: (Float, Float, Float), to pixels: inout [UInt8], at i: Int) {
    func byte(_ v: Float) -> UInt8 { UInt8(max(0, min(255, ((v + 1) * 127.5).rounded()))) }
    pixels[i] = byte(rgb.0)
    pixels[i + 1] = byte(rgb.1)
    pixels[i + 2] = byte(rgb.2)
  }

  private static let flux2Bias: (Float, Float, Float) = (-0.0329, -0.0718, -0.0851)
  private static let flux2Factors: [(Float, Float, Float)] = [
    (0.0058, 0.0113, 0.0073), (0.0495, 0.0443, 0.0836), (-0.0099, 0.0096, 0.0644), (0.2144, 0.3009, 0.3652),
    (0.0166, -0.0039, -0.0054), (0.0157, 0.0103, -0.0160), (-0.0398, 0.0902, -0.0235), (-0.0052, 0.0095, 0.0109),
    (-0.3527, -0.2712, -0.1666), (-0.0301, -0.0356, -0.0180), (-0.0107, 0.0078, 0.0013), (0.0746, 0.0090, -0.0941),
    (0.0156, 0.0169, 0.0070), (-0.0034, -0.0040, -0.0114), (0.0032, 0.0181, 0.0080), (-0.0939, -0.0008, 0.0186),
    (0.0018, 0.0043, 0.0104), (0.0284, 0.0056, -0.0127), (-0.0024, -0.0022, -0.0030), (0.1207, -0.0026, 0.0065),
    (0.0128, 0.0101, 0.0142), (0.0137, -0.0072, -0.0007), (0.0095, 0.0092, -0.0059), (0.0000, -0.0077, -0.0049),
    (-0.0465, -0.0204, -0.0312), (0.0095, 0.0012, -0.0066), (0.0290, -0.0034, 0.0025), (0.0220, 0.0169, -0.0048),
    (-0.0332, -0.0457, -0.0468), (-0.0085, 0.0389, 0.0609), (-0.0076, 0.0003, -0.0043), (-0.0111, -0.0460, -0.0614),
  ]

  private static let wanBias: (Float, Float, Float) = (-0.1835, -0.0868, -0.3360)
  private static let wanFactors: [(Float, Float, Float)] = [
    (-0.1299, -0.1692, 0.2932), (0.0671, 0.0406, 0.0442), (0.3568, 0.2548, 0.1747), (0.0372, 0.2344, 0.1420),
    (0.0313, 0.0189, -0.0328), (0.0296, -0.0956, -0.0665), (-0.3477, -0.4059, -0.2925), (0.0166, 0.1902, 0.1975),
    (-0.0412, 0.0267, -0.1364), (-0.1293, 0.0740, 0.1636), (0.0680, 0.3019, 0.1128), (0.0032, 0.0581, 0.0639),
    (-0.1251, 0.0927, 0.1699), (0.0060, -0.0633, 0.0005), (0.3477, 0.2275, 0.2950), (0.1984, 0.0913, 0.1861),
  ]
}
