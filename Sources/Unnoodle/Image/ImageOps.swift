import CoreGraphics
import Foundation
import ImageIO
import NNC
import UniformTypeIdentifiers

/// The part of an image to change, normalized to the image (origin top left): a rectangle,
/// or a painted bitmap of any size (non-zero = change) stretched over the image.
struct RegionMask {
  var rect: CGRect?
  var width = 0
  var height = 0
  var values: [UInt8] = []

  init(rect: CGRect) { self.rect = rect }

  init(width: Int, height: Int, values: [UInt8]) {
    self.width = width
    self.height = height
    self.values = values
  }

  /// Whether the point (normalized) is to change.
  func contains(_ x: Double, _ y: Double) -> Bool {
    if let rect { return rect.contains(CGPoint(x: x, y: y)) }
    guard width > 0, height > 0 else { return false }
    let px = min(width - 1, max(0, Int(x * Double(width))))
    let py = min(height - 1, max(0, Int(y * Double(height))))
    return values[py * width + px] > 127
  }

  /// Normalized bounds of the area to change; nil when nothing is marked.
  var bounds: CGRect? {
    if let rect { return rect.isEmpty ? nil : rect }
    var minX = width, minY = height, maxX = -1, maxY = -1
    for y in 0..<height {
      for x in 0..<width where values[y * width + x] > 127 {
        minX = min(minX, x)
        maxX = max(maxX, x)
        minY = min(minY, y)
        maxY = max(maxY, y)
      }
    }
    guard maxX >= 0 else { return nil }
    return CGRect(
      x: Double(minX) / Double(width), y: Double(minY) / Double(height),
      width: Double(maxX - minX + 1) / Double(width), height: Double(maxY - minY + 1) / Double(height))
  }

  var summary: String {
    guard let b = bounds else { return "empty region" }
    return String(
      format: "%@ region %.2f,%.2f to %.2f,%.2f", rect != nil ? "rectangle" : "painted", b.minX, b.minY, b.maxX, b.maxY)
  }
}

/// Model-independent image and mask operations. Regions are normalized (0-1), origin top left.
enum ImageOps {
  /// Sides (multiples of `multiple`) for an aspect ratio, about `area` pixels in total.
  static func dimensions(width: Int, height: Int, area: Double, multiple: Int = 16) -> (width: Int, height: Int) {
    let scale = (area / Double(width * height)).squareRoot()
    func round(_ v: Double) -> Int { max(multiple, Int((v / Double(multiple)).rounded()) * multiple) }
    return (round(Double(width) * scale), round(Double(height) * scale))
  }

  /// Sides (multiples of `multiple`) for an image whose long side is at most `maxSide`;
  /// smaller images keep their size (rounded).
  static func fitting(width: Int, height: Int, maxSide: Int, multiple: Int = 16) -> (width: Int, height: Int) {
    let scale = min(1, Double(maxSide) / Double(max(width, height)))
    return dimensions(width: width, height: height, area: Double(width * height) * scale * scale, multiple: multiple)
  }

  /// RGBA bytes of an image drawn at width x height (row 0 at the top).
  static func drawPixels(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
    var data = [UInt8](repeating: 0, count: width * height * 4)
    guard
      let context = CGContext(
        data: &data, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw PipelineError("cannot draw the image") }
    context.interpolationQuality = .high
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    return data
  }

  /// An image from RGBA bytes (alpha ignored).
  static func makeImage(_ pixels: [UInt8], width: Int, height: Int) throws -> CGImage {
    let provider = CGDataProvider(data: Data(pixels) as CFData)!
    guard
      let image = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw PipelineError("cannot build an image") }
    return image
  }

  /// An image from a planar tensor [3, height, width] in [-1, 1].
  static func rgbImage(_ tensor: Tensor<Float16>, width: Int, height: Int) throws -> CGImage {
    var pixels = [UInt8](repeating: 255, count: width * height * 4)
    tensor.withUnsafeBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      let plane = width * height
      for i in 0..<plane {
        for c in 0..<3 {
          let v = (Float(p[c * plane + i]) + 1) * 127.5
          pixels[i * 4 + c] = UInt8(max(0, min(255, v.rounded())))
        }
      }
    }
    return try makeImage(pixels, width: width, height: height)
  }

  /// A planar tensor [1, 3, height, width] in [-1, 1] of an image drawn at that size.
  static func planarTensor(_ image: CGImage, width: Int, height: Int) throws -> Tensor<Float16> {
    let pixels = try drawPixels(image, width: width, height: height)
    var input = Tensor<Float16>(.CPU, .NCHW(1, 3, height, width))
    input.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      let plane = width * height
      for i in 0..<plane {
        for c in 0..<3 { p[c * plane + i] = Float16(Float(pixels[i * 4 + c]) / 127.5 - 1) }
      }
    }
    return input
  }

  /// Per cell of a grid, true when the cell is kept: no part of it is marked.
  static func keepMask(mask: RegionMask, gridHeight: Int, gridWidth: Int) -> [Bool] {
    if let rect = mask.rect { return keepMask(region: rect, gridHeight: gridHeight, gridWidth: gridWidth) }
    var kept = [Bool](repeating: true, count: gridHeight * gridWidth)
    for y in 0..<mask.height {
      let cy = min(gridHeight - 1, y * gridHeight / mask.height)
      for x in 0..<mask.width where mask.values[y * mask.width + x] > 127 {
        kept[cy * gridWidth + min(gridWidth - 1, x * gridWidth / mask.width)] = false
      }
    }
    return kept
  }

  /// Per cell of a grid, true when the cell is kept: it does not touch the region. A
  /// cell is regenerated if any of its pixels is in the region.
  static func keepMask(region: CGRect, gridHeight: Int, gridWidth: Int) -> [Bool] {
    (0..<(gridHeight * gridWidth)).map { token in
      let y = token / gridWidth
      let x = token % gridWidth
      let cell = CGRect(
        x: Double(x) / Double(gridWidth), y: Double(y) / Double(gridHeight),
        width: 1 / Double(gridWidth), height: 1 / Double(gridHeight))
      return !cell.intersects(region)
    }
  }

  /// `edited` inside the region, `original` outside it, blended over a soft edge of
  /// `feather` pixels just inside the region, so pixels outside it are exactly the original.
  static func composite(_ edited: CGImage, over original: CGImage, region: CGRect, feather: Double = 24)
    throws -> CGImage
  {
    let width = edited.width
    let height = edited.height
    let a = try drawPixels(edited, width: width, height: height)
    let b = try drawPixels(original, width: width, height: height)
    var out = [UInt8](repeating: 255, count: width * height * 4)
    let rect = CGRect(
      x: region.minX * Double(width), y: region.minY * Double(height),
      width: region.width * Double(width), height: region.height * Double(height))
    for y in 0..<height {
      for x in 0..<width {
        let px = Double(x) + 0.5
        let py = Double(y) + 0.5
        // Distance inside the region's nearest edge; 0 or less is outside.
        let inside = min(px - rect.minX, rect.maxX - px, py - rect.minY, rect.maxY - py)
        let w = feather > 0 ? max(0, min(1, inside / feather)) : (inside > 0 ? 1 : 0)
        let i = (y * width + x) * 4
        for c in 0..<3 {
          out[i + c] = UInt8((Double(a[i + c]) * w + Double(b[i + c]) * (1 - w)).rounded())
        }
      }
    }
    return try makeImage(out, width: width, height: height)
  }

  /// A repaint canvas, as the ComfyUI-MOSS-AnyPaint node prepares it: `source` is the image
  /// stretched to width x height; `condition` is the same with the region's pixels filled
  /// with the median colour (per channel) of the rest.
  static func repaintCanvas(_ image: CGImage, mask: RegionMask, width: Int, height: Int) throws
    -> (source: CGImage, condition: CGImage)
  {
    var known = try drawPixels(image, width: width, height: height)
    let region = mask.rect ?? .zero
    let box = CGRect(
      x: region.minX * Double(width), y: region.minY * Double(height),
      width: region.width * Double(width), height: region.height * Double(height))
    func generated(_ x: Int, _ y: Int) -> Bool {
      mask.rect != nil
        ? box.contains(CGPoint(x: Double(x) + 0.5, y: Double(y) + 0.5))
        : mask.contains((Double(x) + 0.5) / Double(width), (Double(y) + 0.5) / Double(height))
    }
    var histograms = [[Int]](repeating: [Int](repeating: 0, count: 256), count: 3)
    var keptCount = 0
    for y in 0..<height {
      for x in 0..<width where !generated(x, y) {
        let i = (y * width + x) * 4
        for c in 0..<3 { histograms[c][Int(known[i + c])] += 1 }
        keptCount += 1
      }
    }
    let median = histograms.map { histogram -> UInt8 in
      var seen = 0
      for (value, count) in histogram.enumerated() {
        seen += count
        if 2 * seen >= keptCount { return UInt8(value) }
      }
      return 127
    }
    let source = try makeImage(known, width: width, height: height)
    for y in 0..<height {
      for x in 0..<width where generated(x, y) {
        let i = (y * width + x) * 4
        for c in 0..<3 { known[i + c] = keptCount > 0 ? median[c] : 127 }
      }
    }
    return (source, try makeImage(known, width: width, height: height))
  }

  /// Saves a PNG to Documents/Images.
  static func save(_ image: CGImage) throws -> URL {
    let folder = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Images", isDirectory: true)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let formatter = DateFormatter()
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.dateFormat = "MMdd-HHmmss"
    let url = folder.appendingPathComponent("unnoodle-\(formatter.string(from: Date())).png")
    guard
      let destination = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw PipelineError("cannot write PNG") }
    CGImageDestinationAddImage(destination, image, nil)
    CGImageDestinationFinalize(destination)
    return url
  }
}

struct PipelineError: Error, CustomStringConvertible {
  let description: String
  init(_ description: String) { self.description = description }
}
