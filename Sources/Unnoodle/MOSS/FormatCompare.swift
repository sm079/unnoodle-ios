import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Generates the same prompts and seeds with each DiT weight format and saves each set
/// side by side (q8p left, i8x right) as one PNG next to the report, to judge what the
/// int8 matmuls cost in image quality.
enum FormatCompare {
  static let prompts: [(String, UInt64)] = [
    ("A red teapot on a wooden table beside a window, soft morning light.", 7),
    (
      "Close-up photo of an old bookshop window with a hand-painted sign reading "
        + "\"OPEN DAILY\", stacks of worn books and a sleeping tabby cat, fine detail.", 11
    ),
  ]

  static func run(log: @escaping (String) -> Void) {
    log(DeviceInfo.summary())
    log(EngineSettings.summary)
    let formats = [ModelFiles.DiTWeights.q8p, .i8x].filter(\.isPresent)
    guard formats.count == 2 else {
      log("Both moss_image_sft_q8p.ckpt and moss_image_sft_i8x.ckpt are needed.")
      return
    }
    defer { ModelFiles.ditWeightsOverride = nil }
    for (index, (prompt, seed)) in prompts.enumerated() {
      var images: [CGImage] = []
      for format in formats {
        ModelFiles.ditWeightsOverride = format
        log("")
        log("== \(format), prompt \(index + 1), seed \(seed)")
        do {
          var run = Workflows.TextToImage(model: .moss, prompt: prompt, width: 1024, height: 1024)
          run.sampler.seed = seed
          let result = try autoreleasepool { try Workflows.run(run, log: log) }
          images.append(result.image)
        } catch {
          log("FAILED: \(error)")
          return
        }
      }
      do {
        let url = try saveSideBySide(images, name: "compare-\(index + 1)-q8p-left-i8x-right")
        log("saved \(url.lastPathComponent)")
      } catch {
        log("FAILED to save the comparison: \(error)")
      }
    }
    log("")
    log("Done.")
  }

  /// Draws the images left to right into one PNG in the reports folder.
  static func saveSideBySide(_ images: [CGImage], name: String) throws -> URL {
    let width = images.reduce(0) { $0 + $1.width }
    let height = images.map(\.height).max() ?? 0
    guard
      let context = CGContext(
        data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { throw PipelineError("cannot create the comparison canvas") }
    var x = 0
    for image in images {
      context.draw(image, in: CGRect(x: x, y: 0, width: image.width, height: image.height))
      x += image.width
    }
    guard let combined = context.makeImage() else { throw PipelineError("cannot render the comparison") }
    try FileManager.default.createDirectory(at: ReportStore.directory, withIntermediateDirectories: true)
    let formatter = DateFormatter()
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.timeZone = TimeZone(identifier: "UTC")
    formatter.dateFormat = "MMdd-HHmmss"
    let url = ReportStore.directory.appendingPathComponent(
      "unnoodle-\(name)-\(formatter.string(from: Date())).png")
    guard
      let destination = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil)
    else { throw PipelineError("cannot write \(url.lastPathComponent)") }
    CGImageDestinationAddImage(destination, combined, nil)
    guard CGImageDestinationFinalize(destination) else {
      throw PipelineError("cannot write \(url.lastPathComponent)")
    }
    return url
  }
}
