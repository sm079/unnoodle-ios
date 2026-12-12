import UIKit

/// Built-in photos with an edit instruction, for testing edits without picking a photo.
struct EditExample: Identifiable {
  let file: String
  let instruction: String
  /// A fixed region for testing regional edits (normalized, origin top left).
  let region: CGRect
  /// For the region (MOSS AnyPaint): a description of the whole finished image.
  let regionPrompt: String
  var id: String { file }

  static let all = [
    EditExample(
      file: "teapot", instruction: "Change the teapot to glossy blue ceramic. Keep everything else unchanged.",
      region: CGRect(x: 0.16, y: 0.30, width: 0.76, height: 0.52),
      regionPrompt:
        "A glossy blue ceramic teapot on a wooden table beside a window, soft morning light, a potted plant on the left."),
    EditExample(
      file: "bookshop",
      instruction: "Make the sleeping cat orange. Keep the sign, the books and the window unchanged.",
      region: CGRect(x: 0.40, y: 0.54, width: 0.60, height: 0.30),
      regionPrompt:
        "An orange tabby cat sleeping on old books in a bookshop window, beside a hand-painted OPEN DAILY sign."),
  ]

  var image: UIImage? {
    Bundle.module.url(forResource: file, withExtension: "jpg", subdirectory: "EditExamples")
      .flatMap { UIImage(contentsOfFile: $0.path) }
  }
}
