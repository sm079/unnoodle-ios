import Foundation

/// Saves diagnostic reports as plain-text files in the app's Documents folder
/// (visible in the Files app under "GenLab") so they can be shared as files.
enum ReportStore {
  static var directory: URL {
    let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    return documents.appendingPathComponent("Reports", isDirectory: true)
  }

  /// Writes `text` to `GenLab-<kind>-<MMDD-HHmmss>.txt` and returns its URL.
  @discardableResult
  static func save(_ text: String, kind: String) throws -> URL {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let formatter = DateFormatter()
    formatter.locale = Locale(identifier: "en_US_POSIX")
    formatter.timeZone = TimeZone(identifier: "UTC")
    formatter.dateFormat = "MMdd-HHmmss"
    let name = "GenLab-\(kind)-\(formatter.string(from: Date())).txt"
    let url = directory.appendingPathComponent(name)
    try text.write(to: url, atomically: true, encoding: .utf8)
    return url
  }
}
