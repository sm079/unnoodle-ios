import Foundation

/// Saves diagnostic reports as plain-text files in the app's Documents folder
/// (visible in the Files app under "unnoodle") so they can be shared as files.
///
/// A run writes each line to `<name>.partial.txt` as it is logged, flushed to
/// disk, and renames it to `<name>.txt` when it finishes. A `.partial.txt` left
/// behind means the app died mid-run; its last lines show how far it got.
enum ReportStore {
  static var directory: URL {
    let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    return documents.appendingPathComponent("Reports", isDirectory: true)
  }

  /// Reports from runs that never finished, newest first.
  static func unfinishedReports() -> [URL] {
    let files =
      (try? FileManager.default.contentsOfDirectory(
        at: directory, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
    return files.filter { $0.lastPathComponent.hasSuffix(".partial.txt") }
      .sorted { $0.lastPathComponent > $1.lastPathComponent }
  }

  /// Marks an unfinished report as seen by renaming it to `<name>.crashed.txt`.
  @discardableResult
  static func markSeen(_ url: URL) -> URL {
    let name = url.lastPathComponent.replacingOccurrences(of: ".partial.txt", with: ".crashed.txt")
    let target = url.deletingLastPathComponent().appendingPathComponent(name)
    try? FileManager.default.moveItem(at: url, to: target)
    return target
  }

  /// A report being written line by line.
  final class LiveReport {
    let partialURL: URL
    let finalURL: URL
    private let handle: FileHandle?

    init(kind: String) {
      let formatter = DateFormatter()
      formatter.locale = Locale(identifier: "en_US_POSIX")
      formatter.timeZone = TimeZone(identifier: "UTC")
      formatter.dateFormat = "MMdd-HHmmss"
      let name = "unnoodle-\(kind)-\(formatter.string(from: Date()))"
      try? FileManager.default.createDirectory(
        at: ReportStore.directory, withIntermediateDirectories: true)
      partialURL = ReportStore.directory.appendingPathComponent("\(name).partial.txt")
      finalURL = ReportStore.directory.appendingPathComponent("\(name).txt")
      FileManager.default.createFile(atPath: partialURL.path, contents: nil)
      handle = try? FileHandle(forWritingTo: partialURL)
    }

    /// Appends a line and forces it to disk, so it survives a crash.
    func append(_ line: String) {
      guard let handle, let data = (line + "\n").data(using: .utf8) else { return }
      try? handle.write(contentsOf: data)
      try? handle.synchronize()
    }

    /// Closes the report and returns its final URL.
    func finish() -> URL? {
      try? handle?.close()
      try? FileManager.default.moveItem(at: partialURL, to: finalURL)
      return FileManager.default.fileExists(atPath: finalURL.path) ? finalURL : nil
    }
  }
}
