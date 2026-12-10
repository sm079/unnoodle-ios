import Foundation

/// Keeps the models folder in step with a folder the user picked once (the PC-to-phone
/// share folder). The permission to read it is kept as a security-scoped bookmark next
/// to the models, so it survives app updates (inside LiveContainer each update gets a
/// fresh data folder). On launch, model files that are new or changed in the share
/// folder are copied in; unchanged ones are skipped.
enum ModelSync {
  /// Files copied from the share folder: converted models and check references.
  static func isModelFile(_ name: String) -> Bool {
    name.hasSuffix(".ckpt") || name.hasSuffix(".ckpt-tensordata") || name.hasSuffix(".bin")
      || (name.hasSuffix(".json") && name.contains("tokenizer"))
      || name.hasSuffix("-reference.safetensors")
  }

  private static var bookmarkFile: URL {
    ModelFiles.directory.deletingLastPathComponent().appendingPathComponent("share-folder.bookmark")
  }

  static var hasFolder: Bool { FileManager.default.fileExists(atPath: bookmarkFile.path) }

  /// Remembers the picked folder. Call with the URL from the folder picker.
  static func remember(folder: URL) throws {
    let scoped = folder.startAccessingSecurityScopedResource()
    defer { if scoped { folder.stopAccessingSecurityScopedResource() } }
    let bookmark = try folder.bookmarkData()
    try FileManager.default.createDirectory(
      at: bookmarkFile.deletingLastPathComponent(), withIntermediateDirectories: true)
    try bookmark.write(to: bookmarkFile)
  }

  /// Copies new or changed model files from the remembered folder.
  static func run(log: @escaping (String) -> Void) {
    log(DeviceInfo.summary())
    log("")
    guard let data = try? Data(contentsOf: bookmarkFile) else {
      log("No share folder chosen yet. Use Import › Choose share folder…")
      return
    }
    var stale = false
    guard
      let folder = try? URL(
        resolvingBookmarkData: data, bookmarkDataIsStale: &stale)
    else {
      log("The saved share folder can no longer be opened. Choose it again.")
      return
    }
    let scoped = folder.startAccessingSecurityScopedResource()
    defer { if scoped { folder.stopAccessingSecurityScopedResource() } }
    if stale { try? remember(folder: folder) }
    log("Share folder: \(folder.lastPathComponent)")

    let fm = FileManager.default
    try? fm.createDirectory(at: ModelFiles.directory, withIntermediateDirectories: true)
    var coordinationError: NSError?
    NSFileCoordinator().coordinate(readingItemAt: folder, options: [], error: &coordinationError) {
      readable in
      let keys: [URLResourceKey] = [.fileSizeKey, .contentModificationDateKey]
      let files =
        (try? fm.contentsOfDirectory(at: readable, includingPropertiesForKeys: keys)) ?? []
      let models = files.filter { isModelFile($0.lastPathComponent) }
      if models.isEmpty { log("No model files in the share folder.") }
      // Mirror deletions: model files no longer in the share folder are removed here too,
      // so clearing the share folder frees the phone. Only when the folder could be listed
      // and still has model files, so an unreachable or empty folder never wipes the models.
      if !models.isEmpty {
        let wanted = Set(models.map(\.lastPathComponent))
        let local = (try? fm.contentsOfDirectory(at: ModelFiles.directory, includingPropertiesForKeys: nil)) ?? []
        for file in local where isModelFile(file.lastPathComponent) && !wanted.contains(file.lastPathComponent) {
          let size = ((try? file.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0) / 1_048_576
          if (try? fm.removeItem(at: file)) != nil {
            log("removed \(file.lastPathComponent) (\(size) MB): no longer in the share folder")
          }
        }
      }
      for file in models.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
        let target = ModelFiles.directory.appendingPathComponent(file.lastPathComponent)
        let source = try? file.resourceValues(forKeys: Set(keys))
        let existing = try? target.resourceValues(forKeys: Set(keys))
        if let source, let existing, source.fileSize == existing.fileSize,
          let s = source.contentModificationDate, let e = existing.contentModificationDate, s <= e
        {
          log("up to date: \(file.lastPathComponent)")
          continue
        }
        let start = Date()
        let partial = target.appendingPathExtension("copying")
        do {
          try? fm.removeItem(at: partial)
          try fm.copyItem(at: file, to: partial)
          try? fm.removeItem(at: target)
          try fm.moveItem(at: partial, to: target)
          log(
            "copied \(file.lastPathComponent): \((source?.fileSize ?? 0) / 1_048_576) MB in "
              + String(format: "%.0f s", Date().timeIntervalSince(start)))
        } catch {
          try? fm.removeItem(at: partial)
          log("FAILED to copy \(file.lastPathComponent): \(error.localizedDescription)")
        }
      }
    }
    if let coordinationError { log("FAILED to read the share folder: \(coordinationError)") }
    // The earlier on-device Q6_K store is superseded; free its space.
    try? fm.removeItem(at: ModelFiles.directory.appendingPathComponent("moss-image.sqlite3"))
    log("")
    log("Done.")
  }
}
