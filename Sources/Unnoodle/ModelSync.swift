import Foundation

/// Keeps the models folder in step with a folder the user picked once (the PC-to-phone
/// share folder). The permission to read it is kept as a security-scoped bookmark next
/// to the models, so it survives app updates. On launch, model files that are new or
/// changed in the share folder are copied in; unchanged ones are skipped.
enum ModelSync {
  /// Component folders of the share folder (and of the models folder on the phone).
  static let folders = ["unet", "te", "vae", "loras", "workflows"]

  /// Files copied from the share folder: converted models and check references.
  static func isModelFile(_ name: String) -> Bool {
    name.hasSuffix(".ckpt") || name.hasSuffix(".ckpt-tensordata") || name.hasSuffix(".bin")
      || (name.hasSuffix(".json") && name.contains("tokenizer"))
      || name.hasSuffix("-reference.safetensors") || WorkflowLibrary.isWorkflowFile(name)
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
      // Model files at the top level and in the component folders, as paths relative to
      // the share folder ("unet/moss_image_sft_i8x.ckpt"), mirrored under the models folder.
      func listing(_ root: URL) -> [String: URL] {
        var out: [String: URL] = [:]
        for folder in [""] + folders {
          let directory = folder.isEmpty ? root : root.appendingPathComponent(folder, isDirectory: true)
          for file in (try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys)) ?? []
          where isModelFile(file.lastPathComponent) {
            out[folder.isEmpty ? file.lastPathComponent : folder + "/" + file.lastPathComponent] = file
          }
        }
        return out
      }
      let models = listing(readable)
      if models.isEmpty { log("No model files in the share folder.") }
      // Mirror deletions: model files no longer in the share folder are removed here too,
      // so clearing the share folder frees the phone. Only when the folder could be listed
      // and still has model files, so an unreachable or empty folder never wipes the models.
      // Files downloaded or picked from a folder on the phone are not the share folder's.
      let addedOnPhone = LocalModels.all
      if !models.isEmpty {
        for (relative, file) in listing(ModelFiles.directory) where models[relative] == nil && !addedOnPhone.contains(relative) {
          let size = ((try? file.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0) / 1_048_576
          if (try? fm.removeItem(at: file)) != nil {
            log("removed \(relative) (\(size) MB): no longer in the share folder")
          }
        }
      }
      for (relative, file) in models.sorted(by: { $0.key < $1.key }) {
        let target = ModelFiles.directory.appendingPathComponent(relative)
        try? fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        let source = try? file.resourceValues(forKeys: Set(keys))
        let existing = try? target.resourceValues(forKeys: Set(keys))
        if let source, let existing, source.fileSize == existing.fileSize,
          let s = source.contentModificationDate, let e = existing.contentModificationDate, s <= e
        {
          log("up to date: \(relative)")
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
            "copied \(relative): \((source?.fileSize ?? 0) / 1_048_576) MB in "
              + String(format: "%.0f s", Date().timeIntervalSince(start)))
        } catch {
          try? fm.removeItem(at: partial)
          log("FAILED to copy \(relative): \(error.localizedDescription)")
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
