import Foundation

/// Handles files picked with Import: a MOSS checkpoint is converted into the
/// app's store; a reference file for the check is copied into Documents/Models.
enum ImportFiles {
  /// The app's own Documents folder, shown in Files as On My iPhone › GenLab.
  static var appFolder: URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
  }

  /// .safetensors files placed in the app folder (top level or Inbox).
  static func filesInAppFolder() -> [URL] {
    let folders = [appFolder, appFolder.appendingPathComponent("Inbox")]
    return folders.flatMap {
      (try? FileManager.default.contentsOfDirectory(at: $0, includingPropertiesForKeys: nil)) ?? []
    }
    .filter { $0.pathExtension.lowercased() == "safetensors" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }
  }

  /// A path as the Files app shows it. Inside LiveContainer, Documents is
  /// LiveContainer/Data/Application/<id>/Documents rather than a GenLab folder.
  static func displayPath(_ url: URL) -> String {
    let parts = url.path.split(separator: "/").map(String.init)
    // The outermost Documents appears in Files as On My iPhone › <app>. When the app
    // runs inside LiveContainer, its own Documents is nested inside LiveContainer's.
    guard let first = parts.firstIndex(of: "Documents") else { return url.path }
    let host =
      ModelFiles.liveContainerHostDocuments(of: appFolder) == nil ? "GenLab" : "LiveContainer"
    let inside = parts[(first + 1)...]
    if inside.isEmpty { return "On My iPhone › \(host)" }
    return "On My iPhone › \(host) › " + inside.joined(separator: " › ")
  }

  /// Imports every .safetensors file in the app folder, reference first.
  static func runFromAppFolder(log: @escaping (String) -> Void) {
    let files = filesInAppFolder()
    guard !files.isEmpty else {
      log(DeviceInfo.summary())
      log("")
      log("No .safetensors files in the app folder.")
      log("App folder: \(displayPath(appFolder))")
      log("Copy the model and reference files there with the Files app, then Import again.")
      return
    }
    run(urls: files.sorted { a, _ in a.lastPathComponent.contains("reference") }, log: log)
  }

  static func run(urls: [URL], log: @escaping (String) -> Void) {
    log(DeviceInfo.summary())
    for url in urls {
      log("")
      log("== \(url.lastPathComponent)")
      let scoped = url.startAccessingSecurityScopedResource()
      defer { if scoped { url.stopAccessingSecurityScopedResource() } }
      var coordinationError: NSError?
      NSFileCoordinator().coordinate(readingItemAt: url, options: [], error: &coordinationError) {
        readable in
        do {
          try handle(readable, log: log)
        } catch {
          log("FAILED: \(error)")
        }
      }
      if let coordinationError { log("FAILED to access file: \(coordinationError)") }
    }
    log("")
    log("Done.")
  }

  private static func handle(_ url: URL, log: @escaping (String) -> Void) throws {
    try FileManager.default.createDirectory(
      at: ModelFiles.directory, withIntermediateDirectories: true)
    // Models converted on the PC (tools/convert_moss.py): an s4nnc store plus its
    // -tensordata file. Copied as they are into the models folder.
    let name = url.lastPathComponent
    if name.hasSuffix(".ckpt") || name.hasSuffix(".ckpt-tensordata") {
      let target = ModelFiles.directory.appendingPathComponent(name)
      let start = Date()
      // The earlier on-device Q6_K store is superseded; free its space.
      try? FileManager.default.removeItem(
        at: ModelFiles.directory.appendingPathComponent("moss-image.sqlite3"))
      try? FileManager.default.removeItem(at: target)
      try FileManager.default.copyItem(at: url, to: target)
      let size = (try? FileManager.default.attributesOfItem(atPath: target.path)[.size] as? Int) ?? 0
      log(
        "copied to models folder: \(size / 1_048_576) MB in "
          + String(format: "%.0f s", Date().timeIntervalSince(start)))
      return
    }
    // Check references from tools/<model>_reference.py keep their name (each check looks
    // for its own, e.g. wan22-reference.safetensors).
    if name.hasSuffix("-reference.safetensors") {
      let target = ModelFiles.directory.appendingPathComponent(name)
      try? FileManager.default.removeItem(at: target)
      try FileManager.default.copyItem(at: url, to: target)
      log("saved as check reference \(name)")
      return
    }
    let file = try SafeTensorsFile(url: url)
    log("\(file.entries.count) tensors, metadata \(file.metadata)")
    try FileManager.default.createDirectory(
      at: ModelFiles.directory, withIntermediateDirectories: true)
    if file.entries["input_latents"] != nil {
      try? FileManager.default.removeItem(at: ModelFiles.mossReference)
      try FileManager.default.copyItem(at: url, to: ModelFiles.mossReference)
      log("saved as check reference")
    } else if file.entries["layers.0.proj.qkv.weight"] != nil
      || file.entries["layers.0.proj.q.weight"] != nil
    {
      guard file.entries["layers.0.proj.qkv.weight"] != nil else {
        log("This checkpoint has separate q/k/v projections; only fused qkv is supported so far.")
        return
      }
      let format = MOSSWeightFormat.q8p
      UserDefaults.standard.set(format.rawValue, forKey: "mossFormat")
      log("MOSS-Image transformer; converting to \(format.rawValue)")
      try MOSSImporter(source: file, format: format, log: log).run()
    } else {
      log("Not recognized (expected a MOSS-Image transformer or a check reference).")
    }
  }
}
