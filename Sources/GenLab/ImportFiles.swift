import Foundation

/// Handles files picked with Import: a MOSS checkpoint is converted into the
/// app's store; a reference file for the check is copied into Documents/Models.
enum ImportFiles {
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
      let format = MOSSWeightFormat.q6kH256
      UserDefaults.standard.set(format.rawValue, forKey: "mossFormat")
      log("MOSS-Image transformer; converting to \(format.rawValue)")
      try MOSSImporter(source: file, format: format, log: log).run()
    } else {
      log("Not recognized (expected a MOSS-Image transformer or a check reference).")
    }
  }
}
