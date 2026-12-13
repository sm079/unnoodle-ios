import CryptoKit
import Foundation
import Observation
import UIKit

/// A model file a workflow needs, as its file lists it: where it goes in the models folder,
/// and optionally where to download it from, its size and its SHA-256.
struct ModelFileRef: Codable, Hashable {
  var path: String
  var url: URL?
  var size: Int64?
  var sha256: String?

  /// What the file is, from its folder: "diffusion model", "text encoder", "vae", "lora · name".
  var role: String {
    let folder = (path as NSString).deletingLastPathComponent
    switch folder {
    case "unet": return "diffusion model"
    case "te": return "text encoder"
    case "vae": return "vae"
    case "loras": return "lora · " + ComposerDock.loraName(path)
    default: return (path as NSString).lastPathComponent
    }
  }
}

/// Model files added on the phone (downloaded or picked from a folder), so the share-folder
/// sync, which mirrors deletions, leaves them alone.
enum LocalModels {
  private static var file: URL { ModelFiles.directory.appendingPathComponent(".added-on-phone.json") }

  static var all: Set<String> {
    guard let data = try? Data(contentsOf: file), let list = try? JSONDecoder().decode([String].self, from: data) else { return [] }
    return Set(list)
  }
  static func add(_ path: String) {
    var list = all
    list.insert(path)
    try? FileManager.default.createDirectory(at: ModelFiles.directory, withIntermediateDirectories: true)
    try? JSONEncoder().encode(list.sorted()).write(to: file, options: .atomic)
  }
}

/// Downloads (and folder imports) of the model files workflows need. One file at a time,
/// through a background session, so a download keeps going while the app is in the
/// background; each file is checked against its SHA-256 before it is moved into place.
@MainActor
@Observable
final class ModelDownloads {
  enum FileState: Equatable {
    case waiting
    case downloading(Int64)
    case paused(Int64)
    case copying(Int64)
    case checking
    case done(fromFolder: Bool)
    case failed(String)

    var bytes: Int64 {
      switch self {
      case .downloading(let b), .paused(let b), .copying(let b): b
      default: 0
      }
    }
  }

  /// A workflow's download: the files it lacked when it started, in order.
  struct Job: Codable, Equatable {
    var workflowID: String
    var files: [ModelFileRef]
  }

  private(set) var jobs: [Job] = []
  private(set) var states: [String: FileState] = [:]
  /// Bytes per second, smoothed.
  private(set) var speed: Double = 0
  /// Per workflow: the last folder import's summary.
  private(set) var folderNotes: [String: String] = [:]
  /// Called when a file lands, so the app rechecks what is missing.
  var onFileReady: () -> Void = {}

  @ObservationIgnored private var session: URLSession!
  @ObservationIgnored private let delegate = Delegate()
  @ObservationIgnored private var resumeData: [String: Data] = [:]
  @ObservationIgnored private var lastSample: (time: Date, bytes: Int64)?
  @ObservationIgnored private var lastUIUpdate = Date.distantPast
  /// The system's completion handler when it woke the app for finished background downloads.
  static var backgroundCompletion: (() -> Void)?

  static let sessionID = "dev.unnoodle.app.models"
  private static var jobsFile: URL { ModelFiles.directory.appendingPathComponent(".downloads.json") }
  private static var resumeFolder: URL { ModelFiles.directory.appendingPathComponent(".resume", isDirectory: true) }

  init() {
    let config = URLSessionConfiguration.background(withIdentifier: Self.sessionID)
    config.sessionSendsLaunchEvents = true
    config.isDiscretionary = false
    config.allowsCellularAccess = true
    delegate.owner = self
    session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
    restore()
  }

  // MARK: What the UI reads

  func job(_ workflowID: String) -> Job? { jobs.first { $0.workflowID == workflowID } }

  /// Whether this workflow has a download that isn't finished.
  func isActive(_ workflowID: String) -> Bool {
    guard let job = job(workflowID) else { return false }
    return job.files.contains { if case .done = states[$0.path] { false } else { true } }
  }
  func isPaused(_ workflowID: String) -> Bool {
    guard let job = job(workflowID) else { return false }
    return job.files.contains { if case .paused = states[$0.path] { true } else { false } }
      && !job.files.contains { if case .downloading = states[$0.path] { true } else { false } }
  }

  struct Progress {
    var done: Int64
    var total: Int64
    var filesDone: Int
    var files: Int
    var fraction: Double { total > 0 ? min(1, Double(done) / Double(total)) : 0 }
  }
  func progress(_ workflowID: String) -> Progress? {
    guard let job = job(workflowID) else { return nil }
    var done: Int64 = 0
    var filesDone = 0
    for f in job.files {
      switch states[f.path] {
      case .done, .checking:
        done += f.size ?? 0
        filesDone += 1
      case let s?: done += s.bytes
      case nil: break
      }
    }
    return Progress(done: done, total: job.files.reduce(0) { $0 + ($1.size ?? 0) }, filesDone: filesDone, files: job.files.count)
  }
  /// Seconds left at the current speed.
  func secondsLeft(_ workflowID: String) -> Double? {
    guard let p = progress(workflowID), speed > 1 else { return nil }
    return Double(p.total - p.done) / speed
  }

  static var freeSpace: Int64 {
    try? FileManager.default.createDirectory(at: ModelFiles.directory, withIntermediateDirectories: true)
    let values = try? ModelFiles.directory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
    return values?.volumeAvailableCapacityForImportantUsage ?? 0
  }

  // MARK: Actions

  /// Downloads the files the workflow lacks (those with a download link).
  func start(_ workflowID: String, files: [ModelFileRef]) {
    let wanted = files.filter { $0.url != nil }
    guard !wanted.isEmpty else { return }
    if let i = jobs.firstIndex(where: { $0.workflowID == workflowID }) {
      jobs[i].files = wanted
    } else {
      jobs.append(Job(workflowID: workflowID, files: wanted))
    }
    for f in wanted where !isBusy(states[f.path]) { states[f.path] = .waiting }
    save()
    pump()
  }

  func pause(_ workflowID: String) {
    guard let job = job(workflowID) else { return }
    let paths = Set(job.files.map(\.path))
    session.getAllTasks { tasks in
      for task in tasks where paths.contains(task.taskDescription ?? "") {
        (task as? URLSessionDownloadTask)?.cancel(byProducingResumeData: { _ in })
      }
    }
    for f in job.files {
      switch states[f.path] {
      case .waiting: states[f.path] = .paused(0)
      case .downloading(let b): states[f.path] = .paused(b)
      default: break
      }
    }
  }

  func resume(_ workflowID: String) {
    guard let job = job(workflowID) else { return }
    for f in job.files {
      if case .paused = states[f.path] { states[f.path] = .waiting }
    }
    pump()
  }

  /// Stops and forgets the workflow's download; finished files stay.
  func cancel(_ workflowID: String) {
    guard let job = job(workflowID) else { return }
    let others = Set(jobs.filter { $0.workflowID != workflowID }.flatMap { $0.files.map(\.path) })
    let paths = Set(job.files.map(\.path)).subtracting(others)
    session.getAllTasks { tasks in
      for task in tasks where paths.contains(task.taskDescription ?? "") { task.cancel() }
    }
    for path in paths {
      if case .done = states[path] { continue }
      states[path] = nil
      resumeData[path] = nil
      try? FileManager.default.removeItem(at: Self.resumeFile(path))
    }
    jobs.removeAll { $0.workflowID == workflowID }
    save()
    pump()
  }

  func retry(_ path: String) {
    states[path] = .waiting
    pump()
  }

  /// Copies the files the workflow lacks from a folder the user picked, matched by name
  /// anywhere inside it, and checks them.
  func importFolder(_ folder: URL, workflowID: String, files: [ModelFileRef]) {
    let name = folder.lastPathComponent
    folderNotes[workflowID] = "looking in “\(name)”…"
    Task.detached(priority: .userInitiated) {
      let scoped = folder.startAccessingSecurityScopedResource()
      defer { if scoped { folder.stopAccessingSecurityScopedResource() } }
      // Every file under the folder, by name (the share folder keeps them in unet/, te/…).
      var found: [String: URL] = [:]
      if let walker = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.isRegularFileKey]) {
        for case let url as URL in walker where found[url.lastPathComponent] == nil {
          found[url.lastPathComponent] = url
        }
      }
      let matches = files.compactMap { f in found[(f.path as NSString).lastPathComponent].map { (f, $0) } }
      let started: Bool = await MainActor.run {
        guard !matches.isEmpty else {
          let wanted = files.map { ($0.path as NSString).lastPathComponent }.joined(separator: ", ")
          self.folderNotes[workflowID] = "none of the \(files.count) files are in “\(name)” (looked for \(wanted))"
          return false
        }
        self.folderNotes[workflowID] = "from “\(name)” · \(matches.count) of \(files.count) found · copying"
        for (f, _) in matches { self.states[f.path] = .copying(0) }
        // The job: what the folder had, plus what can still be downloaded.
        let matched = Set(matches.map { $0.0.path })
        let jobFiles = files.filter { matched.contains($0.path) || $0.url != nil }
        if let i = self.jobs.firstIndex(where: { $0.workflowID == workflowID }) {
          self.jobs[i].files = jobFiles
        } else {
          self.jobs.append(Job(workflowID: workflowID, files: jobFiles))
        }
        return true
      }
      guard started else { return }
      var copied = 0
      for (f, source) in matches {
        let result = Self.copy(source, to: f) { bytes in
          Task { @MainActor in self.throttled { self.states[f.path] = .copying(bytes) } }
        }
        await MainActor.run {
          switch result {
          case .success:
            copied += 1
            LocalModels.add(f.path)
            self.states[f.path] = .done(fromFolder: true)
            self.onFileReady()
          case .failure(let error): self.states[f.path] = .failed(error.message)
          }
        }
      }
      await MainActor.run {
        self.folderNotes[workflowID] = "from “\(name)” · \(copied) of \(files.count) added"
        // Files that weren't in the folder stay to be downloaded.
        if let i = self.jobs.firstIndex(where: { $0.workflowID == workflowID }) {
          for f in self.jobs[i].files where self.states[f.path] == nil { self.states[f.path] = .paused(0) }
        }
        self.cleanUp()
      }
    }
  }

  // MARK: Engine

  private func isBusy(_ s: FileState?) -> Bool {
    switch s {
    case .downloading, .copying, .checking, .done: true
    default: false
    }
  }

  /// Starts the next waiting file when nothing is downloading.
  private func pump() {
    if states.values.contains(where: { if case .downloading = $0 { true } else { false } }) { return }
    guard let next = jobs.lazy.flatMap(\.files).first(where: { states[$0.path] == .waiting && $0.url != nil }),
      let url = next.url
    else {
      cleanUp()
      return
    }
    states[next.path] = .downloading(0)
    lastSample = nil
    let task: URLSessionDownloadTask
    if let data = resumeData[next.path] ?? (try? Data(contentsOf: Self.resumeFile(next.path))) {
      task = session.downloadTask(withResumeData: data)
    } else {
      task = session.downloadTask(with: url)
    }
    task.taskDescription = next.path
    task.resume()
  }

  /// Drops finished jobs.
  private func cleanUp() {
    jobs.removeAll { job in job.files.allSatisfy { if case .done = states[$0.path] { true } else { false } } }
    save()
  }

  private func throttled(_ update: () -> Void) {
    let now = Date()
    guard now.timeIntervalSince(lastUIUpdate) > 0.25 else { return }
    lastUIUpdate = now
    update()
  }

  fileprivate func wrote(_ path: String, total: Int64) {
    let now = Date()
    if let last = lastSample, now.timeIntervalSince(last.time) > 1 {
      let rate = Double(total - last.bytes) / now.timeIntervalSince(last.time)
      speed = speed == 0 ? rate : speed * 0.7 + rate * 0.3
      lastSample = (now, total)
    } else if lastSample == nil {
      lastSample = (now, total)
    }
    throttled { states[path] = .downloading(total) }
  }

  /// The download landed in `staged` (already moved out of the session's temporary file).
  fileprivate func finished(_ path: String, staged: URL) {
    guard let ref = jobs.lazy.flatMap(\.files).first(where: { $0.path == path }) else {
      try? FileManager.default.removeItem(at: staged)
      return
    }
    states[path] = .checking
    resumeData[path] = nil
    try? FileManager.default.removeItem(at: Self.resumeFile(path))
    Task.detached(priority: .userInitiated) {
      let result = Self.place(staged, as: ref)
      await MainActor.run {
        switch result {
        case .success:
          LocalModels.add(path)
          self.states[path] = .done(fromFolder: false)
          self.onFileReady()
        case .failure(let error): self.states[path] = .failed(error.message)
        }
        self.pump()
      }
    }
    pump()
  }

  fileprivate func failed(_ path: String, error: Error, resume: Data?) {
    if let resume {
      resumeData[path] = resume
      try? FileManager.default.createDirectory(at: Self.resumeFolder, withIntermediateDirectories: true)
      try? resume.write(to: Self.resumeFile(path))
    }
    // Pausing cancels the task on purpose: keep the paused state.
    if case .paused = states[path] { return }
    if (error as NSError).code == NSURLErrorCancelled, states[path] == nil { return }
    let bytes = states[path]?.bytes ?? 0
    states[path] = .failed(
      (error as NSError).code == NSURLErrorNotConnectedToInternet || (error as NSError).code == NSURLErrorNetworkConnectionLost
        ? "network lost at \(Self.gb(bytes))" : error.localizedDescription)
    pump()
  }

  fileprivate func failed(_ path: String, message: String) {
    states[path] = .failed(message)
    pump()
  }

  /// Picks up after a relaunch: tasks the system kept running, and jobs that were waiting.
  private func restore() {
    if let data = try? Data(contentsOf: Self.jobsFile), let saved = try? JSONDecoder().decode([Job].self, from: data) {
      jobs = saved
      for f in saved.flatMap(\.files) {
        let present = FileManager.default.fileExists(atPath: ModelFiles.directory.appendingPathComponent(f.path).path)
        states[f.path] = present ? .done(fromFolder: false) : .paused(0)
      }
    }
    session.getAllTasks { tasks in
      let running = tasks.compactMap { task -> (String, Int64)? in
        guard let path = task.taskDescription, task.state == .running else { return nil }
        return (path, task.countOfBytesReceived)
      }
      Task { @MainActor in
        for (path, bytes) in running { self.states[path] = .downloading(bytes) }
        self.cleanUp()
      }
    }
  }

  private func save() {
    try? FileManager.default.createDirectory(at: ModelFiles.directory, withIntermediateDirectories: true)
    try? JSONEncoder().encode(jobs).write(to: Self.jobsFile, options: .atomic)
  }

  private static func resumeFile(_ path: String) -> URL {
    resumeFolder.appendingPathComponent(path.replacingOccurrences(of: "/", with: "__") + ".resume")
  }

  nonisolated static func gb(_ bytes: Int64) -> String { String(format: "%.1f GB", Double(bytes) / 1e9) }

  // MARK: Files (off the main thread)

  struct FileError: Error {
    let message: String
  }

  nonisolated private static func staging(_ ref: ModelFileRef) -> URL {
    ModelFiles.directory.appendingPathComponent(ref.path + ".partial")
  }

  /// Checks a staged file and moves it into place.
  nonisolated private static func place(_ staged: URL, as ref: ModelFileRef) -> Result<Void, FileError> {
    let fm = FileManager.default
    if let expected = ref.size,
      let size = (try? staged.resourceValues(forKeys: [.fileSizeKey]))?.fileSize, Int64(size) != expected
    {
      try? fm.removeItem(at: staged)
      return .failure(FileError(message: "wrong size: \(gb(Int64(size))) of \(gb(expected))"))
    }
    if let expected = ref.sha256?.lowercased() {
      guard let digest = sha256(of: staged), digest == expected else {
        try? fm.removeItem(at: staged)
        return .failure(FileError(message: "checksum mismatch"))
      }
    }
    var target = ModelFiles.directory.appendingPathComponent(ref.path)
    do {
      try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
      try? fm.removeItem(at: target)
      try fm.moveItem(at: staged, to: target)
      var values = URLResourceValues()
      values.isExcludedFromBackup = true
      try? target.setResourceValues(values)
      return .success(())
    } catch {
      try? fm.removeItem(at: staged)
      return .failure(FileError(message: error.localizedDescription))
    }
  }

  /// Copies a picked file next to its place in pieces (for progress), then checks and places it.
  nonisolated private static func copy(_ source: URL, to ref: ModelFileRef, progress: @escaping (Int64) -> Void)
    -> Result<Void, FileError>
  {
    // Read through a file coordinator: files from a provider (iCloud Drive, a synced
    // folder) may only be fetched to the phone when read this way.
    var result: Result<Void, FileError> = .failure(FileError(message: "could not read the file"))
    var coordinationError: NSError?
    NSFileCoordinator().coordinate(readingItemAt: source, options: .withoutChanges, error: &coordinationError) { readable in
      result = copyNow(readable, to: ref, progress: progress)
    }
    if let coordinationError { return .failure(FileError(message: "could not read: \(coordinationError.localizedDescription)")) }
    return result
  }

  nonisolated private static func copyNow(_ source: URL, to ref: ModelFileRef, progress: @escaping (Int64) -> Void)
    -> Result<Void, FileError>
  {
    let fm = FileManager.default
    let staged = staging(ref)
    do {
      try fm.createDirectory(at: staged.deletingLastPathComponent(), withIntermediateDirectories: true)
      try? fm.removeItem(at: staged)
      fm.createFile(atPath: staged.path, contents: nil)
      let input = try FileHandle(forReadingFrom: source)
      let output = try FileHandle(forWritingTo: staged)
      defer {
        try? input.close()
        try? output.close()
      }
      var copied: Int64 = 0
      while true {
        let chunk = try autoreleasepool { try input.read(upToCount: 16 << 20) } ?? Data()
        if chunk.isEmpty { break }
        try output.write(contentsOf: chunk)
        copied += Int64(chunk.count)
        progress(copied)
      }
    } catch {
      try? fm.removeItem(at: staged)
      return .failure(FileError(message: "could not copy: \(error.localizedDescription)"))
    }
    return place(staged, as: ref)
  }

  nonisolated private static func sha256(of url: URL) -> String? {
    guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
      let done: Bool = autoreleasepool {
        guard let chunk = try? handle.read(upToCount: 16 << 20), !chunk.isEmpty else { return true }
        hasher.update(data: chunk)
        return false
      }
      if done { break }
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }

  // MARK: Session delegate

  /// URLSession calls this on its own queue; everything is passed on to the main actor.
  final class Delegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    weak var owner: ModelDownloads?

    func urlSession(
      _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
      totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
    ) {
      guard let path = downloadTask.taskDescription else { return }
      Task { @MainActor in self.owner?.wrote(path, total: totalBytesWritten) }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
      guard let path = downloadTask.taskDescription else { return }
      if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
        Task { @MainActor in self.owner?.failed(path, message: "server said \(http.statusCode)") }
        return
      }
      // The temporary file is gone when this returns: move it now.
      let staged = ModelFiles.directory.appendingPathComponent(path + ".partial")
      do {
        try FileManager.default.createDirectory(at: staged.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: staged)
        try FileManager.default.moveItem(at: location, to: staged)
        Task { @MainActor in self.owner?.finished(path, staged: staged) }
      } catch {
        Task { @MainActor in self.owner?.failed(path, message: "could not keep the file: \(error.localizedDescription)") }
      }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
      guard let error, let path = task.taskDescription else { return }
      let resume = (error as NSError).userInfo[NSURLSessionDownloadTaskResumeData] as? Data
      Task { @MainActor in self.owner?.failed(path, error: error, resume: resume) }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
      Task { @MainActor in
        ModelDownloads.backgroundCompletion?()
        ModelDownloads.backgroundCompletion = nil
      }
    }
  }
}

/// Hands iOS's "background downloads finished" wake-up to the downloads.
final class AppDelegate: NSObject, UIApplicationDelegate {
  func application(
    _ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
    completionHandler: @escaping () -> Void
  ) {
    guard identifier == ModelDownloads.sessionID else { return completionHandler() }
    Task { @MainActor in ModelDownloads.backgroundCompletion = completionHandler }
  }
}
