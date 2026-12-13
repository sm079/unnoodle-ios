import Foundation
import Observation
import UIKit

/// A painted mask, in coordinates normalized to the photo (origin top left). A built-in
/// example starts as a rectangle; strokes add to it or erase from it.
struct PaintMask: Equatable {
  struct Stroke: Equatable {
    var points: [CGPoint]
    /// Brush diameter as a fraction of the photo's width.
    var width: CGFloat
    var erase = false
  }
  var rect: CGRect?
  var strokes: [Stroke] = []
  var inverted = false

  var isEmpty: Bool { rect == nil && strokes.allSatisfy(\.erase) && !inverted }

  /// The mask for the pipeline. An untouched rectangle stays exact (as the examples were tuned).
  func region(aspect: CGFloat) -> RegionMask {
    if let rect, strokes.isEmpty, !inverted { return RegionMask(rect: rect) }
    let width = aspect >= 1 ? 512 : max(16, Int(512 * aspect))
    let height = aspect >= 1 ? max(16, Int(512 / aspect)) : 512
    return RegionMask(width: width, height: height, values: render(width: width, height: height))
  }

  /// 255 where marked, 0 elsewhere, row 0 at the top.
  func render(width: Int, height: Int) -> [UInt8] {
    var values = [UInt8](repeating: 0, count: width * height)
    values.withUnsafeMutableBytes { raw in
      guard
        let context = CGContext(
          data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width,
          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
      else { return }
      // Top-left origin, normalized units scaled to pixels.
      context.translateBy(x: 0, y: CGFloat(height))
      context.scaleBy(x: CGFloat(width), y: -CGFloat(height))
      context.setLineCap(.round)
      context.setLineJoin(.round)
      if let rect {
        context.setFillColor(gray: 1, alpha: 1)
        context.fill(rect)
      }
      for stroke in strokes {
        context.setStrokeColor(gray: stroke.erase ? 0 : 1, alpha: 1)
        context.setFillColor(gray: stroke.erase ? 0 : 1, alpha: 1)
        // Brush widths are relative to the photo's width; y is scaled by the height.
        let w = stroke.width
        if stroke.points.count == 1, let p = stroke.points.first {
          let rh = w / 2 * CGFloat(width) / CGFloat(height)
          context.fillEllipse(in: CGRect(x: p.x - w / 2, y: p.y - rh, width: w, height: rh * 2))
          continue
        }
        context.saveGState()
        // Draw in a space where x and y have the same pixel scale, so the line is round.
        let ratio = CGFloat(height) / CGFloat(width)
        context.scaleBy(x: 1, y: 1 / ratio)
        context.setLineWidth(w)
        context.addLines(between: stroke.points.map { CGPoint(x: $0.x, y: $0.y * ratio) })
        context.strokePath()
        context.restoreGState()
      }
    }
    if inverted { values = values.map { 255 - $0 } }
    return values
  }
}

/// A queued run: everything it needs, captured when it was queued.
struct Job: Identifiable {
  let id = UUID()
  let workflow: WorkflowFile
  let prompt: String
  let settings: RunSettings
  let photo: UIImage?
  let region: RegionMask?
  let estimate: Double
  let aspect: CGFloat
  let tags: [String]
  var kind: WorkflowKind { workflow.kind }
}

/// The run in flight, as the library's live card shows it.
struct LiveRun {
  var job: Job
  var started = Date()
  var estimate: Double
  var seed: UInt64
  /// For edits, the photo, shown blurred until the first preview arrives.
  var preview: UIImage?
  /// Output width over height.
  var aspect: CGFloat = 1
  /// The latest cheap preview from the sampler.
  var latest: UIImage?
  var update = RunProgress.Update()
  var cancelling = false
}

/// The home screen's state: the selected workflow and its inputs, the queue, the library
/// and the search over it.
@MainActor
@Observable
final class Studio {
  let history = History()
  let settings = SettingsStore()
  let workflows = WorkflowLibrary()
  let tags = TagStore()
  let downloads = ModelDownloads()
  /// A workflow whose download section Workflows should open unfolded.
  var revealWorkflow: String?

  // MARK: Composer

  var selectedID: String? {
    didSet { UserDefaults.standard.set(selectedID, forKey: "selectedWorkflow") }
  }
  var prompt = "A glossy blue ceramic teapot on a wooden table beside a window, soft morning light."
  var photo: UIImage?
  var mask = PaintMask()

  // MARK: Search

  /// The active filter: all tokens must match.
  var tokens: [TagToken] = []
  var searchText = ""

  // MARK: Runs

  private(set) var run: LiveRun?
  private var progress: RunProgress?
  /// Jobs waiting to run, in order.
  private(set) var queue: [Job] = []
  /// The last run's failure, shown in the library until the next run.
  var failure: String?
  private(set) var lastLog: URL?
  /// Model sync messages.
  var notice: String?
  private var syncing = false
  /// Bumped after a sync, so model checks are redone.
  private(set) var modelsVersion = 0

  init() {
    selectedID = UserDefaults.standard.string(forKey: "selectedWorkflow")
    if workflow == nil { selectedID = workflows.all.first { $0.id == "moss-text-to-image" }?.id ?? workflows.all.first?.id }
    settings.removeLoRAs(workflows.specialLoRAs)
    downloads.onFileReady = { [weak self] in self?.modelsVersion += 1 }
  }

  var workflow: WorkflowFile? { workflows.workflow(selectedID) }
  /// Whether a run is going. Kept apart from `run` (which changes every step), so views
  /// that only need this aren't redrawn on each progress update.
  private(set) var running = false

  /// Model files the selected workflow needs and the phone lacks.
  var missingFiles: [String] {
    _ = modelsVersion
    return workflow?.missingFiles ?? []
  }

  /// The selected workflow's settings with the composer's choices (shape or size, seed).
  var runSettings: RunSettings {
    guard let workflow else { return RunSettings.defaults(for: .moss) }
    return settings.choices(for: workflow).apply(to: workflow.settings)
  }

  /// Pixels the current choices produce, for the estimate.
  var outputPixels: Int {
    let s = runSettings
    guard let workflow, workflow.takesPhoto else { return s.width * s.height }
    guard let photo, photo.size.width > 0 else { return s.size * s.size }
    let d = ImageOps.dimensions(width: Int(photo.size.width), height: Int(photo.size.height), area: Double(s.size * s.size))
    return d.width * d.height
  }

  var estimate: Double {
    history.estimate(kind: workflow?.kind ?? .moss, pixels: outputPixels, steps: runSettings.sampler.steps)
  }

  /// Why the button can't queue now, or nil.
  var blocker: String? {
    guard let workflow else { return "no workflow" }
    if !missingFiles.isEmpty { return "model missing" }
    if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "write a prompt" }
    if workflow.takesPhoto, photo == nil { return "add a photo" }
    if workflow.takesMask, mask.isEmpty { return "mark an area" }
    return nil
  }

  func select(_ wf: WorkflowFile) {
    selectedID = wf.id
    if !wf.takesMask { mask = PaintMask() }
  }

  // MARK: Photos

  func setPhoto(_ image: UIImage?, mask: PaintMask = PaintMask()) {
    photo = image.map(Self.upright)
    self.mask = mask
  }

  /// Workflows that take a photo, for when one is attached to a text-only workflow.
  var photoWorkflows: [WorkflowFile] { workflows.all.filter(\.takesPhoto) }

  /// Redraws a photo with its orientation applied, at scale 1.
  static func upright(_ image: UIImage) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    return UIGraphicsImageRenderer(size: image.size, format: format).image { _ in
      image.draw(in: CGRect(origin: .zero, size: image.size))
    }
  }

  // MARK: Library

  /// The library under the active filter.
  var filtered: [HistoryRecord] { history.records.filter { $0.matches(all: tokens) } }

  var suggestions: [(token: TagToken, count: Int)] {
    Search.suggestions(searchText, records: filtered, excluding: tokens)
  }

  func addToken(_ token: TagToken) {
    if !tokens.contains(token) { tokens.append(token) }
    searchText = ""
  }

  func removeToken(_ token: TagToken) { tokens.removeAll { $0 == token } }

  func saveView() {
    guard !tokens.isEmpty else { return }
    tags.save(view: SavedView(name: tokens.map(\.display).joined(separator: " · "), tokens: tokens))
  }

  // MARK: Queue

  /// Adds a job with a snapshot of the composer; jobs run one after another.
  func enqueue() {
    guard let workflow, blocker == nil else { return }
    failure = nil
    var choices = settings.choices(for: workflow)
    if choices.randomSeed {
      choices.seed = .random(in: 0..<1_000_000)
      settings.setChoices(choices, for: workflow)
    }
    let runSettings = choices.apply(to: workflow.settings)
    let photo = workflow.takesPhoto ? photo : nil
    let aspect: CGFloat =
      workflow.takesPhoto
      ? (photo.map { $0.size.width / max($0.size.height, 1) } ?? 1)
      : CGFloat(runSettings.width) / CGFloat(max(runSettings.height, 1))
    queue.append(
      Job(
        workflow: workflow, prompt: prompt, settings: runSettings, photo: photo,
        region: workflow.takesMask ? mask.region(aspect: aspect) : nil, estimate: estimate, aspect: aspect,
        tags: tags.currentProject.map { ["project:\($0)"] } ?? []))
    startNext()
  }

  /// Removes a waiting job, or stops the running one after its current step.
  func cancel(_ id: UUID) {
    if run?.job.id == id {
      progress?.cancel()
      run?.cancelling = true
    } else {
      queue.removeAll { $0.id == id }
    }
  }

  private func startNext() {
    guard run == nil, !queue.isEmpty else { return }
    let job = queue.removeFirst()
    let progress = RunProgress()
    self.progress = progress
    running = true
    run = LiveRun(job: job, estimate: job.estimate, seed: job.settings.sampler.seed, preview: job.photo, aspect: job.aspect)
    progress.onUpdate = { update in Task { @MainActor [weak self] in self?.run?.update = update } }
    progress.onPreview = { image in
      let ui = UIImage(cgImage: image)
      Task { @MainActor [weak self] in self?.run?.latest = ui }
    }
    UIApplication.shared.isIdleTimerDisabled = true
    let engine = settings.engine
    let source = job.photo?.cgImage

    Task.detached(priority: .userInitiated) {
      let live = ReportStore.LiveReport(kind: "generate")
      live.append(DeviceInfo.summary())
      let log: (String) -> Void = { live.append($0) }
      var outcome: Result<ImageResult, Error>
      RunProgress.current = progress
      engine.apply()
      log("workflow: \(job.workflow.name) (\(job.workflow.id) v\(job.workflow.version ?? 1)), \(job.kind.title)")
      do {
        let result: ImageResult
        if let source, let region = job.region {
          result = try Workflows.run(
            Workflows.Repaint(image: source, region: region, prompt: job.prompt, settings: job.settings), log: log)
        } else if let source {
          result = try Workflows.run(
            Workflows.InstructionEdit(image: source, prompt: job.prompt, region: nil, settings: job.settings), log: log)
        } else {
          result = try Workflows.run(
            Workflows.TextToImage(model: job.workflow.model, prompt: job.prompt, settings: job.settings), log: log)
        }
        outcome = .success(result)
      } catch {
        log(error is RunCancelled ? "cancelled" : "FAILED: \(error)")
        outcome = .failure(error)
      }
      EngineChoices.reset()
      RunProgress.current = nil
      let url = live.finish()
      await MainActor.run { [outcome] in self.finish(outcome, job: job, log: url) }
    }
  }

  private func finish(_ outcome: Result<ImageResult, Error>, job: Job, log: URL?) {
    lastLog = log
    run = nil
    running = false
    progress = nil
    UIApplication.shared.isIdleTimerDisabled = false
    switch outcome {
    case .success(let result):
      history.add(
        HistoryRecord(
          file: result.file.lastPathComponent, date: Date(), prompt: job.prompt, kind: job.kind,
          width: result.image.width, height: result.image.height, seconds: result.seconds, settings: job.settings,
          workflowID: job.workflow.id, workflowName: job.workflow.name, tags: job.tags.isEmpty ? nil : job.tags))
    case .failure(let error):
      if !(error is RunCancelled) { failure = "\(error)" }
    }
    startNext()
  }

  // MARK: Seed

  /// The seed the last run of the selected workflow used.
  var lastSeed: UInt64? {
    history.records.first { $0.workflowID == selectedID }?.settings?.sampler.seed
  }

  // MARK: Result actions

  /// Puts a result's workflow, prompt and seed back in the composer.
  func reuse(_ record: HistoryRecord) {
    prompt = record.prompt
    if let wf = workflows.workflow(record.workflowID) { select(wf) }
    if let workflow, let s = record.settings {
      var c = settings.choices(for: workflow)
      c.seed = s.sampler.seed
      c.randomSeed = false
      if workflow.takesPhoto { c.size = s.size } else {
        c.width = s.width
        c.height = s.height
      }
      settings.setChoices(c, for: workflow)
    }
  }

  /// Opens a result as the photo for a photo workflow.
  func edit(_ record: HistoryRecord, with wf: WorkflowFile? = nil) {
    guard let image = UIImage(contentsOfFile: record.url.path) else { return }
    if let wf { select(wf) } else if workflow?.takesPhoto != true, let first = photoWorkflows.first { select(first) }
    setPhoto(image)
  }

  /// Runs a result's workflow and prompt again with a new seed.
  func variation(_ record: HistoryRecord) {
    reuse(record)
    if let workflow {
      var c = settings.choices(for: workflow)
      c.randomSeed = true
      settings.setChoices(c, for: workflow)
    }
    if workflow?.takesPhoto == true { return }
    enqueue()
  }

  // MARK: Models and workflows

  /// Copies new model and workflow files from the linked share folder, then rechecks.
  func syncModels() {
    guard !syncing, !running else { return }
    syncing = true
    Task.detached(priority: .utility) {
      if ModelSync.hasFolder {
        await MainActor.run { self.notice = "Checking the share folder…" }
        ModelSync.run { line in
          if line.hasPrefix("copied") || line.hasPrefix("FAILED") {
            Task { @MainActor in self.notice = line }
          }
        }
      }
      await MainActor.run {
        self.syncing = false
        self.workflows.load()
        self.modelsVersion += 1
        // Only sync progress is shown; a missing folder is handled by the composer's button.
        self.notice = nil
        if self.workflow == nil { self.selectedID = self.workflows.all.first?.id }
      }
    }
  }
}
