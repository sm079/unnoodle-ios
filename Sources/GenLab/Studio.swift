import Foundation
import Observation
import UIKit

/// What the composer runs.
enum Mode: String, CaseIterable, Identifiable {
  /// Text to image.
  case create
  /// Instruction edit of a whole photo.
  case edit
  /// Regenerate a marked area of a photo.
  case paint
  var id: String { rawValue }

  var title: String {
    switch self {
    case .create: "Create"
    case .edit: "Edit"
    case .paint: "Paint"
    }
  }
  var symbol: String {
    switch self {
    case .create: "sparkles"
    case .edit: "wand.and.stars"
    case .paint: "paintbrush.pointed"
    }
  }
  var action: String {
    switch self {
    case .create: "GENERATE"
    case .edit: "EDIT"
    case .paint: "PAINT"
    }
  }
}

/// Which results the library shows.
enum LibraryFilter: String, CaseIterable, Identifiable {
  case all, moss, anima, edits
  var id: String { rawValue }
  var title: String {
    switch self {
    case .all: "All"
    case .moss: "MOSS"
    case .anima: "Anima"
    case .edits: "Edits and paints"
    }
  }
  func includes(_ record: HistoryRecord) -> Bool {
    switch self {
    case .all: true
    case .moss: record.kind == .moss
    case .anima: record.kind == .anima
    case .edits: record.kind == .edit || record.kind == .repaint
    }
  }
}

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
  let mode: Mode
  let kind: WorkflowKind
  let model: ImageModel
  let prompt: String
  let settings: RunSettings
  let photo: UIImage?
  let region: RegionMask?
  let estimate: Double
  let aspect: CGFloat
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

/// The home screen's state: the composer, the run in flight and the library.
@MainActor
@Observable
final class Studio {
  let history = History()
  let settings = SettingsStore()

  var prompt = EditExample.all.first?.regionPrompt
    ?? "A glossy blue ceramic teapot on a wooden table beside a window, soft morning light."
  var mode = Mode.create
  var model = ImageModel.moss
  var photo: UIImage?
  var mask = PaintMask()
  var filter = LibraryFilter.all

  private(set) var run: LiveRun?
  private var progress: RunProgress?
  /// The last run's failure, shown in the library until the next run.
  var failure: String?
  private(set) var lastLog: URL?
  /// Model sync and missing-file messages.
  var notice: String?
  private var syncing = false
  /// Required model files not on the phone, per model.
  private(set) var missingMOSS = MOSSPipeline.missingFiles()
  private(set) var missingAnima = AnimaPipeline.missingFiles()

  var kind: WorkflowKind {
    switch mode {
    case .create: model == .moss ? .moss : .anima
    case .edit: .edit
    case .paint: .repaint
    }
  }

  var running: Bool { run != nil }

  /// Pixels the current settings produce, for the estimate.
  var outputPixels: Int {
    let s = settings[kind]
    switch mode {
    case .create: return s.width * s.height
    case .edit, .paint:
      guard let photo, photo.size.width > 0 else { return s.size * s.size }
      let d = ImageOps.dimensions(
        width: Int(photo.size.width), height: Int(photo.size.height), area: Double(s.size * s.size))
      return d.width * d.height
    }
  }

  var estimate: Double {
    history.estimate(kind: kind, pixels: outputPixels, steps: settings[kind].sampler.steps)
  }

  /// Why the button can't run now, or nil.
  var blocker: String? {
    if kind == .anima ? !missingAnima.isEmpty : !missingMOSS.isEmpty { return "model files missing" }
    if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "write a prompt" }
    if mode != .create, photo == nil { return "add a photo" }
    if mode == .paint, mask.isEmpty { return "mark an area" }
    return nil
  }

  // MARK: Photos

  func setPhoto(_ image: UIImage?, mask: PaintMask = PaintMask()) {
    photo = image.map(Self.upright)
    self.mask = mask
    if photo != nil, mode == .create { mode = .edit }
  }

  func useExample(_ example: EditExample) {
    setPhoto(example.image, mask: PaintMask(rect: example.region))
    prompt = mode == .paint ? example.regionPrompt : example.instruction
  }

  /// Redraws a photo with its orientation applied, at scale 1.
  static func upright(_ image: UIImage) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    return UIGraphicsImageRenderer(size: image.size, format: format).image { _ in
      image.draw(in: CGRect(origin: .zero, size: image.size))
    }
  }

  // MARK: Queue

  /// Adds a job with a snapshot of the composer (prompt, settings, photo, mask); jobs run
  /// one after another.
  func enqueue() {
    guard blocker == nil else { return }
    failure = nil
    var runSettings = settings[kind]
    if runSettings.randomSeed {
      runSettings.sampler.seed = .random(in: 0..<1_000_000)
      settings[kind] = runSettings
    }
    let photo = mode == .create ? nil : photo
    let aspect: CGFloat =
      mode == .create
      ? CGFloat(runSettings.width) / CGFloat(max(runSettings.height, 1))
      : (photo.map { $0.size.width / max($0.size.height, 1) } ?? 1)
    queue.append(
      Job(
        mode: mode, kind: kind, model: model, prompt: prompt, settings: runSettings, photo: photo,
        region: mode == .paint ? mask.region(aspect: aspect) : nil, estimate: estimate, aspect: aspect))
    startNext()
  }

  /// Jobs waiting to run, in order.
  private(set) var queue: [Job] = []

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
      log("workflow: \(job.kind.title)")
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
            Workflows.TextToImage(model: job.model, prompt: job.prompt, settings: job.settings), log: log)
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
    progress = nil
    UIApplication.shared.isIdleTimerDisabled = false
    switch outcome {
    case .success(let result):
      history.add(
        HistoryRecord(
          file: result.file.lastPathComponent, date: Date(), prompt: job.prompt, kind: job.kind,
          width: result.image.width, height: result.image.height, seconds: result.seconds, settings: job.settings))
    case .failure(let error):
      if !(error is RunCancelled) { failure = "\(error)" }
    }
    startNext()
  }

  // MARK: Seed

  /// The seed the last run of this workflow used.
  var lastSeed: UInt64? {
    history.records.first { $0.kind == kind }?.settings?.sampler.seed
  }

  // MARK: Result actions

  /// Fills the composer with a result's prompt and settings.
  func reuse(_ record: HistoryRecord) {
    prompt = record.prompt
    guard let kind = record.kind else { return }
    switch kind {
    case .moss, .anima:
      mode = .create
      model = record.model
    case .edit: mode = .edit
    case .repaint: mode = .paint
    }
    if var s = record.settings {
      s.randomSeed = false
      settings[kind] = s
    }
  }

  /// Opens a result as the photo to edit.
  func edit(_ record: HistoryRecord) {
    guard let image = UIImage(contentsOfFile: record.url.path) else { return }
    if mode == .create { mode = .edit }
    setPhoto(image)
  }

  /// Runs a result's settings again with a new seed.
  func variation(_ record: HistoryRecord) {
    reuse(record)
    if let kind = record.kind { settings[kind].randomSeed = true }
    if record.kind == .edit || record.kind == .repaint { return }
    enqueue()
  }

  // MARK: Models

  /// Copies new model files from the linked share folder, then reports what is missing.
  func syncModels() {
    guard !syncing, !running else { return }
    syncing = true
    Task.detached(priority: .utility) {
      if ModelSync.hasFolder {
        await MainActor.run { self.notice = "Checking the share folder for model files…" }
        ModelSync.run { line in
          if line.hasPrefix("copied") || line.hasPrefix("FAILED") {
            Task { @MainActor in self.notice = line }
          }
        }
      }
      let missing = MOSSPipeline.missingFiles()
      let missingAnima = AnimaPipeline.missingFiles()
      await MainActor.run {
        self.syncing = false
        self.missingMOSS = missing
        self.missingAnima = missingAnima
        if !missing.isEmpty {
          self.notice =
            ModelSync.hasFolder
            ? "Missing: \(missing.joined(separator: ", ")). Tap to sync again."
            : "No models yet. Tap to link the share folder."
        } else {
          self.notice = nil
        }
      }
    }
  }
}
