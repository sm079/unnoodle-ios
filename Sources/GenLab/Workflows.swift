import CoreGraphics
import Foundation

/// Image models the app can run.
enum ImageModel: String, CaseIterable, Identifiable, Codable {
  case moss = "MOSS"
  case anima = "Anima"
  var id: String { rawValue }

  var defaultSampler: SamplerSettings {
    switch self {
    case .moss: MOSSPipeline.defaultSampler
    case .anima: AnimaPipeline.defaultSampler
    }
  }

  /// LoRAs applied by default for text-to-image.
  var defaultLoRAs: [LoRA] {
    switch self {
    case .moss: [LoRA(file: MOSSPipeline.loraStore)]
    case .anima: []
    }
  }
}

struct ImageResult {
  let image: CGImage
  let file: URL
  let seconds: Double
}

/// The app's workflows, each a chain of model stages and image operations. Every setting
/// is a plain field with the default the workflow was tuned with; nothing is checked
/// beyond what the stages need to run.
enum Workflows {
  struct TextToImage {
    var model: ImageModel
    var prompt: String
    /// Multiples of 16.
    var width: Int
    var height: Int
    var sampler: SamplerSettings
    var loras: [LoRA]

    init(model: ImageModel, prompt: String, width: Int = 768, height: Int = 768) {
      self.model = model
      self.prompt = prompt
      self.width = width
      self.height = height
      sampler = model.defaultSampler
      loras = model.defaultLoRAs
    }
  }

  /// Edits a whole image from an instruction (MOSS + Moss-Image-Edit LoRA). The source is
  /// the reference; the output keeps its aspect ratio at about size x size pixels.
  struct InstructionEdit {
    var image: CGImage
    var prompt: String
    var size = 768
    var sampler = MOSSPipeline.defaultSampler
    var loras = [LoRA(file: MOSSPipeline.loraStore), LoRA(file: MOSSPipeline.editLoRAStore)]
    /// The reference image's longest side, in pixels.
    var referenceMaxSide = 512
    /// When set, the original is pasted back outside this region.
    var region: CGRect?
    /// Soft edge inside the region when pasting back, in pixels.
    var feather = 24.0
    /// Also hold the latents outside the region to the source while sampling. Off: it broke
    /// 4-step edits (at sigma 1 the kept cells are pure noise, so the model lays out a new
    /// scene inside the region that does not line up with its surroundings).
    var holdOutsideRegion = false
  }

  /// Regenerates a region (MOSS + MOSS AnyPaint LoRA). The prompt describes the whole
  /// finished image; the model never sees the region's original pixels.
  struct Repaint {
    var image: CGImage
    var region: RegionMask
    var prompt: String
    var size = 768
    var sampler = MOSSPipeline.defaultSampler
    var loras = [LoRA(file: MOSSPipeline.loraStore), LoRA(file: MOSSPipeline.anyPaintLoRAStore)]
    /// The reference canvas's longest side, in pixels.
    var referenceMaxSide = 384
  }

  // MARK: - Runs

  static func run(_ w: TextToImage, log: @escaping (String) -> Void) throws -> ImageResult {
    EngineSettings.apply()
    let start = Date()
    guard w.width % 16 == 0, w.height % 16 == 0, w.width > 0, w.height > 0 else {
      throw PipelineError("width and height must be multiples of 16, not \(w.width)x\(w.height)")
    }
    log("model: \(w.model.rawValue)")
    log("prompt: \(w.prompt)")
    log("\(w.width)x\(w.height), \(w.sampler.summary)")
    logLoRAs(w.loras, log: log)
    switch w.model {
    case .moss:
      try requireMOSS(loras: w.loras)
      let context = try timed("text encoder", log) { try MOSSPipeline.encode(prompt: w.prompt, log: log) }
      let latents = try timed("sampling", log) {
        try MOSSPipeline.sample(
          context: context, gridHeight: w.height / 16, gridWidth: w.width / 16, settings: w.sampler,
          loras: w.loras, reference: nil, log: log)
      }
      let image = try timed("decode", log) {
        try MOSSPipeline.decode(latents: latents, gridHeight: w.height / 16, gridWidth: w.width / 16)
      }
      return try finish(image, start: start, log: log)
    case .anima:
      let missing = AnimaPipeline.missingFiles()
        + w.loras.map(\.file).filter { !FileManager.default.fileExists(atPath: AnimaPipeline.path($0).path) }
      guard missing.isEmpty else {
        throw PipelineError("model files not in the models folder yet: \(missing.joined(separator: ", "))")
      }
      let h = w.height / 8
      let wl = w.width / 8
      RunProgress.current?.stage("text encoder")
      let t = Date()
      let (qwen, t5) = try AnimaPipeline.tokenize(w.prompt)
      let hidden = try autoreleasepool { try AnimaPipeline.encodeText(qwen) }
      let context = try autoreleasepool { try AnimaPipeline.adapt(hidden, t5: t5) }
      log("text: \(qwen.count) Qwen + \(t5.count) T5 tokens, " + String(format: "%.1f s", Date().timeIntervalSince(t)))
      let latent = try timed("sampling", log) {
        try AnimaPipeline.sample(context: context, height: h, width: wl, settings: w.sampler, loras: w.loras, log: log)
      }
      let image = try timed("decode", log) {
        let plane = h * wl
        let raw = latent.enumerated().map { i, v in
          let c = i / plane
          return v * AnimaConfig.latentStd[c] + AnimaConfig.latentMean[c]
        }
        let pixels = try AnimaPipeline.decode(raw: raw, height: h, width: wl)
        return try ImageOps.rgbImage(pixels, width: w.width, height: w.height)
      }
      return try finish(image, start: start, log: log)
    }
  }

  static func run(_ w: InstructionEdit, log: @escaping (String) -> Void) throws -> ImageResult {
    EngineSettings.apply()
    let start = Date()
    try requireMOSS(loras: w.loras, extra: [MOSSPipeline.encoderStore])
    let image = w.image
    let reference = ImageOps.fitting(width: image.width, height: image.height, maxSide: w.referenceMaxSide)
    let output = ImageOps.dimensions(width: image.width, height: image.height, area: Double(w.size * w.size))
    log("edit: \(w.prompt)")
    log(
      "input \(image.width)x\(image.height), reference \(reference.width)x\(reference.height), "
        + "output \(output.width)x\(output.height), \(w.sampler.summary)")
    logLoRAs(w.loras, log: log)
    let context = try timed("text encoder", log) { try MOSSPipeline.encode(prompt: w.prompt, log: log) }
    let encoded = try timed("image encoder", log) {
      try MOSSPipeline.encodeImage(image, width: reference.width, height: reference.height)
    }
    let gridHeight = output.height / 16
    let gridWidth = output.width / 16
    var keep: MOSSPipeline.Keep?
    if let region = w.region, w.holdOutsideRegion {
      let t = Date()
      let source = try autoreleasepool {
        try MOSSPipeline.encodeImage(image, width: output.width, height: output.height)
      }
      let mask = ImageOps.keepMask(region: region, gridHeight: gridHeight, gridWidth: gridWidth)
      keep = MOSSPipeline.Keep(latents: Parity.floats(source.latents), mask: mask)
      log(
        String(
          format: "region %.2f,%.2f to %.2f,%.2f: %d of %d cells regenerated, source encoded in %.1f s",
          region.minX, region.minY, region.maxX, region.maxY, mask.filter { !$0 }.count, mask.count,
          Date().timeIntervalSince(t)))
    }
    let latents = try timed("sampling", log) {
      try MOSSPipeline.sample(
        context: context, gridHeight: gridHeight, gridWidth: gridWidth, settings: w.sampler,
        loras: w.loras, reference: encoded, keep: keep, log: log)
    }
    var result = try timed("decode", log) {
      try MOSSPipeline.decode(latents: latents, gridHeight: gridHeight, gridWidth: gridWidth)
    }
    if let region = w.region {
      result = try ImageOps.composite(result, over: image, region: region, feather: w.feather)
      log("region \(region.minX),\(region.minY) to \(region.maxX),\(region.maxY): edited image kept inside, original pasted outside")
    }
    return try finish(result, start: start, log: log)
  }

  static func run(_ w: Repaint, log: @escaping (String) -> Void) throws -> ImageResult {
    EngineSettings.apply()
    let start = Date()
    try requireMOSS(loras: w.loras, extra: [MOSSPipeline.encoderStore])
    let image = w.image
    let region = w.region
    let output = ImageOps.dimensions(width: image.width, height: image.height, area: Double(w.size * w.size))
    let gridHeight = output.height / 16
    let gridWidth = output.width / 16
    let canvas = try ImageOps.repaintCanvas(image, mask: region, width: output.width, height: output.height)
    // As the AnyPaint node: scaled, rounded, then floored to multiples of 16.
    let scale = min(1, Double(w.referenceMaxSide) / Double(max(output.width, output.height)))
    let referenceWidth = max(16, Int((Double(output.width) * scale).rounded()) / 16 * 16)
    let referenceHeight = max(16, Int((Double(output.height) * scale).rounded()) / 16 * 16)
    log("paint: \(w.prompt)")
    log(
      "input \(image.width)x\(image.height), output \(output.width)x\(output.height), reference \(referenceWidth)x\(referenceHeight), "
        + region.summary + ", "
        + w.sampler.summary)
    logLoRAs(w.loras, log: log)
    let context = try timed("text encoder", log) { try MOSSPipeline.encode(prompt: w.prompt, log: log) }
    try RunProgress.current?.checkCancelled()
    RunProgress.current?.stage("image encoder")
    let t = Date()
    let sourceLatents = try autoreleasepool {
      try MOSSPipeline.encodeImage(canvas.source, width: output.width, height: output.height)
    }
    let reference = try autoreleasepool {
      try MOSSPipeline.encodeImage(canvas.condition, width: referenceWidth, height: referenceHeight)
    }
    let mask = ImageOps.keepMask(mask: region, gridHeight: gridHeight, gridWidth: gridWidth)
    log(
      String(format: "image encoder: %.1f s, ", Date().timeIntervalSince(t))
        + "\(mask.filter { !$0 }.count) of \(mask.count) cells regenerated")
    let latents = try timed("sampling", log) {
      try MOSSPipeline.sample(
        context: context, gridHeight: gridHeight, gridWidth: gridWidth, settings: w.sampler,
        loras: w.loras, reference: reference,
        keep: MOSSPipeline.Keep(latents: Parity.floats(sourceLatents.latents), mask: mask),
        anyPaintLayout: true, log: log)
    }
    let result = try timed("decode", log) {
      try MOSSPipeline.decode(latents: latents, gridHeight: gridHeight, gridWidth: gridWidth)
    }
    return try finish(result, start: start, log: log)
  }

  // MARK: - Helpers

  private static func requireMOSS(loras: [LoRA], extra: [String] = []) throws {
    let required = [MOSSPipeline.ditStore, MOSSPipeline.textStore, MOSSPipeline.vaeStore] + extra + loras.map(\.file)
    let missing = required.filter { !FileManager.default.fileExists(atPath: MOSSPipeline.path($0).path) }
    guard missing.isEmpty else {
      throw PipelineError("model files not in the models folder yet: \(missing.joined(separator: ", "))")
    }
  }

  private static func logLoRAs(_ loras: [LoRA], log: (String) -> Void) {
    guard !loras.isEmpty else { return }
    log("LoRAs: " + loras.map { "\($0.file) x\($0.strength.formatted())" }.joined(separator: ", "))
  }

  /// Runs a stage in its own autorelease pool and logs how long it took.
  private static func timed<T>(_ label: String, _ log: (String) -> Void, _ body: () throws -> T) throws -> T {
    try RunProgress.current?.checkCancelled()
    RunProgress.current?.stage(label)
    let t = Date()
    let value = try autoreleasepool { try body() }
    log(String(format: "\(label): %.1f s", Date().timeIntervalSince(t)))
    return value
  }

  private static func finish(_ image: CGImage, start: Date, log: (String) -> Void) throws -> ImageResult {
    let file = try ImageOps.save(image)
    let seconds = Date().timeIntervalSince(start)
    log(String(format: "total: %.1f s, footprint %d MB", seconds, DeviceInfo.footprintMB()))
    return ImageResult(image: image, file: file, seconds: seconds)
  }
}

// MARK: - Settings the user can change

/// The workflows the Generate screen can run; each keeps its own settings.
enum WorkflowKind: String, CaseIterable, Codable, Identifiable {
  case moss, anima, edit, repaint
  var id: String { rawValue }

  var title: String {
    switch self {
    case .moss: "MOSS text-to-image"
    case .anima: "Anima text-to-image"
    case .edit: "Instruction edit"
    case .repaint: "Regional repaint"
    }
  }

  var takesLoRAs: Bool { self != .anima }
}

/// Every setting of one workflow, as the Advanced sheet edits it. Fields a workflow does
/// not use are ignored by it.
struct RunSettings: Codable, Equatable {
  var sampler: SamplerSettings
  /// Pick a new seed before each run (the seed used is written back to `sampler.seed`).
  var randomSeed = true
  var loras: [LoRA]
  /// Text-to-image output, multiples of 16.
  var width = 768
  var height = 768
  /// Edits: output of about size x size pixels in the photo's aspect ratio.
  var size = 768
  /// Edits: the reference image's longest side, in pixels.
  var referenceMaxSide = 512
  /// Instruction edit with a region: soft edge when pasting the original back, in pixels.
  var feather = 24.0
  /// Instruction edit with a region: hold the latents outside it while sampling.
  var holdOutsideRegion = false

  static func defaults(for kind: WorkflowKind) -> RunSettings {
    switch kind {
    case .moss, .anima:
      let model: ImageModel = kind == .moss ? .moss : .anima
      return RunSettings(sampler: model.defaultSampler, loras: model.defaultLoRAs)
    case .edit:
      let w = Workflows.InstructionEdit(image: placeholder, prompt: "")
      return RunSettings(
        sampler: w.sampler, loras: w.loras, referenceMaxSide: w.referenceMaxSide, feather: w.feather,
        holdOutsideRegion: w.holdOutsideRegion)
    case .repaint:
      let w = Workflows.Repaint(image: placeholder, region: RegionMask(rect: .zero), prompt: "")
      return RunSettings(sampler: w.sampler, loras: w.loras, referenceMaxSide: w.referenceMaxSide)
    }
  }

  /// A 1x1 image, only to read a workflow's defaults.
  private static let placeholder = try! ImageOps.makeImage([0, 0, 0, 255], width: 1, height: 1)
}

/// Engine choices; nil keeps the automatic choice.
struct EngineChoices: Codable, Equatable {
  var ditWeights: ModelFiles.DiTWeights?
  var streamMode: Int32?
  var neuralEngine: Bool?

  /// Applies the choices for a run; `reset` restores the automatic ones afterwards, so
  /// diagnostics keep their own.
  func apply() {
    ModelFiles.ditWeightsOverride = ditWeights
    EngineSettings.streamOverride = streamMode.flatMap(EngineSettings.StreamMode.init(rawValue:))
    EngineSettings.neuralEngineOverride = neuralEngine
    EngineSettings.apply()
  }

  static func reset() {
    ModelFiles.ditWeightsOverride = nil
    EngineSettings.streamOverride = nil
    EngineSettings.neuralEngineOverride = nil
    EngineSettings.apply()
  }
}

extension Workflows.TextToImage {
  init(model: ImageModel, prompt: String, settings s: RunSettings) {
    self.init(model: model, prompt: prompt, width: s.width, height: s.height)
    sampler = s.sampler
    loras = s.loras
  }
}

extension Workflows.InstructionEdit {
  init(image: CGImage, prompt: String, region: CGRect?, settings s: RunSettings) {
    self.init(image: image, prompt: prompt, size: s.size, sampler: s.sampler, loras: s.loras)
    referenceMaxSide = s.referenceMaxSide
    self.region = region
    feather = s.feather
    holdOutsideRegion = s.holdOutsideRegion
  }
}

extension Workflows.Repaint {
  init(image: CGImage, region: RegionMask, prompt: String, settings s: RunSettings) {
    self.init(image: image, region: region, prompt: prompt, size: s.size, sampler: s.sampler, loras: s.loras)
    referenceMaxSide = s.referenceMaxSide
  }
}
