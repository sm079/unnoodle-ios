import Foundation
import Observation

/// A workflow as the app receives it: a JSON file (`<name>.workflow.json`) describing what
/// it is (name, icon, colour, tags, version), what it runs and its settings. The app shows
/// and runs workflows but never edits them; change the file and the app picks it up.
///
///     {
///       "format": 1,
///       "id": "quick-render",
///       "name": "Quick render",
///       "icon": "sparkles",                 // an SF Symbol
///       "color": "#3DDC97",
///       "tags": ["moss", "t2i"],            // the first is the main tag
///       "tagColors": { "moss": "#3DDC97" },
///       "version": 4,
///       "task": "text-to-image",            // text-to-image | edit | repaint
///       "model": "moss",                    // moss | anima
///       "sampling": { "sampler": "euler", "schedule": "snapped", "steps": 4, "shift": 5 },
///       "loras": [ { "file": "loras/moss_image_4step_lora_f16.ckpt", "strength": 1 } ],
///       "output": { "width": 768, "height": 768 },   // or { "size": 768 } for edits
///       "reference": 512,                    // edits: reference image's longest side
///       "feather": 24,
///       "files": [                           // the model files it needs, and where to get them
///         { "path": "unet/moss_image_sft_i8x.ckpt", "url": "https://…", "size": 5413263360, "sha256": "…" }
///       ]
///     }
///
/// Every field after `model` is optional; missing ones take the task's tuned defaults.
struct WorkflowFile: Codable, Identifiable, Hashable {
  struct Sampling: Codable, Hashable {
    var sampler: Sampler?
    var schedule: SigmaSchedule?
    var steps: Int?
    var shift: Double?
  }
  struct Output: Codable, Hashable {
    var width: Int?
    var height: Int?
    var size: Int?
  }
  enum Task: String, Codable, Hashable {
    case textToImage = "text-to-image"
    case edit
    case repaint
  }

  var format = 1
  var id: String
  var name: String
  var icon: String?
  var color: String?
  var tags: [String] = []
  var tagColors: [String: String]?
  var version: Int?
  var task: Task
  var model: ImageModel
  var sampling: Sampling?
  var loras: [LoRA]?
  var output: Output?
  var reference: Int?
  var feather: Double?
  /// Model files with download links; files the workflow needs but doesn't list can only
  /// come from a folder.
  var files: [ModelFileRef]?

  /// Where the file came from; not part of the JSON.
  var source = Source.builtIn
  var modified: Date?
  var url: URL?

  enum Source: String, Hashable {
    /// Shipped with the app.
    case builtIn
    /// Synced from `workflows/` in the share folder.
    case synced
    /// Imported on the phone.
    case imported
  }

  private enum CodingKeys: String, CodingKey {
    case format, id, name, icon, color, tags, tagColors, version, task, model, sampling, loras, output, reference,
      feather, files
  }

  init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    format = try c.decodeIfPresent(Int.self, forKey: .format) ?? 1
    id = try c.decode(String.self, forKey: .id)
    name = try c.decode(String.self, forKey: .name)
    icon = try c.decodeIfPresent(String.self, forKey: .icon)
    color = try c.decodeIfPresent(String.self, forKey: .color)
    tags = try c.decodeIfPresent([String].self, forKey: .tags) ?? []
    tagColors = try c.decodeIfPresent([String: String].self, forKey: .tagColors)
    version = try c.decodeIfPresent(Int.self, forKey: .version)
    task = try c.decode(Task.self, forKey: .task)
    model = try c.decode(ImageModel.self, forKey: .model)
    sampling = try c.decodeIfPresent(Sampling.self, forKey: .sampling)
    loras = try c.decodeIfPresent([LoRA].self, forKey: .loras)
    output = try c.decodeIfPresent(Output.self, forKey: .output)
    reference = try c.decodeIfPresent(Int.self, forKey: .reference)
    feather = try c.decodeIfPresent(Double.self, forKey: .feather)
    files = try c.decodeIfPresent([ModelFileRef].self, forKey: .files)
  }

  /// The engine path this workflow runs.
  var kind: WorkflowKind {
    switch task {
    case .textToImage: model == .anima ? .anima : .moss
    case .edit: .edit
    case .repaint: .repaint
    }
  }

  /// What the composer asks for. Fixed per workflow.
  var takesPhoto: Bool { task != .textToImage }
  var takesMask: Bool { task == .repaint }
  /// LoRAs are added per run; both engines stack them.
  var takesLoRAs: Bool { true }
  var loraFamily: LoRAFamily { model == .anima ? .anima : .moss }

  /// "MOSS (text to image)" as ("MOSS", "text to image"); a name without a task stays whole.
  var nameParts: (title: String, task: String?) {
    guard name.hasSuffix(")"), let open = name.lastIndex(of: "(") else { return (name, nil) }
    let title = name[..<open].trimmingCharacters(in: .whitespaces)
    let task = name[name.index(after: open)..<name.index(before: name.endIndex)]
    return title.isEmpty ? (name, nil) : (title, String(task))
  }

  var mainTag: String? { tags.first }
  var symbol: String { icon ?? (takesMask ? "paintbrush.pointed" : takesPhoto ? "wand.and.stars" : "sparkles") }

  var inputsSummary: String {
    switch task {
    case .textToImage: "prompt · shape · seed"
    case .edit: "photo · prompt · size · seed"
    case .repaint: "photo + mask · prompt · size · seed"
    }
  }

  /// The run settings the file describes, over the task's defaults.
  var settings: RunSettings {
    var s = RunSettings.defaults(for: kind)
    if let sampling {
      if let v = sampling.sampler { s.sampler.sampler = v }
      if let v = sampling.schedule { s.sampler.scheduler = v }
      if let v = sampling.steps { s.sampler.steps = v }
      if let v = sampling.shift { s.sampler.shift = v }
    }
    if let loras { s.loras = loras }
    if let output {
      if let v = output.width { s.width = v }
      if let v = output.height { s.height = v }
      if let v = output.size { s.size = v }
    }
    if let reference { s.referenceMaxSide = reference }
    if let feather { s.feather = feather }
    return s
  }

  /// Model files the workflow needs that are not in the models folder.
  var missingFiles: [String] {
    switch model {
    case .anima:
      return AnimaPipeline.missingFiles()
        + settings.loras.map(\.file).filter { !FileManager.default.fileExists(atPath: AnimaPipeline.path($0).path) }
    case .moss:
      var required = [MOSSPipeline.ditStore, MOSSPipeline.textStore, MOSSPipeline.vaeStore] + settings.loras.map(\.file)
      if takesPhoto { required.append(MOSSPipeline.encoderStore) }
      return Array(Set(required)).sorted().filter { !FileManager.default.fileExists(atPath: MOSSPipeline.path($0).path) }
    }
  }

  var modelName: String { model == .anima ? "Anima Turbo" : "MOSS-Image" }
}

extension ImageModel {
  /// Lower-case names in workflow files.
  init?(fileName: String) {
    switch fileName.lowercased() {
    case "moss": self = .moss
    case "anima": self = .anima
    default: return nil
    }
  }
}

/// Workflows are written with lower-case model names.
extension ImageModel {
  init(from decoder: Decoder) throws {
    let raw = try decoder.singleValueContainer().decode(String.self)
    guard let model = ImageModel(fileName: raw) ?? ImageModel(rawValue: raw) else {
      throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "unknown model \(raw)"))
    }
    self = model
  }
  func encode(to encoder: Encoder) throws {
    var c = encoder.singleValueContainer()
    try c.encode(rawValue.lowercased())
  }
}

/// Every workflow the app can run: built in, synced from the share folder, imported.
@Observable
final class WorkflowLibrary {
  private(set) var all: [WorkflowFile] = []
  /// Files that could not be read, with the reason.
  private(set) var problems: [String] = []

  /// Synced copies, mirrored from `workflows/` in the share folder with the models.
  static var syncedFolder: URL { ModelFiles.directory.appendingPathComponent("workflows", isDirectory: true) }
  /// Files imported on the phone.
  static var importedFolder: URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Workflows", isDirectory: true)
  }
  static func isWorkflowFile(_ name: String) -> Bool { name.hasSuffix(".workflow.json") }

  init() { load() }

  func load() {
    var found: [String: WorkflowFile] = [:]
    var problems: [String] = []
    func read(_ url: URL, _ source: WorkflowFile.Source) {
      do {
        var wf = try JSONDecoder().decode(WorkflowFile.self, from: Data(contentsOf: url))
        wf.source = source
        wf.url = url
        wf.modified = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
        // A synced or imported file with the same id replaces the built-in one.
        found[wf.id] = wf
      } catch {
        problems.append("\(url.lastPathComponent): \(error.localizedDescription)")
      }
    }
    let builtIn = Bundle.module.urls(forResourcesWithExtension: "json", subdirectory: "Workflows") ?? []
    for url in builtIn.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) { read(url, .builtIn) }
    for (folder, source) in [(Self.syncedFolder, WorkflowFile.Source.synced), (Self.importedFolder, .imported)] {
      let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
      for url in files where Self.isWorkflowFile(url.lastPathComponent) { read(url, source) }
    }
    all = found.values.sorted { ($0.modified ?? .distantPast) > ($1.modified ?? .distantPast) }
    self.problems = problems
  }

  func workflow(_ id: String?) -> WorkflowFile? { all.first { $0.id == id } }

  /// The files a workflow still needs, with their download details: from its own file list,
  /// else from another workflow that lists the same file (shared text encoders, VAEs…).
  func missingRefs(_ wf: WorkflowFile) -> [ModelFileRef] {
    wf.missingFiles.map { path in
      wf.files?.first { $0.path == path } ?? all.lazy.compactMap { $0.files?.first { $0.path == path } }.first
        ?? ModelFileRef(path: path)
    }
  }

  /// LoRAs that are part of a workflow or a pipeline (speed, AnyPaint, edit…): never
  /// offered to add, even when no workflow file lists them.
  var specialLoRAs: Set<String> {
    Set(all.flatMap { $0.settings.loras.map(\.file) }).union(MOSSPipeline.builtInLoRAs)
  }

  /// LoRA files that aren't part of any workflow (synced in loras/ or imported), for one
  /// model: the ones a user can add.
  func normalLoRAs(for family: LoRAFamily) -> [String] {
    func list(_ folder: URL, _ prefix: String) -> [String] {
      ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [])
        .filter { $0.hasSuffix(".ckpt") }.map { "\(prefix)/\($0)" }
    }
    let special = specialLoRAs
    return (list(ModelFiles.directory.appendingPathComponent("loras", isDirectory: true), "loras")
      + list(LoRAImport.folder, "imported-loras"))
      .filter { !special.contains($0) && LoRAFamily.of(file: $0) == family }
      .sorted { ComposerDock.loraName($0) < ComposerDock.loraName($1) }
  }

  /// Copies a picked file into the imported folder.
  func importFile(_ url: URL) throws {
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let data = try Data(contentsOf: url)
    let wf = try JSONDecoder().decode(WorkflowFile.self, from: data)
    try FileManager.default.createDirectory(at: Self.importedFolder, withIntermediateDirectories: true)
    try data.write(to: Self.importedFolder.appendingPathComponent("\(wf.id).workflow.json"), options: .atomic)
    load()
  }

  /// Removes an imported workflow. Built-in and synced ones come from elsewhere.
  func remove(_ wf: WorkflowFile) {
    guard wf.source == .imported, let url = wf.url else { return }
    try? FileManager.default.removeItem(at: url)
    load()
  }
}
