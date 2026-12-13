import Foundation
import Observation

/// What the composer chooses per run, kept per workflow: the output shape or size and the
/// seed. Everything else comes from the workflow file.
struct RunChoices: Codable, Equatable {
  var width: Int?
  var height: Int?
  var size: Int?
  var seed: UInt64 = .random(in: 0..<1_000_000)
  /// Pick a new seed before each run (the one used is written back to `seed`).
  var randomSeed = true
  /// LoRAs added on top of the workflow's own.
  var loras: [LoRA]?

  func apply(to base: RunSettings) -> RunSettings {
    var s = base
    if let width { s.width = width }
    if let height { s.height = height }
    if let size { s.size = size }
    s.sampler.seed = seed
    s.randomSeed = randomSeed
    s.loras = base.loras + (loras ?? [])
    return s
  }
}

/// The composer's choices per workflow and the engine choices, saved between launches.
@Observable
final class SettingsStore {
  private(set) var choices: [String: RunChoices]
  var engine: EngineChoices { didSet { save() } }

  private static let key = "runChoices.v2"

  private struct Saved: Codable {
    var choices: [String: RunChoices]
    var engine: EngineChoices
  }

  init() {
    let saved = UserDefaults.standard.data(forKey: Self.key).flatMap { try? JSONDecoder().decode(Saved.self, from: $0) }
    choices = saved?.choices ?? [:]
    engine = saved?.engine ?? EngineChoices()
  }

  func choices(for wf: WorkflowFile) -> RunChoices { choices[wf.id] ?? RunChoices() }

  /// Drops LoRAs that turned out to be part of a workflow (they're never user choices).
  func removeLoRAs(_ files: Set<String>) {
    var changed = false
    for (id, c) in choices where c.loras?.contains(where: { files.contains($0.file) }) == true {
      choices[id]?.loras = c.loras?.filter { !files.contains($0.file) }
      changed = true
    }
    if changed { save() }
  }

  func setChoices(_ c: RunChoices, for wf: WorkflowFile) {
    choices[wf.id] = c
    save()
  }

  private func save() {
    if let data = try? JSONEncoder().encode(Saved(choices: choices, engine: engine)) {
      UserDefaults.standard.set(data, forKey: Self.key)
    }
  }
}
