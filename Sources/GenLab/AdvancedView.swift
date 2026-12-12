import Foundation
import Observation
import SwiftUI

/// Each workflow's settings and the engine choices, saved between launches.
@Observable
final class SettingsStore {
  private(set) var runs: [WorkflowKind: RunSettings]
  var engine: EngineChoices { didSet { save() } }

  private static let key = "advancedSettings.v1"

  private struct Saved: Codable {
    var runs: [WorkflowKind: RunSettings]
    var engine: EngineChoices
  }

  init() {
    let saved = UserDefaults.standard.data(forKey: Self.key).flatMap { try? JSONDecoder().decode(Saved.self, from: $0) }
    runs = saved?.runs ?? [:]
    engine = saved?.engine ?? EngineChoices()
  }

  subscript(kind: WorkflowKind) -> RunSettings {
    get { runs[kind] ?? .defaults(for: kind) }
    set {
      runs[kind] = newValue
      save()
    }
  }

  func reset(_ kind: WorkflowKind) {
    runs[kind] = nil
    save()
  }

  private func save() {
    if let data = try? JSONEncoder().encode(Saved(runs: runs, engine: engine)) {
      UserDefaults.standard.set(data, forKey: Self.key)
    }
  }
}

/// Every setting of a workflow, plus the engine, with plain controls. Nothing is checked:
/// settings far from the defaults can give poor images or run out of memory.
struct AdvancedView: View {
  @Bindable var store: SettingsStore
  @State var kind: WorkflowKind
  @Environment(\.dismiss) private var dismiss

  private var settings: Binding<RunSettings> {
    Binding(get: { store[kind] }, set: { store[kind] = $0 })
  }

  var body: some View {
    NavigationStack {
      Form {
        Section {
          Picker("Workflow", selection: $kind) {
            ForEach(WorkflowKind.allCases) { Text($0.title).tag($0) }
          }
        } footer: {
          Text("Each workflow keeps its own settings. The Generate screen uses the one matching what you run.")
        }
        samplingSection
        sizeSection
        if kind == .edit || kind == .repaint { referenceSection }
        if kind == .edit { regionSection }
        loraSection
        engineSection
        Section {
          Button("Reset \(kind.title) to defaults", role: .destructive) { store.reset(kind) }
          Button("Reset engine to automatic", role: .destructive) { store.engine = EngineChoices() }
        }
      }
      .navigationTitle("Advanced")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
      }
    }
  }

  // MARK: Sections

  private var samplingSection: some View {
    Section("Sampling") {
      Toggle("New seed each run", isOn: settings.randomSeed)
      HStack {
        Text("Seed")
        TextField("Seed", value: settings.sampler.seed, format: IntegerFormatStyle<UInt64>().grouping(.never))
          .keyboardType(.numberPad)
          .multilineTextAlignment(.trailing)
          .disabled(settings.wrappedValue.randomSeed)
      }
      Stepper("Steps: \(settings.wrappedValue.sampler.steps)", value: settings.sampler.steps, in: 1...100)
      Picker("Schedule", selection: settings.sampler.scheduler) {
        ForEach(SigmaSchedule.allCases) { Text($0.rawValue).tag($0) }
      }
      Stepper(
        "Shift: \(settings.wrappedValue.sampler.shift.formatted())", value: settings.sampler.shift,
        in: 0.25...20, step: 0.25)
      Picker("Sampler", selection: settings.sampler.sampler) {
        ForEach(Sampler.allCases) { Text($0.rawValue).tag($0) }
      }
      Text("Sigmas: " + settings.wrappedValue.sampler.sigmas.map { String(format: "%.3f", $0) }.joined(separator: ", "))
        .font(.footnote.monospaced())
        .foregroundStyle(.secondary)
    }
  }

  @ViewBuilder private var sizeSection: some View {
    Section("Size") {
      if kind == .moss || kind == .anima {
        Stepper("Width: \(settings.wrappedValue.width)", value: settings.width, in: 256...2048, step: 16)
        Stepper("Height: \(settings.wrappedValue.height)", value: settings.height, in: 256...2048, step: 16)
      } else {
        Stepper(
          "Output: about \(settings.wrappedValue.size)²", value: settings.size, in: 256...2048, step: 64)
        Text("Keeps the photo's aspect ratio.").font(.footnote).foregroundStyle(.secondary)
      }
    }
  }

  private var referenceSection: some View {
    Section("Reference image") {
      Stepper(
        "Longest side: \(settings.wrappedValue.referenceMaxSide) px", value: settings.referenceMaxSide,
        in: 128...1024, step: 32)
    }
  }

  private var regionSection: some View {
    Section("Marked area") {
      Stepper("Edge blend: \(Int(settings.wrappedValue.feather)) px", value: settings.feather, in: 0...128, step: 4)
      Toggle("Hold the rest while sampling", isOn: settings.holdOutsideRegion)
    }
  }

  @ViewBuilder private var loraSection: some View {
    Section {
      if kind.takesLoRAs {
        let files = loraFiles()
        if files.isEmpty { Text("No files in the models folder's loras folder.").foregroundStyle(.secondary) }
        ForEach(files, id: \.self) { file in loraRow(file) }
      } else {
        Text("Anima does not take LoRAs yet.").foregroundStyle(.secondary)
      }
    } header: {
      Text("LoRAs")
    } footer: {
      if kind.takesLoRAs { Text("Turned-on LoRAs stack in the order they were turned on.") }
    }
  }

  private func loraRow(_ file: String) -> some View {
    let index = settings.wrappedValue.loras.firstIndex { $0.file == file }
    let on = Binding(
      get: { index != nil },
      set: { enabled in
        if enabled, index == nil {
          settings.wrappedValue.loras.append(LoRA(file: file))
        } else if !enabled {
          settings.wrappedValue.loras.removeAll { $0.file == file }
        }
      })
    return VStack(alignment: .leading) {
      Toggle((file as NSString).lastPathComponent, isOn: on)
        .font(.footnote)
      if let index {
        HStack {
          Slider(value: settings.loras[index].strength, in: -2...2, step: 0.05)
          Text(String(format: "%.2f", settings.wrappedValue.loras[index].strength))
            .font(.footnote.monospaced())
            .frame(width: 44, alignment: .trailing)
        }
      }
    }
  }

  private var engineSection: some View {
    Section {
      Picker("DiT weights", selection: $store.engine.ditWeights) {
        Text("Automatic").tag(ModelFiles.DiTWeights?.none)
        ForEach(ModelFiles.DiTWeights.allCases, id: \.self) { Text($0.rawValue).tag(Optional($0)) }
      }
      Picker("Weight streaming", selection: $store.engine.streamMode) {
        Text("Automatic").tag(Int32?.none)
        ForEach(EngineSettings.StreamMode.allCases, id: \.rawValue) { Text($0.description).tag(Optional($0.rawValue)) }
      }
      Picker("Neural Engine hybrid", selection: $store.engine.neuralEngine) {
        Text("Automatic (\(EngineSettings.neuralEngineHybridAuto ? "on" : "off"))").tag(Bool?.none)
        Text("On").tag(Optional(true))
        Text("Off").tag(Optional(false))
      }
    } header: {
      Text("Engine (all workflows)")
    } footer: {
      Text("MOSS only for DiT weights. Automatic streaming uses pread for text encoders and prefetch for the DiT.")
    }
  }

  /// LoRA files in the models folder ("loras/<name>"), plus any the settings name.
  private func loraFiles() -> [String] {
    let folder = ModelFiles.directory.appendingPathComponent("loras", isDirectory: true)
    let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
    let present = names.filter { !$0.hasPrefix(".") && !$0.hasSuffix(".copying") && !$0.hasSuffix("-tensordata") }
      .map { "loras/\($0)" }
    return Array(Set(present + settings.wrappedValue.loras.map(\.file))).sorted()
  }
}
