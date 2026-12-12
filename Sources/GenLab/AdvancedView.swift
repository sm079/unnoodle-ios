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

/// Every setting of a workflow, plus the engine. Nothing is checked: settings far from the
/// defaults can give poor images or run out of memory.
struct AdvancedView: View {
  @Bindable var store: SettingsStore
  @State var kind: WorkflowKind
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss

  private var settings: Binding<RunSettings> {
    Binding(get: { store[kind] }, set: { store[kind] = $0 })
  }
  private var s: RunSettings { store[kind] }
  private var defaults: RunSettings { .defaults(for: kind) }

  var body: some View {
    VStack(spacing: 8) {
      HStack(spacing: 6) {
        Menu {
          Picker("Workflow", selection: $kind) {
            ForEach(WorkflowKind.allCases) { Text($0.title).tag($0) }
          }
        } label: {
          HeaderPill(symbol: "slider.horizontal.3", label: "Advanced", value: kind.title) {
            Image(systemName: "chevron.up.chevron.down").font(.system(size: 12, weight: .semibold))
              .foregroundStyle(Palette.muted)
          }
        }
        .buttonStyle(.plain)
        Button { dismiss() } label: { SquareIcon(symbol: "checkmark", tint: appearance.accent.solid) }
          .buttonStyle(.plain)
      }
      .padding(.top, 14)

      ScrollView {
        VStack(spacing: 8) {
          sampling
          size
          if kind == .edit || kind == .repaint { reference }
          if kind == .edit { markedArea }
          loras
          engine
          HStack(spacing: 6) {
            Button { store.reset(kind) } label: { ChipLabel(symbol: "arrow.counterclockwise", title: "Reset \(kind.title)") }
            Button { store.engine = EngineChoices() } label: { ChipLabel(symbol: "cpu", title: "Reset engine") }
          }
          .buttonStyle(.plain)
          .padding(.vertical, 6)
          Text("Each workflow keeps its own settings. Nothing here is checked: far from the defaults, images can turn out poorly or the run can run out of memory.")
            .font(.geist(12)).foregroundStyle(Palette.dim).padding(.horizontal, 8).padding(.bottom, 20)
        }
      }
      .scrollIndicators(.hidden)
    }
    .padding(.horizontal, 8)
    .presentationDetents([.large])
  }

  // MARK: Sections

  private var sampling: some View {
    section("dice", "Sampling", "\(s.sampler.sampler.rawValue) · \(s.sampler.scheduler.rawValue)") {
      row("new seed each run") {
        Toggle("", isOn: settings.randomSeed).toggleStyle(AccentToggleStyle(accent: appearance.accent)).labelsHidden()
      }
      row("seed") {
        TextField("seed", value: settings.sampler.seed, format: IntegerFormatStyle<UInt64>().grouping(.never))
          .keyboardType(.numberPad)
          .multilineTextAlignment(.trailing)
          .font(.geistMono(15, .semibold))
          .foregroundStyle(s.randomSeed ? Palette.dim : Palette.fg)
          .disabled(s.randomSeed)
      }
      row("steps", changed: s.sampler.steps != defaults.sampler.steps) {
        StepperChip(value: settings.sampler.steps, range: 1...100, step: 1) { "\($0)" }
      }
      row("schedule", changed: s.sampler.scheduler != defaults.sampler.scheduler) {
        menu(SigmaSchedule.allCases.map { ($0.rawValue, $0) }, selection: settings.sampler.scheduler)
      }
      row("shift", changed: s.sampler.shift != defaults.sampler.shift) {
        StepperChip(value: settings.sampler.shift, range: 0.25...20, step: 0.25) { $0.formatted(.number.precision(.fractionLength(0...2))) }
      }
      row("sampler") {
        menu(Sampler.allCases.map { ($0.rawValue, $0) }, selection: settings.sampler.sampler)
      }
      row("sigmas", divider: false) {
        Text(s.sampler.sigmas.map { String(format: "%.2f", $0) }.joined(separator: " "))
          .font(.geistMono(11)).foregroundStyle(Palette.muted).lineLimit(2).multilineTextAlignment(.trailing)
      }
    }
  }

  @ViewBuilder private var size: some View {
    section("rectangle", "Output", "Size") {
      if kind == .moss || kind == .anima {
        row("width", changed: s.width != defaults.width) {
          StepperChip(value: settings.width, range: 256...2048, step: 16) { "\($0)" }
        }
        row("height", changed: s.height != defaults.height, divider: false) {
          StepperChip(value: settings.height, range: 256...2048, step: 16) { "\($0)" }
        }
      } else {
        row("about (keeps the photo's shape)", changed: s.size != defaults.size, divider: false) {
          StepperChip(value: settings.size, range: 256...2048, step: 64) { "\($0)²" }
        }
      }
    }
  }

  private var reference: some View {
    section("photo", "Reference image", "Longest side") {
      row("pixels", changed: s.referenceMaxSide != defaults.referenceMaxSide, divider: false) {
        StepperChip(value: settings.referenceMaxSide, range: 128...1024, step: 32) { "\($0)" }
      }
    }
  }

  private var markedArea: some View {
    section("paintbrush.pointed", "With a marked area", "Edit") {
      row("edge blend", changed: s.feather != defaults.feather) {
        StepperChip(value: settings.feather, range: 0...128, step: 4) { "\(Int($0))" }
      }
      row("hold the rest while sampling", divider: false) {
        Toggle("", isOn: settings.holdOutsideRegion).toggleStyle(AccentToggleStyle(accent: appearance.accent)).labelsHidden()
      }
    }
  }

  private var loras: some View {
    let files = loraFiles()
    let on = s.loras.count
    return section("square.stack.3d.up", "Stacked", "LoRAs · \(on) on") {
      if !kind.takesLoRAs {
        Text("Anima does not take LoRAs yet.").font(.geist(13)).foregroundStyle(Palette.muted).padding(.vertical, 12)
      } else if files.isEmpty {
        Text("No files in the models folder's loras folder.").font(.geist(13)).foregroundStyle(Palette.muted).padding(.vertical, 12)
      } else {
        ForEach(Array(files.enumerated()), id: \.element) { i, file in loraRow(file, last: i == files.count - 1) }
      }
    }
  }

  private func loraRow(_ file: String, last: Bool) -> some View {
    let index = s.loras.firstIndex { $0.file == file }
    let enabled = Binding(
      get: { index != nil },
      set: { on in
        if on, index == nil { settings.wrappedValue.loras.append(LoRA(file: file)) }
        if !on { settings.wrappedValue.loras.removeAll { $0.file == file } }
      })
    let name = (file as NSString).lastPathComponent
      .replacingOccurrences(of: "moss_", with: "").replacingOccurrences(of: "_lora_f16.ckpt", with: "")
    return VStack(spacing: 10) {
      Toggle(isOn: enabled) {
        Text(name).font(.geist(14, .semibold)).foregroundStyle(index == nil ? Palette.muted : Palette.fg)
      }
      .toggleStyle(AccentToggleStyle(accent: appearance.accent))
      if let index {
        HStack(spacing: 12) {
          Slider(value: settings.loras[index].strength, in: -2...2, step: 0.05)
          Text(String(format: "%.2f", s.loras[index].strength)).font(.geistMono(13, .semibold)).foregroundStyle(Palette.fg)
            .frame(width: 44, alignment: .trailing)
        }
      }
    }
    .padding(.vertical, 11)
    .overlay(alignment: .bottom) { if !last { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  private var engine: some View {
    section("cpu", "All workflows", "Engine") {
      row("DiT weights (MOSS)") {
        menu(
          [("Automatic", ModelFiles.DiTWeights?.none)] + ModelFiles.DiTWeights.allCases.map { ($0.rawValue, Optional($0)) },
          selection: $store.engine.ditWeights)
      }
      row("weight streaming") {
        menu(
          [("Automatic", Int32?.none)] + EngineSettings.StreamMode.allCases.map { ($0.description, Optional($0.rawValue)) },
          selection: $store.engine.streamMode)
      }
      row("Neural Engine hybrid", divider: false) {
        menu(
          [("Automatic (\(EngineSettings.neuralEngineHybridAuto ? "on" : "off"))", Bool?.none), ("On", Optional(true)), ("Off", Optional(false))],
          selection: $store.engine.neuralEngine)
      }
    }
  }

  // MARK: Parts

  private func section<Content: View>(_ symbol: String, _ label: String, _ value: String, @ViewBuilder content: () -> Content) -> some View {
    VStack(spacing: 6) {
      HStack(spacing: 10) {
        IconTile(symbol: symbol, small: true)
        LabelValue(label: label, value: value)
        Spacer()
      }
      .padding(.horizontal, 6)
      .padding(.top, 4)
      VStack(spacing: 0) { content() }
        .padding(.horizontal, 14)
        .panel()
    }
    .shell()
  }

  private func row<Content: View>(_ key: String, changed: Bool = false, divider: Bool = true, @ViewBuilder content: () -> Content) -> some View {
    HStack(spacing: 10) {
      Text(key).font(.geistMono(12.5)).foregroundStyle(Palette.muted)
      if changed {
        Circle().fill(appearance.accent.solid).frame(width: 6, height: 6).shadow(color: appearance.accent.solid, radius: 4)
      }
      Spacer(minLength: 8)
      content()
    }
    .frame(minHeight: 50)
    .overlay(alignment: .bottom) { if divider { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  private func menu<V: Hashable>(_ options: [(String, V)], selection: Binding<V>) -> some View {
    Menu {
      Picker("", selection: selection) {
        ForEach(options.indices, id: \.self) { i in Text(options[i].0).tag(options[i].1) }
      }
    } label: {
      HStack(spacing: 6) {
        Text(options.first { $0.1 == selection.wrappedValue }?.0 ?? "").font(.geist(14, .semibold))
        Image(systemName: "chevron.up.chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Palette.muted)
      }
      .foregroundStyle(Palette.fg)
      .padding(.horizontal, 12)
      .frame(minHeight: 34)
      .background(Palette.chip, in: .rounded(Radius.chip))
    }
  }

  /// LoRA files in the models folder ("loras/<name>"), plus any the settings name.
  private func loraFiles() -> [String] {
    let folder = ModelFiles.directory.appendingPathComponent("loras", isDirectory: true)
    let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
    let present = names.filter { !$0.hasPrefix(".") && !$0.hasSuffix(".copying") && !$0.hasSuffix("-tensordata") }
      .map { "loras/\($0)" }
    return Array(Set(present + s.loras.map(\.file))).sorted()
  }
}
