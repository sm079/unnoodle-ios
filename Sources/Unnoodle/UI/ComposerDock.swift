import PhotosUI
import SwiftUI

/// The composer docked at the bottom. What it asks for comes from the selected workflow:
/// a photo (and mask) slot for photo workflows, the prompt, shape or size, seed. The
/// workflow chip opens the workflows page; the button queues, or asks for the models
/// folder when the workflow's model is missing.
struct ComposerDock: View {
  @Bindable var studio: Studio
  var showWorkflows: () -> Void
  var linkFolder: () -> Void
  /// Swipes the composer away to show only the gallery.
  var hide: () -> Void = {}
  @Environment(Appearance.self) private var appearance
  @State private var photoItem: PhotosPickerItem?
  @State private var sheet: DockSheet?
  @State private var showingMask = false
  @FocusState private var focused: Bool

  enum DockSheet: String, Identifiable {
    case shape, seed, loras
    var id: String { rawValue }
  }

  var body: some View {
    VStack(spacing: 6) {
      // A grabber: swipe down to hide the composer.
      Capsule().fill(Palette.chipHi).frame(width: 36, height: 4).padding(.top, 1).padding(.bottom, -2)
      composer
      HStack(spacing: 6) {
        Button(action: showWorkflows) { WorkflowChip(workflow: studio.workflow, missing: !studio.missingFiles.isEmpty) }
          .buttonStyle(.plain)
          .frame(width: 176)
          .padding(.bottom, 4)  // level with the button's face, above its raised edge
        actionButton
      }
      .frame(height: 62)
    }
    .shell()
    .gesture(
      DragGesture(minimumDistance: 20).onEnded { value in
        if value.translation.height > 50, abs(value.translation.width) < value.translation.height {
          focused = false
          hide()
        }
      }
    )
    .onChange(of: photoItem) { _, item in load(item) }
    .sheet(item: $sheet) { sheet in
      Group {
        switch sheet {
        case .shape: ShapeSheet(studio: studio)
        case .seed: SeedSheet(studio: studio)
        case .loras: LoRASheet(studio: studio)
        }
      }
      .presentationBackground(Palette.shell)
      .presentationCornerRadius(30)
      .preferredColorScheme(.dark)
      .environment(appearance)
    }
    .fullScreenCover(isPresented: $showingMask) {
      if let photo = studio.photo {
        MaskEditor(photo: photo, mask: $studio.mask).environment(appearance)
      }
    }
  }

  // MARK: Prompt and chips

  private var composer: some View {
    VStack(alignment: .leading, spacing: 12) {
      TextField(placeholder, text: $studio.prompt, axis: .vertical)
        .font(.geist(16))
        .foregroundStyle(Palette.fg)
        .tint(appearance.accent.solid)
        .lineLimit(1...5)
        .focused($focused)
        .padding(.horizontal, 4)
        .frame(minHeight: 44, alignment: .topLeading)
      // One line of input groups that scrolls sideways, fading at the right edge.
      // Runs to the text box's edges (past its padding) and fades softly at both ends, so
      // scrolled chips never end on a hard cut.
      HStack(spacing: 6) {
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 6) { chips }
        }
        .fadingRow(inset: 10)
        // While typing, the row ends with a chip that puts the keyboard away (nothing is
        // added above the keyboard).
        if focused {
          Button { focused = false } label: { ChipLabel(symbol: "keyboard.chevron.compact.down") }
            .buttonStyle(.plain)
            .transition(.opacity.combined(with: .scale(scale: 0.8)))
        }
      }
      .animation(.easeOut(duration: 0.15), value: focused)
    }
    .padding(.horizontal, 10)
    .padding(.top, 12)
    .padding(.bottom, 10)
    .panel(outline: focused ? appearance.accent.line : Palette.line)
    .background(
      RoundedRectangle(cornerRadius: Radius.panel + 4, style: .continuous)
        .fill(focused ? appearance.accent.ring : .clear).padding(-4)
    )
    .animation(.easeOut(duration: 0.2), value: focused)
  }

  private var placeholder: String {
    guard let wf = studio.workflow else { return "Choose a workflow" }
    switch wf.task {
    case .textToImage: return "Describe the image"
    case .edit: return "Describe the change"
    case .repaint: return "Describe the whole finished image"
    }
  }

  @ViewBuilder private var chips: some View {
    if let wf = studio.workflow {
      let s = studio.runSettings
      let c = studio.settings.choices(for: wf)
      if wf.takesPhoto { imageGroup(wf) }
      loraGroup(wf, c)
      Button { sheet = .shape } label: {
        if wf.takesPhoto {
          ChipLabel(title: ShapeSheet.megapixels(s.size * s.size))
        } else {
          ChipLabel(title: ShapeSheet.ratioName(s.width, s.height), detail: ShapeSheet.megapixels(s.width * s.height))
        }
      }
      .buttonStyle(.plain)
      Button { sheet = .seed } label: { ChipLabel(symbol: c.randomSeed ? "dice" : "lock.fill", on: !c.randomSeed) }
        .buttonStyle(.plain)
    }
  }

  /// [photo · paint mask · remove]; tap the photo for a new one. Highlighted while still needed.
  @ViewBuilder private func imageGroup(_ wf: WorkflowFile) -> some View {
    if let photo = studio.photo {
      InputGroup {
        PhotosPicker(selection: $photoItem, matching: .images) {
          Image(uiImage: photo).resizable().scaledToFill()
            .frame(width: 30, height: 30)
            .overlay { if wf.takesMask { MaskPreview(mask: studio.mask, accent: appearance.accent) } }
            .clipShape(.rounded(9))
        }
        .buttonStyle(.plain)
        if wf.takesMask {
          Button { showingMask = true } label: { GroupOption(symbol: "paintbrush.pointed", on: !studio.mask.isEmpty) }
            .buttonStyle(.plain)
        }
        Button { studio.setPhoto(nil) } label: { GroupOption(symbol: "xmark") }
          .buttonStyle(.plain)
      }
    } else {
      InputGroup(highlight: appearance.accent) {
        Image(systemName: "photo").font(.system(size: 14, weight: .semibold)).foregroundStyle(appearance.accent.solid)
          .frame(width: 30, height: 30)
        PhotosPicker(selection: $photoItem, matching: .images) { GroupOption(symbol: "plus", title: "image", dashed: true) }
          .buttonStyle(.plain)
      }
    }
  }

  /// [LoRA icon · name strength … · + LoRA]; any of them opens the LoRA sheet.
  private func loraGroup(_ wf: WorkflowFile, _ c: RunChoices) -> some View {
    InputGroup {
      Image(systemName: "square.stack.3d.up").font(.system(size: 13, weight: .semibold)).foregroundStyle(Palette.fg)
        .frame(width: 30, height: 30)
      ForEach(c.loras ?? [], id: \.file) { lora in
        Button { sheet = .loras } label: {
          GroupOption(title: Self.loraName(lora.file), detail: String(format: "%.2f", lora.strength))
        }
        .buttonStyle(.plain)
      }
      Button { sheet = .loras } label: {
        GroupOption(symbol: "plus", title: (c.loras ?? []).isEmpty ? "LoRA" : nil, dashed: true)
      }
      .buttonStyle(.plain)
    }
  }

  private func updateLoRAs(_ wf: WorkflowFile, _ edit: (inout [LoRA]) -> Void) {
    var c = studio.settings.choices(for: wf)
    var list = c.loras ?? []
    edit(&list)
    c.loras = list
    studio.settings.setChoices(c, for: wf)
  }

  /// "loras/moss_film_grain_lora_f16.ckpt" → "film grain".
  static func loraName(_ file: String) -> String {
    var name = ((file as NSString).lastPathComponent as NSString).deletingPathExtension
    for suffix in [".moss", ".anima"] where name.hasSuffix(suffix) { name = String(name.dropLast(suffix.count)) }
    for cut in ["moss_image_", "moss_", "_lora_f16", "_lora", "_f16"] { name = name.replacingOccurrences(of: cut, with: "") }
    return name.replacingOccurrences(of: "_", with: " ")
  }

  // MARK: Button

  @ViewBuilder private var actionButton: some View {
    if let wf = studio.workflow, !studio.missingFiles.isEmpty {
      // Missing model files: open the workflow's download section in Workflows.
      let downloads = studio.downloads
      let active = downloads.isActive(wf.id)
      Button {
        focused = false
        studio.revealWorkflow = wf.id
        showWorkflows()
      } label: {
        if active, let p = downloads.progress(wf.id) {
          VStack(spacing: 6) {
            Text(downloads.isPaused(wf.id) ? "PAUSED" : "DOWNLOADING").font(.geist(14, .heavy)).tracking(1.1)
            ProgressBar(fraction: p.fraction, accent: appearance.accent).padding(.horizontal, 18)
            Text("\(Int(p.fraction * 100))%" + (downloads.secondsLeft(wf.id).map { " · ~\(max(1, Int(($0 / 60).rounded(.up)))) min" } ?? ""))
              .font(.geist(11.5, .semibold)).foregroundStyle(Palette.muted).lineLimit(1)
          }
        } else {
          let refs = studio.workflows.missingRefs(wf)
          let size = refs.allSatisfy { $0.url != nil && $0.size != nil } ? refs.reduce(Int64(0)) { $0 + ($1.size ?? 0) } : nil
          VStack(spacing: 5) {
            Text("GET MODELS").font(.geist(15, .heavy)).tracking(1.1)
            Text(size.map { "\(wf.modelName) · \(ModelDownloads.gb($0))" } ?? "\(wf.modelName) not found")
              .font(.geist(12, .semibold)).opacity(0.75).lineLimit(1)
          }
        }
      }
      .buttonStyle(RaisedButtonStyle(accent: appearance.accent, dark: active))
    } else {
      Button {
        focused = false
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        studio.enqueue()
      } label: {
        VStack(spacing: 5) {
          Text("QUEUE").font(.geist(16, .heavy)).tracking(1.3)
          Text(subtitle).font(.geist(12, .semibold)).opacity(0.75).lineLimit(1)
        }
      }
      .buttonStyle(RaisedButtonStyle(accent: appearance.accent, shine: !studio.running))
      .disabled(studio.blocker != nil)
      .opacity(studio.blocker != nil ? 0.55 : 1)
    }
  }

  private var subtitle: String {
    if let blocker = studio.blocker { return blocker }
    let name = studio.workflow?.model == .anima ? "Anima" : "MOSS"
    let ahead = studio.queue.count + (studio.running ? 1 : 0)
    return ahead > 0 ? "\(name) · after \(ahead)" : "\(name) · ~\(Int(studio.estimate.rounded())) s"
  }

  private func load(_ item: PhotosPickerItem?) {
    guard let item else { return }
    Task {
      if let data = try? await item.loadTransferable(type: Data.self), let image = UIImage(data: data) {
        studio.setPhoto(image)
      }
      photoItem = nil
    }
  }
}

/// The selected workflow in the dock: its icon, main tag and name.
struct WorkflowChip: View {
  let workflow: WorkflowFile?
  var missing = false

  var body: some View {
    HStack(spacing: 9) {
      Group {
        if let workflow { WorkflowIcon(workflow: workflow, size: 32) } else { IconTile(symbol: "questionmark", small: true) }
      }
      .overlay(alignment: .topTrailing) {
        if missing {
          Image(systemName: "exclamationmark")
            .font(.system(size: 8, weight: .black))
            .foregroundStyle(.white)
            .frame(width: 15, height: 15)
            .background(Palette.danger, in: .circle)
            .overlay(Circle().strokeBorder(Palette.panel, lineWidth: 2))
            .offset(x: 5, y: -5)
        }
      }
      VStack(alignment: .leading, spacing: 2) {
        if let parts = workflow?.nameParts {
          Text(parts.title).font(.geist(13.5, .semibold)).foregroundStyle(Palette.fg).lineLimit(1)
          if missing {
            Text("model missing").font(.geistMono(10.5)).foregroundStyle(Palette.danger).lineLimit(1)
          } else if let task = parts.task {
            Text(task).font(.geistMono(10.5)).foregroundStyle(Palette.muted).lineLimit(1)
          }
        } else {
          Text("Choose a workflow").font(.geist(13.5, .semibold)).foregroundStyle(Palette.fg)
        }
      }
      Spacer(minLength: 0)
      Image(systemName: "chevron.up.chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Palette.muted)
    }
    .padding(.leading, 6)
    .padding(.trailing, 10)
    .frame(maxHeight: .infinity)
    .panel()
    .contentShape(.rounded(Radius.panel))
  }
}

/// The mask over a photo thumbnail.
struct MaskPreview: View {
  let mask: PaintMask
  let accent: Accent
  var body: some View {
    Canvas { context, size in
      MaskDrawing.draw(mask, in: &context, size: size, color: accent.solid.opacity(0.55))
    }
    .allowsHitTesting(false)
  }
}

// MARK: - LoRA sheet

/// The LoRAs for a run. Special LoRAs (speed, AnyPaint, edit…) belong to workflows and are
/// shown locked; normal LoRAs from loras/ can be switched on, with a strength each. Kept
/// per workflow.
struct LoRASheet: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance
  @State private var importing = false
  @State private var converting = false
  @State private var message: String?
  @State private var refresh = 0

  var body: some View {
    if let wf = studio.workflow {
      let chosen = studio.settings.choices(for: wf).loras ?? []
      let _ = refresh
      let normal = studio.workflows.normalLoRAs(for: wf.loraFamily)
      VStack(spacing: 6) {
        sheetHeader(symbol: "square.stack.3d.up", label: wf.name, value: "LoRAs · \(chosen.count) on")
        ScrollView {
          VStack(spacing: 6) {
            if !wf.settings.loras.isEmpty {
              section("part of this workflow") {
                ForEach(wf.settings.loras, id: \.file) { lora in
                  HStack {
                    Text(ComposerDock.loraName(lora.file)).font(.geist(14, .semibold)).foregroundStyle(Palette.muted)
                    Spacer()
                    Text(String(format: "%.2f", lora.strength)).font(.geistMono(12)).foregroundStyle(Palette.dim)
                    Image(systemName: "lock.fill").font(.system(size: 11)).foregroundStyle(Palette.dim)
                  }
                  .frame(minHeight: 44)
                }
              }
            }
            section("add · \(wf.modelName) LoRAs") {
              if normal.isEmpty {
                note("No \(wf.modelName) LoRAs yet. Import a .safetensors LoRA below.")
              } else {
                ForEach(Array(normal.enumerated()), id: \.element) { i, file in
                  row(wf, file, chosen.first { $0.file == file }, last: i == normal.count - 1)
                }
              }
            }
            HStack(spacing: 8) {
              Button { importing = true } label: {
                ChipLabel(symbol: converting ? "hourglass" : "square.and.arrow.down", title: converting ? "Converting…" : "Import LoRA file…")
              }
              .buttonStyle(.plain)
              .disabled(converting)
              Spacer()
            }
            .padding(.top, 4)
            if let message {
              Text(message).font(.geistMono(11)).foregroundStyle(message.hasPrefix("Could") ? Palette.danger : Palette.muted)
                .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 6)
            }
            Text("Kohya, PEFT and ComfyUI LoRAs for MOSS-Image or Anima. Each is converted once on import (a few seconds); the original stays where you picked it from.")
              .font(.geist(12)).foregroundStyle(Palette.dim).frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 6)
          }
          .padding(.bottom, 20)
        }
        .scrollIndicators(.hidden)
      }
      .padding(8)
      .presentationDetents([.medium, .large])
      .fileImporter(isPresented: $importing, allowedContentTypes: [.data, .item]) { result in
        guard case .success(let url) = result else { return }
        convert(url, for: wf)
      }
    }
  }

  private func convert(_ url: URL, for wf: WorkflowFile) {
    converting = true
    message = nil
    Task.detached(priority: .userInitiated) {
      let outcome = Result { try LoRAImport.importFile(url) }
      await MainActor.run {
        converting = false
        switch outcome {
        case .success(let r):
          message = "Imported \(ComposerDock.loraName(r.file)): \(r.family == .anima ? "Anima" : "MOSS"), \(r.modules) projections, rank \(r.rank)"
            + (r.skipped > 0 ? ", \(r.skipped) other layers skipped" : "")
          if r.family == wf.loraFamily { update(wf) { if !$0.contains(where: { $0.file == r.file }) { $0.append(LoRA(file: r.file)) } } }
        case .failure(let error):
          message = "Could not import \(url.lastPathComponent): \(error)"
        }
        refresh += 1
      }
    }
  }

  private func row(_ wf: WorkflowFile, _ file: String, _ lora: LoRA?, last: Bool) -> some View {
    VStack(spacing: 10) {
      Toggle(
        isOn: Binding(
          get: { lora != nil },
          set: { on in update(wf) { list in if on { list.append(LoRA(file: file)) } else { list.removeAll { $0.file == file } } } })
      ) {
        HStack(spacing: 6) {
          Text(ComposerDock.loraName(file)).font(.geist(14, .semibold)).foregroundStyle(lora == nil ? Palette.muted : Palette.fg)
          if file.hasPrefix("imported-loras/") {
            Button {
              update(wf) { $0.removeAll { $0.file == file } }
              try? FileManager.default.removeItem(at: ModelFiles.directory.appendingPathComponent(file))
              refresh += 1
            } label: {
              Image(systemName: "trash").font(.system(size: 12)).foregroundStyle(Palette.dim).padding(6).contentShape(.rect)
            }
            .buttonStyle(.plain)
          }
        }
      }
      .toggleStyle(AccentToggleStyle(accent: appearance.accent))
      if let lora {
        HStack(spacing: 12) {
          Slider(
            value: Binding(
              get: { Double(lora.strength) },
              set: { v in update(wf) { list in if let i = list.firstIndex(where: { $0.file == file }) { list[i].strength = Float(v) } } }),
            in: -2...2, step: 0.05)
          Text(String(format: "%.2f", lora.strength)).font(.geistMono(13, .semibold)).foregroundStyle(Palette.fg).frame(width: 44, alignment: .trailing)
        }
      }
    }
    .padding(.vertical, 11)
    .overlay(alignment: .bottom) { if !last { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      Text(title).font(.geistMono(11)).foregroundStyle(Palette.muted).padding(.horizontal, 6)
      VStack(spacing: 0) { content() }.padding(.horizontal, 14).panel()
    }
  }

  private func note(_ text: String) -> some View {
    Text(text).font(.geist(13)).foregroundStyle(Palette.muted).frame(maxWidth: .infinity, alignment: .leading).padding(.vertical, 14)
  }

  private func update(_ wf: WorkflowFile, _ edit: (inout [LoRA]) -> Void) {
    var c = studio.settings.choices(for: wf)
    var list = c.loras ?? []
    edit(&list)
    c.loras = list
    studio.settings.setChoices(c, for: wf)
  }
}

// MARK: - Seed sheet

/// Random seed each run, or a fixed one: typed, rolled, or the last run's.
struct SeedSheet: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance

  var body: some View {
    if let wf = studio.workflow {
      let c = studio.settings.choices(for: wf)
      VStack(spacing: 6) {
        sheetHeader(symbol: "dice", label: "Seed", value: c.randomSeed ? "New each run" : "Fixed")
        VStack(spacing: 0) {
          Toggle(isOn: Binding(get: { c.randomSeed }, set: { update { $0.randomSeed = $1 }($0) })) {
            Text("new seed each run").font(.geistMono(12.5)).foregroundStyle(Palette.muted)
          }
          .toggleStyle(AccentToggleStyle(accent: appearance.accent))
          .frame(minHeight: 50)
          Rectangle().fill(Palette.line).frame(height: 1)
          HStack {
            Text("seed").font(.geistMono(12.5)).foregroundStyle(Palette.muted)
            Spacer()
            TextField(
              "seed", value: Binding(get: { c.seed }, set: { fixed($0) }),
              format: IntegerFormatStyle<UInt64>().grouping(.never)
            )
            .keyboardType(.numberPad)
            .multilineTextAlignment(.trailing)
            .font(.geistMono(17, .semibold))
            .foregroundStyle(c.randomSeed ? Palette.dim : Palette.fg)
          }
          .frame(minHeight: 50)
        }
        .padding(.horizontal, 14)
        .panel()
        HStack(spacing: 6) {
          Button { fixed(.random(in: 0..<1_000_000)) } label: { ChipLabel(symbol: "dice", title: "Roll") }
          if let last = studio.lastSeed {
            Button { fixed(last) } label: { ChipLabel(symbol: "arrow.uturn.backward", title: "Last run", detail: "\(last)") }
          }
          Spacer()
        }
        .buttonStyle(.plain)
        .padding(.top, 4)
        Spacer(minLength: 0)
      }
      .padding(8)
      .presentationDetents([.height(280)])
    }
  }

  private func update(_ change: @escaping (inout RunChoices, Bool) -> Void) -> (Bool) -> Void {
    { value in
      guard let wf = studio.workflow else { return }
      var c = studio.settings.choices(for: wf)
      change(&c, value)
      studio.settings.setChoices(c, for: wf)
    }
  }

  private func fixed(_ seed: UInt64) {
    guard let wf = studio.workflow else { return }
    var c = studio.settings.choices(for: wf)
    c.seed = seed
    c.randomSeed = false
    studio.settings.setChoices(c, for: wf)
  }
}

/// A sheet's title row: tile, small label, value.
func sheetHeader(symbol: String, label: String, value: String) -> some View {
  HStack(spacing: 10) {
    IconTile(symbol: symbol, small: true)
    LabelValue(label: label, value: value)
    Spacer()
  }
  .padding(.horizontal, 6)
  .padding(.top, 14)
  .padding(.bottom, 4)
}

// MARK: - Shape sheet

struct ShapeSheet: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance

  static let ratios: [(w: Int, h: Int)] = [(1, 1), (4, 5), (3, 4), (2, 3), (9, 16), (16, 9), (3, 2), (4, 3)]
  static let resolutions = [512, 768, 1024]

  /// "1.00 MP" for a pixel count.
  static func megapixels(_ pixels: Int) -> String { String(format: "%.2f MP", Double(pixels) / 1_048_576) }

  static func size(ratio: (w: Int, h: Int), resolution: Int) -> (Int, Int) {
    let area = Double(resolution * resolution)
    let w = (area * Double(ratio.w) / Double(ratio.h)).squareRoot()
    let h = area / w
    func round16(_ v: Double) -> Int { max(16, Int((v / 16).rounded()) * 16) }
    return (round16(w), round16(h))
  }

  static func ratioName(_ width: Int, _ height: Int) -> String {
    for r in ratios where abs(Double(width) / Double(height) - Double(r.w) / Double(r.h)) < 0.02 {
      return "\(r.w):\(r.h)"
    }
    return "\(width)×\(height)"
  }

  /// The preset resolution nearest the size's square side, or the side itself if none is close.
  static func resolutionName(_ width: Int, _ height: Int) -> String {
    let side = Double(width * height).squareRoot()
    if let near = resolutions.first(where: { abs(Double($0) - side) < 24 }) { return "\(near)" }
    return "\(Int(side.rounded()))"
  }

  private var isPhoto: Bool { studio.workflow?.takesPhoto == true }

  var body: some View {
    let s = studio.runSettings
    VStack(spacing: 6) {
      sheetHeader(symbol: "rectangle", label: "Output", value: isPhoto ? "Size" : "Shape")
      if !isPhoto {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 4), spacing: 4) {
          ForEach(Self.ratios.indices, id: \.self) { i in ratioTile(Self.ratios[i], settings: s) }
        }
        .padding(6)
        .panel()
      }
      VStack(spacing: 10) {
        HStack(alignment: .firstTextBaseline) {
          Text("size").font(.geistMono(12)).foregroundStyle(Palette.muted)
          Spacer()
          Text(String(format: "%.2f", Double(units(s)) / 1024)).font(.geist(28, .bold)).tracking(-0.8).foregroundStyle(Palette.fg)
          Text("MP").font(.geistMono(13)).foregroundStyle(Palette.muted)
        }
        Slider(value: Binding(get: { Double(units(s)) }, set: { setUnits(Int($0)) }), in: 256...2048, step: 32)
        HStack {
          ForEach(["0.25", "0.5", "1", "1.5", "2 MP"], id: \.self) { Text($0) }
            .font(.geistMono(10)).foregroundStyle(Palette.dim).frame(maxWidth: .infinity)
        }
      }
      .padding(12)
      .panel()
      VStack(spacing: 0) {
        row("pixels", pixels(s))
        Divider().overlay(Palette.line)
        row("estimate", "~\(Int(studio.estimate.rounded())) s")
      }
      .padding(.horizontal, 14)
      .panel()
      Spacer(minLength: 0)
    }
    .padding(8)
    .presentationDetents([.height(isPhoto ? 290 : 480)])
  }

  private func change(_ edit: (inout RunChoices) -> Void) {
    guard let wf = studio.workflow else { return }
    var c = studio.settings.choices(for: wf)
    edit(&c)
    studio.settings.setChoices(c, for: wf)
  }

  private func ratioTile(_ r: (w: Int, h: Int), settings s: RunSettings) -> some View {
    let on = Self.ratioName(s.width, s.height) == "\(r.w):\(r.h)"
    let scale = 22 / Double(max(r.w, r.h))
    return Button {
      let side = Int(Double(s.width * s.height).squareRoot().rounded())
      let (w, h) = Self.size(ratio: r, resolution: side)
      change {
        $0.width = w
        $0.height = h
      }
    } label: {
      VStack(spacing: 8) {
        RoundedRectangle(cornerRadius: 4, style: .continuous)
          .strokeBorder(lineWidth: 2)
          .frame(width: Double(r.w) * scale, height: Double(r.h) * scale)
        Text("\(r.w):\(r.h)").font(.geistMono(13, .semibold))
      }
      .foregroundStyle(on ? appearance.accent.ink : Palette.fg)
      .frame(maxWidth: .infinity, minHeight: 74)
      .background {
        if on {
          RoundedRectangle(cornerRadius: Radius.inner, style: .continuous).fill(appearance.accent.gradient)
            .shadow(color: appearance.accent.glow, radius: 8, y: 4)
        }
      }
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
  }

  /// Size as slider units: pixels / 1024, so 1024 units = 1 MP; steps of 32.
  private func units(_ s: RunSettings) -> Int {
    let pixels = isPhoto ? s.size * s.size : s.width * s.height
    return max(256, min(2048, Int((Double(pixels) / 1024 / 32).rounded()) * 32))
  }

  private func setUnits(_ value: Int) {
    let side = Int((Double(value) * 1024).squareRoot().rounded())
    if isPhoto {
      change { $0.size = max(16, (side + 8) / 16 * 16) }
    } else {
      let s = studio.runSettings
      let ratio = Self.ratios.first { Self.ratioName(s.width, s.height) == "\($0.w):\($0.h)" } ?? (1, 1)
      let (w, h) = Self.size(ratio: ratio, resolution: side)
      change {
        $0.width = w
        $0.height = h
      }
    }
  }

  private func setResolution(_ value: Int) {
    let s = studio.runSettings
    if isPhoto {
      change { $0.size = value }
    } else {
      let ratio = Self.ratios.first { Self.ratioName(s.width, s.height) == "\($0.w):\($0.h)" } ?? (1, 1)
      let (w, h) = Self.size(ratio: ratio, resolution: value)
      change {
        $0.width = w
        $0.height = h
      }
    }
  }

  private func pixels(_ s: RunSettings) -> String {
    if !isPhoto { return "\(s.width) × \(s.height)" }
    guard let photo = studio.photo else { return "about \(s.size) × \(s.size)" }
    let d = ImageOps.dimensions(width: Int(photo.size.width), height: Int(photo.size.height), area: Double(s.size * s.size))
    return "\(d.width) × \(d.height)"
  }

  private func row(_ key: String, _ value: String) -> some View {
    HStack {
      Text(key).font(.geistMono(12.5)).foregroundStyle(Palette.muted)
      Spacer()
      Text(value).font(.geistMono(15, .semibold)).foregroundStyle(Palette.fg)
    }
    .padding(.vertical, 11)
  }
}
