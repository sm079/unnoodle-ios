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
  @Environment(Appearance.self) private var appearance
  @State private var photoItem: PhotosPickerItem?
  @State private var sheet: DockSheet?
  @State private var showingMask = false
  @State private var pendingPhoto: UIImage?
  @FocusState private var focused: Bool

  enum DockSheet: String, Identifiable {
    case shape, seed
    var id: String { rawValue }
  }

  var body: some View {
    VStack(spacing: 6) {
      if let workflow = studio.workflow {
        if !studio.missingFiles.isEmpty { missingNote(workflow) }
        if workflow.takesPhoto { photoRow(workflow) }
      }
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
    .onChange(of: photoItem) { _, item in load(item) }
    .sheet(item: $sheet) { sheet in
      Group {
        switch sheet {
        case .shape: ShapeSheet(studio: studio)
        case .seed: SeedSheet(studio: studio)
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
    .confirmationDialog(
      "Use this photo for…", isPresented: Binding(get: { pendingPhoto != nil }, set: { if !$0 { pendingPhoto = nil } }),
      titleVisibility: .visible
    ) {
      ForEach(studio.photoWorkflows) { wf in
        Button(wf.name + (wf.missingFiles.isEmpty ? "" : " (model missing)")) {
          studio.select(wf)
          studio.setPhoto(pendingPhoto)
          pendingPhoto = nil
        }
      }
      Button("Cancel", role: .cancel) { pendingPhoto = nil }
    }
  }

  // MARK: Missing model

  private func missingNote(_ workflow: WorkflowFile) -> some View {
    HStack(spacing: 10) {
      IconTile(symbol: "cpu", small: true)
      VStack(alignment: .leading, spacing: 2) {
        Text("\(workflow.modelName) isn’t in your models folder").font(.geist(13.5, .semibold)).foregroundStyle(Palette.fg)
        Text(studio.missingFiles.joined(separator: " · ")).font(.geistMono(10.5)).foregroundStyle(Palette.muted)
          .lineLimit(2)
      }
      Spacer(minLength: 0)
    }
    .padding(10)
    .background(Palette.danger.opacity(0.08), in: .rounded(Radius.panel))
    .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.danger.opacity(0.3)))
  }

  // MARK: Photo slot

  @ViewBuilder private func photoRow(_ workflow: WorkflowFile) -> some View {
    if let photo = studio.photo {
      HStack(spacing: 6) {
        Button {
          if workflow.takesMask { showingMask = true }
        } label: {
          HStack(spacing: 10) {
            Image(uiImage: photo).resizable().scaledToFill()
              .frame(width: 46, height: 46)
              .overlay { if workflow.takesMask { MaskPreview(mask: studio.mask, accent: appearance.accent) } }
              .clipShape(.rounded(Radius.inner))
            LabelValue(
              label: "\(workflow.takesMask ? "photo + mask" : "photo") · \(Int(photo.size.width))×\(Int(photo.size.height))",
              value: workflow.takesMask ? (studio.mask.isEmpty ? "Tap to paint the area ›" : "Mask ›") : "Photo")
            Spacer(minLength: 0)
          }
          .padding(6)
          .panel(outline: workflow.takesMask && !studio.mask.isEmpty ? appearance.accent.line : Palette.line)
        }
        .buttonStyle(.plain)
        Button { studio.setPhoto(nil) } label: { SquareIcon(symbol: "xmark") }
          .buttonStyle(.plain)
      }
    } else {
      HStack(spacing: 6) {
        PhotosPicker(selection: $photoItem, matching: .images) {
          HeaderPill(symbol: "photo.badge.plus", label: workflow.takesMask ? "photo + mask" : "photo", value: "Choose photo…")
        }
        .buttonStyle(.plain)
        ForEach(EditExample.all) { example in
          Button { studio.useExample(example) } label: {
            if let image = example.image {
              Image(uiImage: image).resizable().scaledToFill()
                .frame(width: 52, height: 52)
                .clipShape(.rounded(Radius.panel))
                .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.line))
            }
          }
          .buttonStyle(.plain)
        }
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
      HStack(spacing: 6) {
        chips
        Spacer(minLength: 0)
      }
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
      if !wf.takesPhoto {
        PhotosPicker(selection: $photoItem, matching: .images) { ChipLabel(symbol: "plus") }
          .buttonStyle(.plain)
        Button { sheet = .shape } label: {
          ChipLabel(title: ShapeSheet.ratioName(s.width, s.height), detail: ShapeSheet.resolutionName(s.width, s.height))
        }
        .buttonStyle(.plain)
      } else {
        if wf.takesMask, studio.photo != nil {
          Button { showingMask = true } label: { ChipLabel(symbol: "paintbrush.pointed", title: "Mask", on: !studio.mask.isEmpty) }
            .buttonStyle(.plain)
        }
        Button { sheet = .shape } label: { ChipLabel(title: "\(s.size)") }
          .buttonStyle(.plain)
      }
      Button { sheet = .seed } label: { ChipLabel(symbol: c.randomSeed ? "dice" : "lock.fill", on: !c.randomSeed) }
        .buttonStyle(.plain)
    }
  }

  // MARK: Button

  @ViewBuilder private var actionButton: some View {
    if let wf = studio.workflow, !studio.missingFiles.isEmpty {
      Button(action: linkFolder) {
        VStack(spacing: 5) {
          Text("CHOOSE FOLDER").font(.geist(15, .heavy)).tracking(1.1)
          Text("to find \(wf.modelName)").font(.geist(12, .semibold)).opacity(0.75).lineLimit(1)
        }
      }
      .buttonStyle(RaisedButtonStyle(accent: appearance.accent))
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
      .buttonStyle(RaisedButtonStyle(accent: appearance.accent))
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
        if studio.workflow?.takesPhoto == true {
          studio.setPhoto(image)
        } else {
          pendingPhoto = image  // asks which workflow should take it
        }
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
      if let workflow { WorkflowIcon(workflow: workflow, size: 32) } else { IconTile(symbol: "questionmark", small: true) }
      VStack(alignment: .leading, spacing: 3) {
        if missing {
          TagPill(text: "model missing", color: Palette.danger, small: true)
        } else if let tag = workflow?.mainTag {
          TagPill(text: tag, color: workflow?.color(forTag: tag), small: true)
        }
        Text(workflow?.name ?? "Choose a workflow").font(.geist(13.5, .semibold)).foregroundStyle(Palette.fg).lineLimit(1)
      }
      Spacer(minLength: 0)
      Image(systemName: "chevron.up.chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Palette.muted)
    }
    .padding(.leading, 6)
    .padding(.trailing, 10)
    .frame(maxHeight: .infinity)
    .panel(outline: missing ? Palette.danger.opacity(0.45) : Palette.line)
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
      SegmentBar(
        items: Self.resolutions.map { .init(value: $0, title: "\($0)") },
        selection: Binding(
          get: { isPhoto ? s.size : Int(Self.resolutionName(s.width, s.height)) ?? 0 },
          set: { setResolution($0) }),
        height: 34)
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
    .presentationDetents([.height(isPhoto ? 270 : 450)])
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
      let side = Int(Self.resolutionName(s.width, s.height)) ?? 768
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
