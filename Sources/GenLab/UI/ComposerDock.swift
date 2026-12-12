import PhotosUI
import SwiftUI

/// The composer docked at the bottom: photo (for edits), prompt, chips, mode and the button.
struct ComposerDock: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance
  @State private var photoItem: PhotosPickerItem?
  @State private var sheet: DockSheet?
  @State private var showingMask = false
  @FocusState private var focused: Bool

  enum DockSheet: String, Identifiable {
    case model, shape, seed, advanced
    var id: String { rawValue }
  }

  var body: some View {
    VStack(spacing: 6) {
      if studio.mode != .create { photoRow }
      composer
      HStack(spacing: 6) {
        SegmentBar(
          items: Mode.allCases.map { .init(value: $0, title: $0.title, symbol: $0.symbol) },
          selection: $studio.mode, height: 54)
          .frame(width: 176)
          .disabled(studio.running)
        actionButton
      }
      .frame(height: 62)
    }
    .shell()
    .onChange(of: photoItem) { _, item in load(item) }
    .sheet(item: $sheet) { sheet in
      Group {
        switch sheet {
        case .model: ModelSheet(studio: studio)
        case .shape: ShapeSheet(studio: studio)
        case .seed: SeedSheet(studio: studio)
        case .advanced: AdvancedView(store: studio.settings, kind: studio.kind)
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

  // MARK: Photo

  @ViewBuilder private var photoRow: some View {
    if let photo = studio.photo {
      HStack(spacing: 6) {
        Button {
          if studio.mode == .paint { showingMask = true }
        } label: {
          HStack(spacing: 10) {
            Image(uiImage: photo).resizable().scaledToFill()
              .frame(width: 38, height: 38)
              .overlay { if studio.mode == .paint { MaskPreview(mask: studio.mask, accent: appearance.accent) } }
              .clipShape(.rounded(Radius.inner))
            LabelValue(
              label: "Photo · \(Int(photo.size.width))×\(Int(photo.size.height))",
              value: studio.mode == .paint ? (studio.mask.isEmpty ? "Mark the area ›" : "Marked area ›") : "Whole image")
            Spacer(minLength: 0)
          }
          .padding(6)
          .panel(outline: studio.mode == .paint ? appearance.accent.line : Palette.line)
        }
        .buttonStyle(.plain)
        Button { studio.setPhoto(nil) } label: { SquareIcon(symbol: "xmark") }
          .buttonStyle(.plain)
      }
      .disabled(studio.running)
    } else {
      HStack(spacing: 6) {
        PhotosPicker(selection: $photoItem, matching: .images) {
          HeaderPill(symbol: "photo.badge.plus", label: "\(studio.mode.title) a photo", value: "Choose photo…")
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
      .disabled(studio.running)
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
      ScrollView(.horizontal, showsIndicators: false) {
        HStack(spacing: 6) { chips }
      }
      .scrollClipDisabled()
    }
    .padding(.horizontal, 10)
    .padding(.top, 12)
    .padding(.bottom, 10)
    .panel(outline: focused ? appearance.accent.line : Palette.line)
    .background(
      RoundedRectangle(cornerRadius: Radius.panel + 4, style: .continuous)
        .fill(focused ? appearance.accent.ring : .clear).padding(-4)
    )
    .disabled(studio.running)
    .animation(.easeOut(duration: 0.2), value: focused)
  }

  private var placeholder: String {
    switch studio.mode {
    case .create: "Describe the image"
    case .edit: "Describe the change"
    case .paint: "Describe the whole finished image"
    }
  }

  @ViewBuilder private var chips: some View {
    let s = studio.settings[studio.kind]
    switch studio.mode {
    case .create:
      PhotosPicker(selection: $photoItem, matching: .images) { ChipLabel(symbol: "plus") }
        .buttonStyle(.plain)
      Button { sheet = .model } label: {
        ChipLabel(symbol: "square.stack.3d.up", title: studio.model.rawValue, detail: "›")
      }
      .buttonStyle(.plain)
      Button { sheet = .shape } label: {
        ChipLabel(symbol: "rectangle", title: ShapeSheet.ratioName(s.width, s.height), detail: "· \(ShapeSheet.resolutionName(s.width, s.height))")
      }
      .buttonStyle(.plain)
    case .edit:
      Button { sheet = .shape } label: { ChipLabel(symbol: "rectangle", title: "\(s.size)") }
        .buttonStyle(.plain)
    case .paint:
      Button { if studio.photo != nil { showingMask = true } } label: {
        ChipLabel(symbol: "paintbrush.pointed", title: "Marked area", on: !studio.mask.isEmpty)
      }
      .buttonStyle(.plain)
      Button { sheet = .shape } label: { ChipLabel(symbol: "rectangle", title: "\(s.size)") }
        .buttonStyle(.plain)
    }
    Button { sheet = .seed } label: {
      ChipLabel(symbol: "dice", title: s.randomSeed ? "Random" : "\(s.sampler.seed)", on: !s.randomSeed)
    }
    .buttonStyle(.plain)
    Button { sheet = .advanced } label: { ChipLabel(symbol: "slider.horizontal.3") }
      .buttonStyle(.plain)
  }

  // MARK: Button

  private var actionButton: some View {
    Button {
      if studio.running {
        studio.cancel()
      } else {
        focused = false
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
        studio.generate()
      }
    } label: {
      VStack(spacing: 5) {
        Text(studio.running ? "CANCEL" : studio.mode.action)
          .font(.geist(16, .heavy))
          .tracking(1.3)
        Text(subtitle)
          .font(.geist(12, .semibold))
          .opacity(0.75)
          .lineLimit(1)
      }
    }
    .buttonStyle(RaisedButtonStyle(accent: appearance.accent, dark: studio.running))
    .disabled(!studio.running && studio.blocker != nil)
    .opacity(!studio.running && studio.blocker != nil ? 0.55 : 1)
  }

  private var subtitle: String {
    if let run = studio.run {
      if run.cancelling { return "stopping…" }
      return run.update.steps > 0 ? "stops after step \(max(run.update.step, 1))" : "stops at the next step"
    }
    if let blocker = studio.blocker { return blocker }
    let name = studio.mode == .create ? studio.model.rawValue : "MOSS"
    return "\(name) · about \(Int(studio.estimate.rounded())) s"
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
    let kind = studio.kind
    let s = studio.settings[kind]
    VStack(spacing: 6) {
      sheetHeader(symbol: "dice", label: "Seed", value: s.randomSeed ? "New each run" : "Fixed")
      VStack(spacing: 0) {
        Toggle(isOn: Binding(get: { s.randomSeed }, set: { studio.settings[kind].randomSeed = $0 })) {
          Text("new seed each run").font(.geistMono(12.5)).foregroundStyle(Palette.muted)
        }
        .toggleStyle(AccentToggleStyle(accent: appearance.accent))
        .frame(minHeight: 50)
        Rectangle().fill(Palette.line).frame(height: 1)
        HStack {
          Text("seed").font(.geistMono(12.5)).foregroundStyle(Palette.muted)
          Spacer()
          TextField(
            "seed",
            value: Binding(
              get: { s.sampler.seed },
              set: {
                studio.settings[kind].sampler.seed = $0
                studio.settings[kind].randomSeed = false
              }),
            format: IntegerFormatStyle<UInt64>().grouping(.never)
          )
          .keyboardType(.numberPad)
          .multilineTextAlignment(.trailing)
          .font(.geistMono(17, .semibold))
          .foregroundStyle(s.randomSeed ? Palette.dim : Palette.fg)
        }
        .frame(minHeight: 50)
      }
      .padding(.horizontal, 14)
      .panel()
      HStack(spacing: 6) {
        Button {
          studio.settings[kind].sampler.seed = .random(in: 0..<1_000_000)
          studio.settings[kind].randomSeed = false
        } label: { ChipLabel(symbol: "dice", title: "Roll") }
        if let last = studio.lastSeed {
          Button {
            studio.settings[kind].sampler.seed = last
            studio.settings[kind].randomSeed = false
          } label: { ChipLabel(symbol: "arrow.uturn.backward", title: "Last run", detail: "\(last)") }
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

// MARK: - Model sheet

struct ModelSheet: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    VStack(spacing: 6) {
      sheetHeader(symbol: "square.stack.3d.up", label: "Choose", value: "Model")
      option(
        .moss, name: "MOSS-Image", text: "Photos, scenes and lettering. Edits and paints.",
        tags: [("~46 s", "@768"), ("4", "steps"), ("", "edit · paint")], missing: MOSSPipeline.missingFiles(),
        colors: [Color(hex: 0xBFE3FF), Color(hex: 0x4F86C6), Color(hex: 0x1B2C4F)])
      option(
        .anima, name: "Anima Turbo", text: "Anime and illustration. Add “safe” to prompts.",
        tags: [("~43 s", "@1024"), ("8", "steps")], missing: AnimaPipeline.missingFiles(),
        colors: [Color(hex: 0xF8D6F5), Color(hex: 0xB464B8), Color(hex: 0x2F1636)])
      Spacer(minLength: 0)
    }
    .padding(8)
    .presentationDetents([.height(330)])
  }

  private func option(
    _ model: ImageModel, name: String, text: String, tags: [(String, String)], missing: [String], colors: [Color]
  ) -> some View {
    let on = studio.model == model
    return Button {
      studio.model = model
      dismiss()
    } label: {
      HStack(spacing: 12) {
        RadialGradient(colors: colors, center: UnitPoint(x: 0.6, y: 0.35), startRadius: 2, endRadius: 50)
          .frame(width: 58, height: 58)
          .clipShape(.rounded(11))
        VStack(alignment: .leading, spacing: 4) {
          Text(name).font(.geist(15.5, .bold)).foregroundStyle(Palette.fg)
          Text(missing.isEmpty ? text : "Missing files: \(missing.count)").font(.geist(12.5))
            .foregroundStyle(missing.isEmpty ? Palette.muted : Palette.danger)
            .multilineTextAlignment(.leading)
          HStack(spacing: 5) {
            ForEach(tags.indices, id: \.self) { i in Tag(text: tags[i].1, strong: tags[i].0.isEmpty ? nil : tags[i].0) }
          }
        }
        Spacer(minLength: 0)
        if on {
          Image(systemName: "checkmark").font(.system(size: 12, weight: .black))
            .foregroundStyle(appearance.accent.ink)
            .frame(width: 24, height: 24)
            .background(appearance.accent.gradient, in: .circle)
        }
      }
      .padding(10)
      .panel(outline: on ? appearance.accent.line : Palette.line)
    }
    .buttonStyle(.plain)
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

  private var kind: WorkflowKind { studio.kind }
  private var isCreate: Bool { studio.mode == .create }

  var body: some View {
    let s = studio.settings[kind]
    VStack(spacing: 6) {
      sheetHeader(symbol: "rectangle", label: "Output", value: isCreate ? "Shape" : "Size")
      if isCreate {
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 4), count: 4), spacing: 4) {
          ForEach(Self.ratios.indices, id: \.self) { i in ratioTile(Self.ratios[i], settings: s) }
        }
        .padding(6)
        .panel()
      }
      SegmentBar(
        items: Self.resolutions.map { .init(value: $0, title: "\($0)") },
        selection: Binding(
          get: { isCreate ? Int(Self.resolutionName(s.width, s.height)) ?? 0 : s.size },
          set: { setResolution($0) }),
        height: 34)
      VStack(spacing: 0) {
        row("pixels", pixels(s))
        Divider().overlay(Palette.line)
        row("estimate", "~\(Int(studio.estimate.rounded())) s")
      }
      .padding(.horizontal, 14)
      .panel()
      Text("Custom sizes are in ⚙ Advanced.").font(.geist(12)).foregroundStyle(Palette.dim).padding(.top, 2)
      Spacer(minLength: 0)
    }
    .padding(8)
    .presentationDetents([.height(isCreate ? 470 : 290)])
  }

  private func ratioTile(_ r: (w: Int, h: Int), settings s: RunSettings) -> some View {
    let on = Self.ratioName(s.width, s.height) == "\(r.w):\(r.h)"
    let scale = 22 / Double(max(r.w, r.h))
    return Button {
      let side = Int(Self.resolutionName(s.width, s.height)) ?? 768
      let (w, h) = Self.size(ratio: r, resolution: side)
      studio.settings[kind].width = w
      studio.settings[kind].height = h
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
            .shadow(color: appearance.accent.glow, radius: 12, y: 6)
        }
      }
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
  }

  private func setResolution(_ value: Int) {
    if isCreate {
      let s = studio.settings[kind]
      let ratio = Self.ratios.first { Self.ratioName(s.width, s.height) == "\($0.w):\($0.h)" } ?? (1, 1)
      let (w, h) = Self.size(ratio: ratio, resolution: value)
      studio.settings[kind].width = w
      studio.settings[kind].height = h
    } else {
      studio.settings[kind].size = value
    }
  }

  private func pixels(_ s: RunSettings) -> String {
    if isCreate { return "\(s.width) × \(s.height)" }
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
