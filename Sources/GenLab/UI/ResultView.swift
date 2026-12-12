import SwiftUI

/// A result full screen on the app's dark screen: the image edge to edge, a strip of
/// nearby results to jump between, and a dock (Share · Details · Reuse · Delete, and
/// Variation). Details open in the dock with the image still centred above, smaller.
/// Pinch to zoom, two fingers to rotate, drag to pan when zoomed, double-tap to zoom or
/// reset, tap to hide everything but the image. Swipe up for details, down to close.
struct ResultView: View {
  @Bindable var studio: Studio
  let start: HistoryRecord
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss
  @State private var current: UUID?
  @State private var showingDetails = false
  @State private var zoomed = false
  @State private var chromeHidden = false
  @State private var addingTag = false
  @State private var confirmingDelete = false

  init(studio: Studio, start: HistoryRecord) {
    self.studio = studio
    self.start = start
    _current = State(initialValue: start.id)
  }

  private var records: [HistoryRecord] { studio.filtered }
  private var record: HistoryRecord? { records.first { $0.id == current } ?? records.first }

  var body: some View {
    VStack(spacing: 0) {
      if !chromeHidden { header.transition(.opacity) }
      images
      if !chromeHidden {
        VStack(spacing: 6) {
          if !showingDetails { strip }
          dock
        }
        .padding(.horizontal, 8)
        .padding(.bottom, 22)
        .transition(.move(edge: .bottom).combined(with: .opacity))
      }
    }
    .ignoresSafeArea(.container, edges: chromeHidden ? .all : .bottom)
    .background(Palette.screen.ignoresSafeArea())
    .statusBarHidden(chromeHidden)
    .preferredColorScheme(.dark)
    .animation(.spring(response: 0.4, dampingFraction: 0.88), value: showingDetails)
    .onChange(of: current) { _, _ in zoomed = false }
    .sheet(isPresented: $addingTag) {
      if let record {
        TagEditor(studio: studio, record: record)
          .presentationBackground(Palette.shell)
          .presentationCornerRadius(30)
          .preferredColorScheme(.dark)
          .environment(appearance)
      }
    }
    .confirmationDialog("Delete this image?", isPresented: $confirmingDelete, titleVisibility: .visible) {
      Button("Delete", role: .destructive) { if let record { delete(record) } }
    }
  }

  // MARK: Parts

  private var header: some View {
    HStack(spacing: 10) {
      Button { dismiss() } label: { GlassIcon(symbol: "chevron.left") }.buttonStyle(.plain)
      VStack(alignment: .leading, spacing: 2) {
        Text(record?.workflowTag ?? "").font(.geist(15, .semibold)).foregroundStyle(Palette.fg).lineLimit(1)
        Text(subtitle).font(.geistMono(11)).foregroundStyle(Palette.muted).lineLimit(1)
      }
      Spacer()
    }
    .padding(.horizontal, 12)
    .padding(.top, 4)
    .padding(.bottom, 8)
  }

  private var subtitle: String {
    guard let record else { return "" }
    let when = record.date.formatted(.dateTime.day().month(.abbreviated).hour().minute())
    return record.seconds.map { when + String(format: " · %.1f s", $0) } ?? when
  }

  /// Paging, so the page under your finger follows it the whole way; the image is always
  /// centred in the space left by the header and dock.
  private var images: some View {
    ScrollView(.horizontal) {
      LazyHStack(spacing: 0) {
        ForEach(records) { r in
          ZoomableImage(record: r, zoomed: r.id == current ? $zoomed : .constant(false), rounded: showingDetails) {
            withAnimation(.easeOut(duration: 0.2)) { chromeHidden.toggle() }
          }
          .padding(showingDetails ? 24 : 0)
          .containerRelativeFrame(.horizontal)
          .id(r.id)
        }
      }
      .scrollTargetLayout()
    }
    .scrollTargetBehavior(.paging)
    .scrollPosition(id: $current)
    .scrollIndicators(.hidden)
    .scrollDisabled(zoomed)
    .frame(maxHeight: .infinity)
    .simultaneousGesture(
      DragGesture(minimumDistance: 30).onEnded { value in
        guard !zoomed, abs(value.translation.height) > abs(value.translation.width) * 1.5 else { return }
        if value.translation.height < -60 { showingDetails = true }
        if value.translation.height > 90 {
          if showingDetails { showingDetails = false } else { dismiss() }
        }
      }
    )
  }

  /// Nearby results; the current one outlined in the accent.
  private var strip: some View {
    ScrollViewReader { proxy in
      ScrollView(.horizontal, showsIndicators: false) {
        HStack(spacing: 4) {
          ForEach(records) { r in
            let on = r.id == current
            Button {
              withAnimation(.easeInOut(duration: 0.25)) { current = r.id }
            } label: {
              StripThumb(record: r)
                .frame(width: on ? 40 : 30, height: on ? 40 : 30)
                .clipShape(.rounded(on ? 10 : 8))
                .overlay {
                  if on {
                    RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(appearance.accent.solid, lineWidth: 1.5).padding(-3)
                  }
                }
                .opacity(on ? 1 : 0.7)
                .padding(.horizontal, on ? 6 : 0)
            }
            .buttonStyle(.plain)
            .id(r.id)
          }
        }
        .frame(height: 48)
      }
      .fadingRow(inset: 12)
      .onAppear { proxy.scrollTo(current, anchor: .center) }
      .onChange(of: current) { _, id in withAnimation { proxy.scrollTo(id, anchor: .center) } }
    }
  }

  private var dock: some View {
    VStack(spacing: 6) {
      if showingDetails, let record { details(record) }
      HStack(spacing: 6) {
        HStack(spacing: 2) {
          if let record { ShareLink(item: record.url) { action("Share", "square.and.arrow.up") } }
          Button { showingDetails.toggle() } label: { action("Details", "info.circle", on: showingDetails) }
          Button {
            if let record { studio.reuse(record) }
            dismiss()
          } label: { action("Reuse", "arrow.clockwise") }
          Button { confirmingDelete = true } label: { action("Delete", "trash") }
        }
        .buttonStyle(.plain)
        .padding(3)
        .panel()
        .frame(width: 236)
        Button {
          if let record { studio.variation(record) }
          dismiss()
        } label: {
          VStack(spacing: 5) {
            Text("VARIATION").font(.geist(14, .heavy)).tracking(1.2)
            Text("new seed").font(.geist(12, .semibold)).opacity(0.75)
          }
        }
        .buttonStyle(RaisedButtonStyle(accent: appearance.accent, shine: !studio.running))
        .disabled(record?.settings == nil)
      }
      .frame(height: 62)
    }
    .shell()
  }

  /// Prompt, tags, size · seed · steps and LoRAs, and “use as photo for an edit”.
  private func details(_ record: HistoryRecord) -> some View {
    let fresh = studio.history.records.first { $0.id == record.id } ?? record
    return VStack(alignment: .leading, spacing: 6) {
      if !fresh.prompt.isEmpty {
        Text(fresh.prompt)
          .font(.geist(14))
          .foregroundStyle(Palette.fg)
          .lineLimit(4)
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(12)
          .panel()
          .textSelection(.enabled)
      }
      ScrollView(.horizontal, showsIndicators: false) {
        HStack(spacing: 5) {
          ForEach(fresh.automaticTokens.filter { $0.kind != .size && $0.kind != .date }) { t in
            TagPill(text: t.display, label: t.label, color: Color(hexString: studio.tags.color(for: t)))
          }
          ForEach(fresh.userTokens) { t in
            Button {
              var r = fresh
              let key = t.kind == .project ? "project:\(t.value)" : t.value
              r.tags = (r.tags ?? []).filter { $0 != key }
              studio.history.update(r)
            } label: {
              TagPill(text: t.display, label: t.label, color: Color(hexString: studio.tags.color(for: t)), removable: true)
            }
            .buttonStyle(.plain)
          }
          Button { addingTag = true } label: { TagPill(text: "+ tag") }.buttonStyle(.plain)
        }
      }
      .fadingRow(inset: 6)
      HStack(spacing: 6) {
        stat("rectangle", "size", "\(fresh.width)×\(fresh.height)")
        stat("dice", "seed", fresh.settings.map { "\($0.sampler.seed)" } ?? "–")
        stat("square.stack.3d.up", fresh.settings.map { "\($0.sampler.steps) steps" } ?? "steps", loraSummary(fresh))
      }
      Button {
        studio.edit(record)
        dismiss()
      } label: { ChipLabel(symbol: "paintbrush.pointed", title: "Use as photo for an edit") }
      .buttonStyle(.plain)
    }
    .transition(.move(edge: .bottom).combined(with: .opacity))
  }

  private func loraSummary(_ r: HistoryRecord) -> String {
    let n = r.settings?.loras.count ?? 0
    return n == 0 ? "no LoRA" : "\(n) LoRA"
  }

  private func stat(_ symbol: String, _ label: String, _ value: String) -> some View {
    HStack(spacing: 8) {
      IconTile(symbol: symbol, small: true)
      LabelValue(label: label, value: value, mono: true)
      Spacer(minLength: 0)
    }
    .padding(5)
    .panel()
  }

  private func action(_ title: String, _ symbol: String, on: Bool = false) -> some View {
    VStack(spacing: 3) {
      Image(systemName: symbol).font(.system(size: 15, weight: .semibold))
      Text(title).font(.geist(10.5, .semibold))
    }
    .foregroundStyle(on ? Palette.fg : Palette.muted)
    .frame(maxWidth: .infinity, minHeight: 54)
    .background {
      if on { RoundedRectangle(cornerRadius: Radius.panel - 4, style: .continuous).fill(Palette.chipHi) }
    }
    .contentShape(.rect)
  }

  private func delete(_ record: HistoryRecord) {
    let index = records.firstIndex(of: record) ?? 0
    studio.history.delete(record)
    let remaining = records
    showingDetails = false
    if remaining.isEmpty {
      dismiss()
    } else {
      current = remaining[min(index, remaining.count - 1)].id
    }
  }
}

/// A small thumbnail for the strip.
private struct StripThumb: View {
  let record: HistoryRecord
  @State private var image: UIImage?
  var body: some View {
    ZStack {
      Palette.panel
      if let image { Image(uiImage: image).resizable().scaledToFill() }
    }
    .task(id: record.id) {
      let url = record.url
      image = await Task.detached(priority: .utility) { Thumbnails.shared.image(url, maxPixels: 120) }.value
    }
  }
}

/// One result that can be zoomed, rotated and panned.
private struct ZoomableImage: View {
  let record: HistoryRecord
  @Binding var zoomed: Bool
  /// Rounded corners (when the details are open and the image is smaller).
  var rounded = false
  var tap: () -> Void
  @State private var image: UIImage?
  @State private var scale: CGFloat = 1
  @State private var baseScale: CGFloat = 1
  @State private var angle: Angle = .zero
  @State private var baseAngle: Angle = .zero
  @State private var offset: CGSize = .zero
  @State private var baseOffset: CGSize = .zero

  var body: some View {
    GeometryReader { geo in
      let aspect = CGFloat(max(record.width, 1)) / CGFloat(max(record.height, 1))
      Group {
        if let image {
          Image(uiImage: image).resizable().aspectRatio(aspect, contentMode: .fit)
        } else {
          Color.white.opacity(0.04).aspectRatio(aspect, contentMode: .fit)
        }
      }
      .clipShape(.rounded(rounded ? Radius.panel : 0))
      .scaleEffect(scale)
      .rotationEffect(angle)
      .offset(offset)
      .frame(width: geo.size.width, height: geo.size.height)
      .contentShape(.rect)
      .gesture(
        MagnifyGesture()
          .onChanged { scale = max(0.6, min(8, baseScale * $0.magnification)) }
          .onEnded { _ in settle() }
          .simultaneously(
            with: RotateGesture()
              .onChanged { angle = baseAngle + $0.rotation }
              .onEnded { _ in settle() })
      )
      .simultaneousGesture(
        DragGesture()
          .onChanged { value in
            guard zoomed else { return }
            offset = CGSize(width: baseOffset.width + value.translation.width, height: baseOffset.height + value.translation.height)
          }
          .onEnded { _ in baseOffset = offset },
        including: zoomed ? .all : .subviews
      )
      .onTapGesture(count: 2) {
        withAnimation(.spring(response: 0.35, dampingFraction: 0.85)) {
          if zoomed { reset() } else {
            scale = 2.5
            baseScale = 2.5
            zoomed = true
          }
        }
      }
      .onTapGesture(count: 1, perform: tap)
    }
    .task(id: record.id) {
      let url = record.url
      image = await Task.detached(priority: .userInitiated) { Thumbnails.shared.image(url, maxPixels: 2048) }.value
    }
    .onChange(of: zoomed) { _, z in if !z { withAnimation(.spring(response: 0.35, dampingFraction: 0.85)) { reset() } } }
  }

  /// Back to fit when let go at or below 1x without a turn; otherwise keep the new state.
  private func settle() {
    baseScale = scale
    baseAngle = angle
    if scale <= 1.02, abs(angle.degrees) < 3 {
      withAnimation(.spring(response: 0.35, dampingFraction: 0.85)) { reset() }
    } else {
      zoomed = true
    }
  }

  private func reset() {
    scale = 1
    baseScale = 1
    angle = .zero
    baseAngle = .zero
    offset = .zero
    baseOffset = .zero
    zoomed = false
  }
}

/// Adds a tag or project to a result, with an optional colour.
struct TagEditor: View {
  @Bindable var studio: Studio
  let record: HistoryRecord
  @Environment(\.dismiss) private var dismiss
  @Environment(Appearance.self) private var appearance
  @State private var name = ""
  @State private var project = false
  @State private var color: String?
  @FocusState private var focused: Bool

  private var existing: [String] {
    let all = studio.history.records.flatMap(\.userTags)
    let mine = Set(record.userTags)
    return Array(Set(all)).filter { !mine.contains($0) }.sorted()
  }

  var body: some View {
    VStack(spacing: 6) {
      sheetHeader(symbol: "tag", label: "Add to this image", value: project ? "Project" : "Tag")
      HStack(spacing: 6) {
        TextField(project ? "project name" : "tag", text: $name)
          .font(.geist(16))
          .textInputAutocapitalization(.never)
          .focused($focused)
          .padding(.horizontal, 14)
          .frame(height: 46)
          .panel()
        SegmentBar(items: [.init(value: false, title: "Tag"), .init(value: true, title: "Project")], selection: $project, height: 40)
          .frame(width: 150)
      }
      HStack(spacing: 8) {
        Text("colour").font(.geistMono(12)).foregroundStyle(Palette.muted)
        ForEach([String?.none] + TagStore.palette.map(Optional.some), id: \.self) { hex in
          Button { color = hex } label: {
            Circle()
              .fill(Color(hexString: hex) ?? Palette.chipHi)
              .frame(width: 22, height: 22)
              .overlay(Circle().strokeBorder(color == hex ? Palette.fg : .clear, lineWidth: 2).padding(-3))
          }
          .buttonStyle(.plain)
        }
        Spacer()
      }
      .padding(.horizontal, 6)
      .padding(.vertical, 8)
      if !existing.isEmpty {
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 6) {
            ForEach(existing, id: \.self) { tag in
              let isProject = tag.hasPrefix("project:")
              let value = isProject ? String(tag.dropFirst(8)) : tag
              Button { add(tag) } label: {
                TagPill(text: value, label: isProject ? "project" : nil, color: Color(hexString: studio.tags.color(for: TagToken(kind: isProject ? .project : .tag, value: value))))
              }
              .buttonStyle(.plain)
            }
          }
        }
      }
      Button {
        let n = name.trimmingCharacters(in: .whitespaces)
        guard !n.isEmpty else { return }
        let key = project ? "project:\(n)" : n
        if let color { studio.tags.setColor(color, for: key) }
        add(key)
      } label: {
        Text("ADD").font(.geist(15, .heavy)).tracking(1.2)
      }
      .buttonStyle(RaisedButtonStyle(accent: appearance.accent))
      .frame(height: 54)
      .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
      Spacer(minLength: 0)
    }
    .padding(8)
    .presentationDetents([.height(330)])
    .onAppear { focused = true }
  }

  private func add(_ key: String) {
    var r = record
    var tags = r.tags ?? []
    if !tags.contains(key) { tags.append(key) }
    r.tags = tags
    studio.history.update(r)
    dismiss()
  }
}
