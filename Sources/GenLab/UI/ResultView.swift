import SwiftUI

/// A result full screen, on black: swipe sideways between results, pinch to zoom, two
/// fingers to rotate, drag to pan when zoomed, double-tap to zoom in or reset. Swipe up for
/// how it was made and what to do with it; swipe down (or ✕) to close.
struct ResultView: View {
  @Bindable var studio: Studio
  let start: HistoryRecord
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss
  @State private var current: UUID?
  @State private var showingInfo = false
  @State private var zoomed = false
  @State private var chromeHidden = false

  init(studio: Studio, start: HistoryRecord) {
    self.studio = studio
    self.start = start
    _current = State(initialValue: start.id)
  }

  private var records: [HistoryRecord] { studio.filtered }
  private var record: HistoryRecord? { records.first { $0.id == current } ?? records.first }

  var body: some View {
    ZStack {
      Color.black.ignoresSafeArea()
      // Paging scroll view: the page under your finger follows it the whole way, with no
      // layout around it to change size mid-swipe.
      ScrollView(.horizontal) {
        LazyHStack(spacing: 0) {
          ForEach(records) { r in
            ZoomableImage(record: r, zoomed: r.id == current ? $zoomed : .constant(false)) {
              withAnimation(.easeOut(duration: 0.2)) { chromeHidden.toggle() }
            }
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
      .ignoresSafeArea()

      if !chromeHidden { chrome }
    }
    .simultaneousGesture(
      DragGesture(minimumDistance: 30).onEnded { value in
        guard !zoomed, abs(value.translation.height) > abs(value.translation.width) * 1.5 else { return }
        if value.translation.height < -60 { showingInfo = true }
        if value.translation.height > 90 { dismiss() }
      }
    )
    .statusBarHidden(chromeHidden)
    .preferredColorScheme(.dark)
    .onChange(of: current) { _, _ in zoomed = false }
    .sheet(isPresented: $showingInfo) {
      if let record {
        ResultInfo(studio: studio, record: record, close: { dismiss() }, deleted: deleted)
          .presentationDetents([.medium, .large])
          .presentationBackground(Palette.shell)
          .presentationCornerRadius(30)
          .preferredColorScheme(.dark)
          .environment(appearance)
      }
    }
  }

  /// Close button and title on top, the details handle at the bottom; tap the image to hide them.
  private var chrome: some View {
    VStack {
      HStack(alignment: .top) {
        VStack(alignment: .leading, spacing: 2) {
          Text(record?.workflowTag ?? "").font(.geist(15, .semibold)).foregroundStyle(.white).lineLimit(1)
          Text(record?.date.formatted(.dateTime.month(.abbreviated).day().hour().minute()) ?? "")
            .font(.geistMono(11)).foregroundStyle(.white.opacity(0.7))
        }
        .shadow(color: .black.opacity(0.6), radius: 6)
        Spacer()
        Button { dismiss() } label: { GlassIcon(symbol: "xmark") }.buttonStyle(.plain)
      }
      .padding(.horizontal, 16)
      Spacer()
      Button { showingInfo = true } label: {
        VStack(spacing: 2) {
          Image(systemName: "chevron.up").font(.system(size: 13, weight: .bold))
          Text("details").font(.geistMono(11))
        }
        .foregroundStyle(.white.opacity(0.85))
        .padding(.horizontal, 18)
        .padding(.vertical, 8)
        .background(.ultraThinMaterial, in: .capsule)
        .environment(\.colorScheme, .dark)
      }
      .buttonStyle(.plain)
      .padding(.bottom, 10)
    }
    .transition(.opacity)
  }

  private func deleted(_ record: HistoryRecord) {
    let list = records
    let index = list.firstIndex(of: record) ?? 0
    studio.history.delete(record)
    let remaining = records
    showingInfo = false
    if remaining.isEmpty {
      dismiss()
    } else {
      current = remaining[min(index, remaining.count - 1)].id
    }
  }
}

/// One result that can be zoomed, rotated and panned.
private struct ZoomableImage: View {
  let record: HistoryRecord
  @Binding var zoomed: Bool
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

/// How a result was made and what to do with it: prompt, tags, size, seed, time, actions.
private struct ResultInfo: View {
  @Bindable var studio: Studio
  let record: HistoryRecord
  var close: () -> Void
  var deleted: (HistoryRecord) -> Void
  @Environment(Appearance.self) private var appearance
  @State private var addingTag = false
  @State private var confirmingDelete = false

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 8) {
        VStack(alignment: .leading, spacing: 3) {
          Text(record.workflowTag).font(.geist(22, .bold)).tracking(-0.6).foregroundStyle(Palette.fg)
          Text(record.date.formatted(.dateTime.month(.abbreviated).day().hour().minute()))
            .font(.geistMono(11.5)).foregroundStyle(Palette.muted)
        }
        .padding(.horizontal, 6)
        .padding(.top, 18)
        if !record.prompt.isEmpty {
          Text(record.prompt)
            .font(.geist(15))
            .foregroundStyle(Palette.fg)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .panel()
            .textSelection(.enabled)
        }
        tags
        HStack(spacing: 6) {
          stat("rectangle", "Size", "\(record.width)×\(record.height)")
          stat("dice", "Seed", record.settings.map { "\($0.sampler.seed)" } ?? "–")
          stat("clock", record.settings.map { "\($0.sampler.steps) steps" } ?? "Time", record.seconds.map { String(format: "%.1f s", $0) } ?? "–")
        }
        HStack(spacing: 6) {
          HStack(spacing: 2) {
            ShareLink(item: record.url) { action("Share", "square.and.arrow.up") }
            Button {
              studio.edit(record)
              close()
            } label: { action("Edit", "wand.and.stars") }
            Button {
              studio.reuse(record)
              close()
            } label: { action("Reuse", "arrow.clockwise") }
            Button { confirmingDelete = true } label: { action("Delete", "trash") }
          }
          .buttonStyle(.plain)
          .padding(3)
          .panel()
          .frame(width: 236)
          Button {
            studio.variation(record)
            close()
          } label: {
            VStack(spacing: 5) {
              Text("VARIATION").font(.geist(14, .heavy)).tracking(1.2)
              Text("new seed").font(.geist(12, .semibold)).opacity(0.75)
            }
          }
          .buttonStyle(RaisedButtonStyle(accent: appearance.accent))
          .disabled(record.settings == nil)
        }
        .frame(height: 62)
      }
      .padding(.horizontal, 8)
      .padding(.bottom, 20)
    }
    .scrollIndicators(.hidden)
    .sheet(isPresented: $addingTag) {
      TagEditor(studio: studio, record: record)
        .presentationBackground(Palette.shell)
        .presentationCornerRadius(30)
        .preferredColorScheme(.dark)
        .environment(appearance)
    }
    .confirmationDialog("Delete this image?", isPresented: $confirmingDelete, titleVisibility: .visible) {
      Button("Delete", role: .destructive) { deleted(record) }
    }
  }

  /// Automatic tags (read-only), then the user's (removable), then +.
  private var tags: some View {
    let current = studio.history.records.first { $0.id == record.id } ?? record
    return ScrollView(.horizontal, showsIndicators: false) {
      HStack(spacing: 5) {
        ForEach(current.automaticTokens.filter { $0.kind != .size }) { t in
          TagPill(text: t.display, label: t.label, color: Color(hexString: studio.tags.color(for: t)))
        }
        Rectangle().fill(Palette.line2).frame(width: 1, height: 18).padding(.horizontal, 2)
        ForEach(current.userTokens) { t in
          Button {
            var r = current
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
    .fadingRow(inset: 8)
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

  private func action(_ title: String, _ symbol: String) -> some View {
    VStack(spacing: 3) {
      Image(systemName: symbol).font(.system(size: 15, weight: .semibold))
      Text(title).font(.geist(10.5, .semibold))
    }
    .foregroundStyle(Palette.muted)
    .frame(maxWidth: .infinity, minHeight: 54)
    .contentShape(.rect)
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
