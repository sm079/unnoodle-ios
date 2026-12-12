import SwiftUI

/// A result full screen; swipe between results. Share, edit, reuse, delete, or run a variation.
struct ResultView: View {
  @Bindable var studio: Studio
  let start: HistoryRecord
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss
  @State private var current: UUID?
  @State private var confirmingDelete = false
  @State private var addingTag = false

  private var records: [HistoryRecord] { studio.filtered }
  private var record: HistoryRecord? { records.first { $0.id == current } ?? records.first }

  var body: some View {
    VStack(spacing: 8) {
      HStack(spacing: 6) {
        HeaderPill(symbol: "photo", label: dateLabel, value: title)
        Button { dismiss() } label: { SquareIcon(symbol: "xmark") }.buttonStyle(.plain)
      }

      TabView(selection: $current) {
        ForEach(records) { r in
          FullImage(record: r).tag(Optional(r.id))
        }
      }
      .tabViewStyle(.page(indexDisplayMode: .never))

      if let record { dock(record) }
    }
    .padding(.horizontal, 8)
    .padding(.bottom, 8)
    .background(Palette.screen.ignoresSafeArea())
    .preferredColorScheme(.dark)
    .onAppear { if current == nil { current = start.id } }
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
      Button("Delete", role: .destructive) { delete() }
    }
  }

  private var dateLabel: String {
    guard let record else { return "" }
    return record.date.formatted(.dateTime.month(.abbreviated).day().hour().minute())
  }

  private var title: String { record?.workflowTag ?? "Image" }

  private func dock(_ record: HistoryRecord) -> some View {
    VStack(spacing: 6) {
      if !record.prompt.isEmpty {
        Text(record.prompt)
          .font(.geist(14))
          .foregroundStyle(Palette.fg)
          .lineLimit(3)
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(12)
          .panel()
          .textSelection(.enabled)
      }
      tags(record)
      HStack(spacing: 6) {
        stat("rectangle", "Size", "\(record.width)×\(record.height)")
        stat("dice", "Seed", record.settings.map { "\($0.sampler.seed)" } ?? "–")
        stat(
          "clock", record.settings.map { "\($0.sampler.steps) steps" } ?? "Time",
          record.seconds.map { String(format: "%.1f s", $0) } ?? "–")
      }
      HStack(spacing: 6) {
        HStack(spacing: 2) {
          ShareLink(item: record.url) { action("Share", "square.and.arrow.up") }
          Button {
            studio.edit(record)
            dismiss()
          } label: { action("Edit", "wand.and.stars") }
          Button {
            studio.reuse(record)
            dismiss()
          } label: { action("Reuse", "arrow.clockwise") }
          Button { confirmingDelete = true } label: { action("Delete", "trash") }
        }
        .buttonStyle(.plain)
        .padding(3)
        .panel()
        .frame(width: 236)
        Button {
          studio.variation(record)
          dismiss()
        } label: {
          VStack(spacing: 5) {
            Text("VARIATION").font(.geist(14, .heavy)).tracking(1.2)
            Text("new seed").font(.geist(12, .semibold)).opacity(0.75)
          }
        }
        .buttonStyle(RaisedButtonStyle(accent: appearance.accent))
        .disabled(studio.running || record.settings == nil)
      }
      .frame(height: 62)
    }
    .shell()
  }

  /// Automatic tags (read-only), then the user's (removable), then +.
  private func tags(_ record: HistoryRecord) -> some View {
    ScrollView(.horizontal, showsIndicators: false) {
      HStack(spacing: 5) {
        ForEach(record.automaticTokens.filter { $0.kind != .size }) { t in
          TagPill(text: t.display, label: t.label, color: Color(hexString: studio.tags.color(for: t)))
        }
        Rectangle().fill(Palette.line2).frame(width: 1, height: 18).padding(.horizontal, 2)
        ForEach(record.userTokens) { t in
          Button {
            var r = record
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

  private func delete() {
    guard let record else { return }
    let index = records.firstIndex(of: record) ?? 0
    studio.history.delete(record)
    let remaining = records
    if remaining.isEmpty {
      dismiss()
    } else {
      current = remaining[min(index, remaining.count - 1)].id
    }
  }
}

private struct FullImage: View {
  let record: HistoryRecord
  @State private var image: UIImage?
  var body: some View {
    // The image itself is the rounded shape: no box around it.
    ZStack {
      if let image {
        Image(uiImage: image).resizable().scaledToFit()
          .clipShape(.rounded(Radius.panel))
          .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.line))
      } else {
        RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).fill(Palette.panel)
          .aspectRatio(CGFloat(max(record.width, 1)) / CGFloat(max(record.height, 1)), contentMode: .fit)
      }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .task(id: record.id) {
      let url = record.url
      image = await Task.detached(priority: .userInitiated) { Thumbnails.shared.image(url, maxPixels: 2048) }.value
    }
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
