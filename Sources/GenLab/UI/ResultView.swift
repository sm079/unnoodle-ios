import SwiftUI

/// A result full screen; swipe between results. Share, edit, reuse, delete, or run a variation.
struct ResultView: View {
  @Bindable var studio: Studio
  let start: HistoryRecord
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss
  @State private var current: UUID?
  @State private var confirmingDelete = false

  private var records: [HistoryRecord] { studio.history.records.filter(studio.filter.includes) }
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
      .padding(6)
      .shell()

      if let record { dock(record) }
    }
    .padding(.horizontal, 8)
    .padding(.bottom, 8)
    .background(Palette.screen.ignoresSafeArea())
    .preferredColorScheme(.dark)
    .onAppear { if current == nil { current = start.id } }
    .confirmationDialog("Delete this image?", isPresented: $confirmingDelete, titleVisibility: .visible) {
      Button("Delete", role: .destructive) { delete() }
    }
  }

  private var dateLabel: String {
    guard let record else { return "" }
    return record.date.formatted(.dateTime.month(.abbreviated).day().hour().minute())
  }

  private var title: String {
    switch record?.kind {
    case .moss: "MOSS-Image"
    case .anima: "Anima Turbo"
    case .edit: "Instruction edit"
    case .repaint: "Regional paint"
    case nil: "Image"
    }
  }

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
    ZStack {
      Palette.panel
      if let image { Image(uiImage: image).resizable().scaledToFit() }
    }
    .clipShape(.rounded(Radius.panel))
    .task(id: record.id) {
      let url = record.url
      image = await Task.detached(priority: .userInitiated) { Thumbnails.shared.image(url, maxPixels: 2048) }.value
    }
  }
}
