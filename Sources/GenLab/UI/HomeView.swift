import PhotosUI
import SwiftUI

/// The home screen: the library, newest first, under a composer docked at the bottom.
struct HomeView: View {
  @State private var studio = Studio()
  @Environment(Appearance.self) private var appearance
  @State private var showingDiagnostics = false
  @State private var linkingFolder = false
  @State private var opened: HistoryRecord?
  @State private var dockHeight: CGFloat = 0

  var body: some View {
    NavigationStack {
      ZStack(alignment: .bottom) {
        ScrollView {
          LibraryView(studio: studio, open: { opened = $0 }, linkFolder: { linkingFolder = true })
            .padding(.horizontal, 8)
            .padding(.top, 4)
            .padding(.bottom, 12)
        }
        .scrollDismissesKeyboard(.interactively)
        .contentMargins(.bottom, max(0, dockHeight - 12), for: .scrollContent)
        .safeAreaInset(edge: .top, spacing: 0) {
          TopBar(studio: studio, showDiagnostics: { showingDiagnostics = true }, linkFolder: { linkingFolder = true })
            .padding(.horizontal, 8)
            .padding(.bottom, 6)
            .background(Palette.screen.opacity(0.92).ignoresSafeArea(edges: .top))
        }
        // The dock floats 22 pt from the bottom edge, just above the home indicator.
        ComposerDock(studio: studio)
          .padding(.horizontal, 8)
          .padding(.bottom, 22)
          .background {
            GeometryReader { geo in
              Color.clear
                .onAppear { dockHeight = geo.size.height }
                .onChange(of: geo.size.height) { _, h in dockHeight = h }
            }
          }
          .ignoresSafeArea(.container, edges: .bottom)
      }
      .background(Palette.screen.ignoresSafeArea())
      .toolbar(.hidden, for: .navigationBar)
      .navigationDestination(isPresented: $showingDiagnostics) {
        DiagnosticsView()
          .toolbar(.visible, for: .navigationBar)
          .preferredColorScheme(.dark)
      }
      .fileImporter(isPresented: $linkingFolder, allowedContentTypes: [.folder]) { result in
        if case .success(let folder) = result {
          do {
            try ModelSync.remember(folder: folder)
            studio.syncModels()
          } catch {
            studio.notice = "Could not link that folder: \(error.localizedDescription)"
          }
        }
      }
      .fullScreenCover(item: $opened) { record in
        ResultView(studio: studio, start: record)
      }
      .onAppear(perform: studio.syncModels)
    }
    .tint(appearance.accent.solid)
    .preferredColorScheme(.dark)
  }
}

// MARK: - Top bar

private struct TopBar: View {
  @Bindable var studio: Studio
  var showDiagnostics: () -> Void
  var linkFolder: () -> Void
  @Environment(Appearance.self) private var appearance

  var body: some View {
    @Bindable var appearance = appearance
    HStack(spacing: 6) {
      HeaderPill(symbol: "flask", label: "unnoodle", value: "Library")
      Menu {
        Picker("Show", selection: $studio.filter) {
          ForEach(LibraryFilter.allCases) { Text($0.title).tag($0) }
        }
      } label: {
        SquareIcon(
          symbol: "square.grid.2x2",
          tint: studio.filter == .all ? Palette.fg : appearance.accent.solid)
      }
      Menu {
        Section("Models") {
          Button("Link share folder…", systemImage: "folder.badge.plus", action: linkFolder)
          Button("Sync models now", systemImage: "arrow.triangle.2.circlepath") { studio.syncModels() }
            .disabled(!ModelSync.hasFolder)
        }
        Button("Diagnostics", systemImage: "stethoscope", action: showDiagnostics)
        if let log = studio.lastLog {
          ShareLink(item: log) { Label("Export last log", systemImage: "doc.text") }
        }
        Picker(selection: $appearance.accent) {
          ForEach(Accent.allCases) { Text($0.name).tag($0) }
        } label: {
          Label("Accent", systemImage: "paintpalette")
        }
        .pickerStyle(.menu)
      } label: {
        SquareIcon(symbol: "ellipsis")
      }
      .disabled(studio.running)
    }
  }
}

// MARK: - Library

private struct LibraryView: View {
  @Bindable var studio: Studio
  var open: (HistoryRecord) -> Void
  var linkFolder: () -> Void
  @Environment(Appearance.self) private var appearance

  private var days: [(date: Date, records: [HistoryRecord])] {
    let records = studio.history.records.filter(studio.filter.includes)
    let calendar = Calendar.current
    var groups: [(Date, [HistoryRecord])] = []
    for record in records {
      let day = calendar.startOfDay(for: record.date)
      if let last = groups.last, last.0 == day {
        groups[groups.count - 1].1.append(record)
      } else {
        groups.append((day, [record]))
      }
    }
    return groups
  }

  var body: some View {
    VStack(spacing: 8) {
      if let notice = studio.notice {
        Button {
          if ModelSync.hasFolder { studio.syncModels() } else { linkFolder() }
        } label: {
          HeaderPill(symbol: "externaldrive", label: "Models", value: notice)
        }
        .buttonStyle(.plain)
      }
      if studio.run != nil {
        LiveRunCard(studio: studio)
      }
      if let failure = studio.failure {
        FailureCard(message: failure, log: studio.lastLog) { studio.failure = nil }
      }
      let days = days
      if days.isEmpty, studio.run == nil {
        EmptyLibrary()
      }
      ForEach(days, id: \.date) { day in
        DaySection(date: day.date, records: day.records, open: open)
      }
    }
  }
}

private struct DaySection: View {
  let date: Date
  let records: [HistoryRecord]
  var open: (HistoryRecord) -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(spacing: 10) {
        IconTile(symbol: "photo", small: true)
        LabelValue(label: date.formatted(.dateTime.weekday(.abbreviated).month(.abbreviated).day()), value: title)
        Spacer()
      }
      .padding(.horizontal, 6)
      .padding(.top, 4)
      Masonry(records: records, open: open)
    }
    .shell()
  }

  private var title: String {
    let name =
      Calendar.current.isDateInToday(date) ? "Today"
      : Calendar.current.isDateInYesterday(date) ? "Yesterday"
      : date.formatted(.dateTime.month(.wide).day())
    return "\(name) · \(records.count) image\(records.count == 1 ? "" : "s")"
  }
}

/// Two columns, each image at its own aspect ratio, filled shortest column first.
private struct Masonry: View {
  let records: [HistoryRecord]
  var open: (HistoryRecord) -> Void

  var body: some View {
    let columns = split()
    HStack(alignment: .top, spacing: 6) {
      ForEach(0..<2, id: \.self) { c in
        VStack(spacing: 6) {
          ForEach(columns[c]) { record in
            Thumb(record: record).onTapGesture { open(record) }
          }
        }
      }
    }
  }

  private func split() -> [[HistoryRecord]] {
    var columns: [[HistoryRecord]] = [[], []]
    var heights: [Double] = [0, 0]
    for record in records {
      let ratio = record.width > 0 ? Double(record.height) / Double(record.width) : 1
      let c = heights[0] <= heights[1] ? 0 : 1
      columns[c].append(record)
      heights[c] += ratio
    }
    return columns
  }
}

private struct Thumb: View {
  let record: HistoryRecord
  @State private var image: UIImage?

  var body: some View {
    let ratio = record.width > 0 ? CGFloat(record.width) / CGFloat(record.height) : 1
    Palette.panel
      .aspectRatio(ratio, contentMode: .fit)
      .overlay {
        if let image { Image(uiImage: image).resizable().scaledToFill() }
      }
      .clipShape(.rounded(Radius.panel))
      .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.line))
      .overlay(alignment: .bottomLeading) {
        HStack(spacing: 4) {
          OverlayTag(text: record.kindLabel, strong: true)
          if let seconds = record.seconds { OverlayTag(text: "\(Int(seconds.rounded())) s") }
        }
        .padding(7)
      }
      .contentShape(.rounded(Radius.panel))
      .task(id: record.id) {
        let url = record.url
        image = await Task.detached(priority: .utility) { Thumbnails.shared.image(url) }.value
      }
  }
}

private struct OverlayTag: View {
  let text: String
  var strong = false
  @Environment(Appearance.self) private var appearance
  var body: some View {
    Text(text)
      .font(.geistMono(10, .semibold))
      .foregroundStyle(strong ? appearance.accent.solid : .white)
      .padding(.horizontal, 6)
      .padding(.vertical, 4)
      .background(.ultraThinMaterial.opacity(0.9), in: .rounded(Radius.tag))
      .environment(\.colorScheme, .dark)
  }
}

private struct EmptyLibrary: View {
  var body: some View {
    VStack(spacing: 12) {
      IconTile(symbol: "sparkles")
      Text("Your images will appear here").font(.geist(15, .semibold)).foregroundStyle(Palette.fg)
      Text("Write a prompt below and press Generate.").font(.geist(13)).foregroundStyle(Palette.muted)
    }
    .frame(maxWidth: .infinity)
    .padding(.vertical, 48)
    .shell()
  }
}

private struct FailureCard: View {
  let message: String
  let log: URL?
  var dismiss: () -> Void
  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack(spacing: 10) {
        IconTile(symbol: "exclamationmark.triangle", small: true)
        LabelValue(label: "Run failed", value: "Something went wrong")
        Spacer()
        Button(action: dismiss) { Image(systemName: "xmark").font(.system(size: 13, weight: .bold)) }
          .buttonStyle(.plain).foregroundStyle(Palette.muted).padding(8)
      }
      Text(message).font(.geistMono(12)).foregroundStyle(Palette.danger).textSelection(.enabled)
        .padding(.horizontal, 6)
      if let log {
        ShareLink(item: log) { ChipLabel(symbol: "doc.text", title: "Export log") }
          .padding(.horizontal, 4)
      }
    }
    .padding(.bottom, 4)
    .shell()
  }
}

// MARK: - Live run

private struct LiveRunCard: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance

  var body: some View {
    if let run = studio.run {
      TimelineView(.periodic(from: run.started, by: 1)) { context in
        let elapsed = context.date.timeIntervalSince(run.started)
        VStack(spacing: 6) {
          ZStack {
            backdrop(run)
            VStack(spacing: 10) {
              ZStack {
                ProgressRing(fraction: fraction(run, elapsed: elapsed), accent: appearance.accent)
                  .frame(width: 150, height: 150)
                VStack(spacing: 2) {
                  if run.update.steps > 0, run.update.stage == "sampling" {
                    HStack(alignment: .firstTextBaseline, spacing: 2) {
                      Text("\(run.update.step)").font(.geist(46, .bold)).tracking(-2)
                      Text("/\(run.update.steps)").font(.geistMono(16)).foregroundStyle(Palette.muted)
                    }
                    Text("step").font(.geistMono(10.5)).foregroundStyle(Palette.muted)
                  } else {
                    Text(stageTitle(run)).font(.geist(15, .semibold)).multilineTextAlignment(.center)
                  }
                }
                .foregroundStyle(Palette.fg)
              }
              if run.cancelling {
                Text("Stopping after this step…").font(.geist(12, .medium)).foregroundStyle(Palette.muted)
              }
            }
          }
          .frame(height: 280)
          .frame(maxWidth: .infinity)
          .clipShape(.rounded(Radius.panel))
          .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.line))

          HStack(spacing: 6) {
            stat("clock", "Elapsed", clock(elapsed))
            stat("hourglass", "Left", "~" + clock(max(0, run.estimate - elapsed)))
            stat("dice", "Seed", "\(run.seed)")
          }
        }
        .shell()
      }
    }
  }

  @ViewBuilder private func backdrop(_ run: LiveRun) -> some View {
    if let preview = run.preview {
      Image(uiImage: preview).resizable().scaledToFill().blur(radius: 26).opacity(0.55).scaleEffect(1.25)
    } else {
      TimelineView(.animation) { context in
        let t = context.date.timeIntervalSinceReferenceDate
        RadialGradient(
          colors: [appearance.accent.solid.opacity(0.35), Palette.panel],
          center: UnitPoint(x: 0.5 + 0.2 * cos(t / 3), y: 0.5 + 0.2 * sin(t / 4)), startRadius: 10, endRadius: 260)
      }
    }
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

  private func fraction(_ run: LiveRun, elapsed: Double) -> Double {
    if run.update.stage == "sampling", run.update.steps > 0 {
      return Double(run.update.step) / Double(run.update.steps)
    }
    return min(0.95, elapsed / max(run.estimate, 1)) * 0.25
  }

  private func stageTitle(_ run: LiveRun) -> String {
    switch run.update.stage {
    case "text encoder": "Reading\nthe prompt"
    case "image encoder": "Reading\nthe photo"
    case "reference": "Studying\nthe photo"
    case "decode": "Finishing"
    case "sampling": "Starting"
    default: "Loading"
    }
  }

  private func clock(_ seconds: Double) -> String {
    let s = Int(seconds.rounded())
    return String(format: "%d:%02d", s / 60, s % 60)
  }
}
