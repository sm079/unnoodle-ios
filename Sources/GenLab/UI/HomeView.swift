import PhotosUI
import SwiftUI

/// The home screen: the library, newest first, under a composer docked at the bottom.
struct HomeView: View {
  @State private var studio = Studio()
  @Environment(Appearance.self) private var appearance
  @State private var showingDiagnostics = false
  @State private var linkingFolder = false
  @State private var opened: HistoryRecord?
  var body: some View {
    NavigationStack {
      // The library is the base layer; it ends where the composer starts.
      VStack(spacing: 0) {
        TopBar(studio: studio, showDiagnostics: { showingDiagnostics = true }, linkFolder: { linkingFolder = true })
          .padding(.horizontal, 8)
          .padding(.bottom, 6)
        ScrollView {
          LibraryView(studio: studio, open: { opened = $0 }, linkFolder: { linkingFolder = true })
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
        }
        .scrollDismissesKeyboard(.interactively)
        // The dock floats 22 pt from the bottom edge, just above the home indicator.
        ComposerDock(studio: studio)
          .padding(.horizontal, 8)
          .padding(.top, 6)
          .padding(.bottom, 22)
      }
      .ignoresSafeArea(.container, edges: .bottom)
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
    VStack(alignment: .leading, spacing: 10) {
      if let notice = studio.notice {
        Button {
          if ModelSync.hasFolder { studio.syncModels() } else { linkFolder() }
        } label: {
          HeaderPill(symbol: "externaldrive", label: "Models", value: notice)
        }
        .buttonStyle(.plain)
      }
      if let run = studio.run {
        LiveRunCard(run: run) { studio.cancel(run.job.id) }
      }
      ForEach(Array(studio.queue.enumerated()), id: \.element.id) { i, job in
        QueuedCard(job: job, position: i + 1) { studio.cancel(job.id) }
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
    VStack(alignment: .leading, spacing: 8) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Text(title).font(.geist(17, .bold)).foregroundStyle(Palette.fg)
        Text(date.formatted(.dateTime.weekday(.abbreviated).month(.abbreviated).day()))
          .font(.geistMono(11)).foregroundStyle(Palette.muted)
        Spacer()
        Text("\(records.count)").font(.geistMono(11)).foregroundStyle(Palette.dim)
      }
      .padding(.horizontal, 4)
      .padding(.top, 6)
      Masonry(records: records, open: open)
    }
  }

  private var title: String {
    Calendar.current.isDateInToday(date) ? "Today"
      : Calendar.current.isDateInYesterday(date) ? "Yesterday"
      : date.formatted(.dateTime.month(.wide).day())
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
  var symbol: String?
  @Environment(Appearance.self) private var appearance
  var body: some View {
    HStack(spacing: 4) {
      if let symbol { Image(systemName: symbol).font(.system(size: 9, weight: .bold)) }
      Text(text).font(.geistMono(10, .semibold))
    }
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
    .padding(.vertical, 80)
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
        .padding(.horizontal, 4)
      if let log {
        ShareLink(item: log) { ChipLabel(symbol: "doc.text", title: "Export log") }
      }
    }
    .padding(8)
    .panel()
  }
}

// MARK: - Live run

/// The run in flight: the live preview at the output's shape, with progress on top.
private struct LiveRunCard: View {
  let run: LiveRun
  var stop: () -> Void
  @Environment(Appearance.self) private var appearance

  var body: some View {
    TimelineView(.periodic(from: run.started, by: 1)) { context in
      let elapsed = context.date.timeIntervalSince(run.started)
      Palette.panel
        .aspectRatio(run.aspect, contentMode: .fit)
        .frame(maxHeight: 460)
        .overlay { picture }
        .clipShape(.rounded(Radius.panel))
        .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.line))
        .overlay(alignment: .topLeading) {
          HStack(spacing: 4) {
            OverlayTag(text: status, strong: true)
            if run.update.promptCached { OverlayTag(text: "prompt cached", symbol: "bolt.fill") }
            Spacer()
            Button(action: stop) {
              HStack(spacing: 5) {
                Image(systemName: run.cancelling ? "hourglass" : "stop.fill").font(.system(size: 10, weight: .bold))
                Text(run.cancelling ? "Stopping…" : "Stop").font(.geist(12, .semibold))
              }
              .foregroundStyle(.white)
              .padding(.horizontal, 10)
              .frame(height: 30)
              .background(.ultraThinMaterial, in: .rounded(Radius.chip))
              .environment(\.colorScheme, .dark)
            }
            .buttonStyle(.plain)
            .disabled(run.cancelling)
          }
          .padding(8)
        }
        .overlay(alignment: .bottom) {
          VStack(spacing: 7) {
            HStack(spacing: 4) {
              OverlayTag(text: clock(elapsed), symbol: "clock")
              OverlayTag(text: "~" + clock(max(0, run.estimate - elapsed)) + " left")
              Spacer()
              OverlayTag(text: "\(run.seed)", symbol: "dice")
            }
            ProgressBar(fraction: fraction(elapsed), accent: appearance.accent)
          }
          .padding(8)
        }
        .frame(maxWidth: .infinity)
    }
  }

  @ViewBuilder private var picture: some View {
    if let latest = run.latest {
      Image(uiImage: latest).resizable().interpolation(.medium).scaledToFill()
        .transition(.opacity)
    } else if let preview = run.preview {
      Image(uiImage: preview).resizable().scaledToFill().blur(radius: 20).opacity(0.5)
    } else {
      TimelineView(.animation) { context in
        let t = context.date.timeIntervalSinceReferenceDate
        RadialGradient(
          colors: [appearance.accent.solid.opacity(0.22), Palette.panel],
          center: UnitPoint(x: 0.5 + 0.25 * cos(t / 2.5), y: 0.5 + 0.25 * sin(t / 3.1)), startRadius: 10, endRadius: 300)
      }
    }
  }

  private var status: String {
    switch run.update.stage {
    case "sampling" where run.update.steps > 0: "step \(run.update.step)/\(run.update.steps)"
    case "text encoder": "reading the prompt"
    case "image encoder": "reading the photo"
    case "reference": "studying the photo"
    case "decode": "finishing"
    case "sampling": "starting"
    default: "loading"
    }
  }

  private func fraction(_ elapsed: Double) -> Double {
    min(0.98, elapsed / max(run.estimate, 1))
  }

  private func clock(_ seconds: Double) -> String {
    let s = Int(seconds.rounded())
    return String(format: "%d:%02d", s / 60, s % 60)
  }
}

/// A job waiting its turn.
private struct QueuedCard: View {
  let job: Job
  let position: Int
  var remove: () -> Void

  var body: some View {
    HStack(spacing: 10) {
      ZStack {
        if let photo = job.photo {
          Image(uiImage: photo).resizable().scaledToFill()
        } else {
          Palette.chip
          Text("\(position)").font(.geistMono(14, .semibold)).foregroundStyle(Palette.fg)
        }
      }
      .frame(width: 38, height: 38)
      .clipShape(.rounded(Radius.inner))
      VStack(alignment: .leading, spacing: 2) {
        Text("queued · \(job.mode == .create ? job.model.rawValue : job.mode.title) · ~\(Int(job.estimate.rounded())) s")
          .font(.geistMono(10.5)).foregroundStyle(Palette.muted)
        Text(job.prompt).font(.geist(14, .semibold)).foregroundStyle(Palette.fg).lineLimit(1)
      }
      Spacer(minLength: 0)
      Button(action: remove) {
        Image(systemName: "xmark").font(.system(size: 12, weight: .bold)).foregroundStyle(Palette.muted)
          .frame(width: 34, height: 34).contentShape(.rect)
      }
      .buttonStyle(.plain)
    }
    .padding(6)
    .panel()
  }
}

private struct ProgressBar: View {
  var fraction: Double
  var accent: Accent
  var body: some View {
    GeometryReader { geo in
      ZStack(alignment: .leading) {
        Capsule().fill(.black.opacity(0.35))
        Capsule().fill(accent.horizontal)
          .frame(width: max(6, geo.size.width * fraction))
          .shadow(color: accent.glow.opacity(0.6), radius: 4)
      }
    }
    .frame(height: 4)
    .animation(.linear(duration: 1), value: fraction)
  }
}
