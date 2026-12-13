import SwiftUI

/// A workflow unfolded in Workflows: its row, then two subsections like Settings' sections.
/// Model files: each missing file (and free space), the progress while it downloads, and the
/// button bar (FOLDER and DOWNLOAD, or PAUSE / RESUME and cancel). About: what the workflow
/// runs, from its file, and sharing the file.
struct DownloadSection<Header: View>: View {
  @Bindable var studio: Studio
  let workflow: WorkflowFile
  let missing: [ModelFileRef]
  let header: Header
  var pickFolder: () -> Void
  @Environment(Appearance.self) private var appearance

  private var downloads: ModelDownloads { studio.downloads }
  private var active: Bool { downloads.isActive(workflow.id) }
  /// Rows: while downloading, the job's files (finished ones stay listed); else what's missing.
  private var files: [ModelFileRef] {
    guard active, let job = downloads.job(workflow.id) else { return missing }
    return job.files + missing.filter { m in !job.files.contains { $0.path == m.path } }
  }
  private var downloadable: [ModelFileRef] { missing.filter { $0.url != nil } }
  private var needed: Int64 { downloadable.reduce(0) { $0 + ($1.size ?? 0) } }
  /// Room for the files plus a little to spare.
  private var fits: Bool { ModelDownloads.freeSpace > needed + 500_000_000 }

  private var ready: Bool { missing.isEmpty && !active }

  var body: some View {
    VStack(spacing: 6) {
      header
      subhead(ready ? "checkmark" : "arrow.down", "model files", filesSummary)
      if !ready {
        VStack(spacing: 0) {
          ForEach(Array(files.enumerated()), id: \.element.path) { i, f in
            fileRow(f, divider: i < files.count - 1 || !active)
          }
          if !active { spaceRow }
        }
        .padding(.horizontal, 14)
        .panel()
        if active {
          DownloadProgressLine(downloads: downloads, workflowID: workflow.id).padding(.horizontal, 4).padding(.top, 2)
        }
        if let note = downloads.folderNotes[workflow.id] { foot(note) }
        if !active, !downloadable.isEmpty, !fits {
          foot("Free up \(ModelDownloads.gb(needed + 500_000_000 - ModelDownloads.freeSpace)), or remove another workflow's models.")
        }
        buttons.frame(height: 62)
      }
      subhead("doc.text", "about", "v\(workflow.version ?? 1) · \(sourceLabel)")
      about
    }
    .shell()
  }

  private var filesSummary: String {
    if ready { return "all on this phone" }
    if active, let p = downloads.progress(workflow.id) {
      return downloads.isPaused(workflow.id) ? "paused · \(Int(p.fraction * 100))%" : "downloading · \(Int(p.fraction * 100))%"
    }
    if !downloadable.isEmpty, downloadable.count == missing.count { return "\(ModelDownloads.gb(needed)) to download" }
    return "\(missing.count) file\(missing.count == 1 ? "" : "s") needed"
  }

  private var sourceLabel: String {
    switch workflow.source {
    case .builtIn: "built in"
    case .synced: "from the share folder"
    case .imported: "imported"
    }
  }

  /// A subsection's heading, as Settings' sections have it.
  private func subhead(_ symbol: String, _ label: String, _ value: String) -> some View {
    HStack(spacing: 10) {
      IconTile(symbol: symbol, small: true)
      LabelValue(label: label, value: value)
      Spacer()
    }
    .padding(.horizontal, 6)
    .padding(.top, 6)
  }

  // MARK: About

  private var about: some View {
    let s = workflow.settings
    return VStack(spacing: 6) {
      VStack(spacing: 0) {
        aboutRow("runs", workflow.modelName)
        aboutRow("asks for", workflow.inputsSummary)
        aboutRow("sampling", "\(s.sampler.sampler.rawValue) · \(s.sampler.steps) steps · shift \(s.sampler.shift.formatted())")
        aboutRow(
          "loras",
          s.loras.isEmpty ? "none" : s.loras.map { ComposerDock.loraName($0.file) }.joined(separator: ", "), divider: false)
      }
      .padding(.horizontal, 14)
      .panel()
      HStack(spacing: 6) {
        if let url = workflow.url {
          ShareLink(item: url) { ChipLabel(symbol: "square.and.arrow.up", title: "Share the file") }
        }
        if workflow.source == .imported {
          Button { studio.workflows.remove(workflow) } label: { ChipLabel(symbol: "trash", title: "Remove") }
            .buttonStyle(.plain)
        }
        Spacer()
      }
      .padding(.horizontal, 2)
      .padding(.bottom, 2)
    }
  }

  private func aboutRow(_ key: String, _ value: String, divider: Bool = true) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Text(key).font(.geistMono(12.5)).foregroundStyle(Palette.muted)
      Spacer(minLength: 8)
      Text(value).font(.geistMono(11.5)).foregroundStyle(Palette.fg).multilineTextAlignment(.trailing)
    }
    .padding(.vertical, 13)
    .overlay(alignment: .bottom) { if divider { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  // MARK: Rows

  private func fileRow(_ f: ModelFileRef, divider: Bool) -> some View {
    VStack(spacing: 9) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Text(f.role).font(.geistMono(12.5)).foregroundStyle(Palette.muted).lineLimit(1)
        Spacer(minLength: 8)
        value(f)
      }
      switch downloads.states[f.path] {
      case .downloading(let b), .copying(let b):
        ProgressBar(fraction: f.size.map { Double(b) / Double(max($0, 1)) } ?? 0, accent: appearance.accent)
      default: EmptyView()
      }
    }
    .padding(.vertical, 13)
    .overlay(alignment: .bottom) { if divider { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  @ViewBuilder private func value(_ f: ModelFileRef) -> some View {
    let size = f.size.map(ModelDownloads.gb)
    switch downloads.states[f.path] {
    case nil:
      if let size, f.url != nil { strong(size) } else { quiet((f.path as NSString).lastPathComponent) }
    case .waiting?: quiet([size, "waiting"].compactMap { $0 }.joined(separator: " · "))
    case .downloading(let b)?, .copying(let b)?:
      HStack(spacing: 4) {
        quiet(ModelDownloads.gb(b) + " /")
        if let size { strong(size) }
      }
    case .paused(let b)?: quiet(b > 0 ? "paused at \(ModelDownloads.gb(b))" : [size, "paused"].compactMap { $0 }.joined(separator: " · "))
    case .checking?: quiet("checking…")
    case .done(let fromFolder)?:
      HStack(spacing: 5) {
        Image(systemName: "checkmark").font(.system(size: 10, weight: .bold))
        Text(fromFolder ? "from folder · checked" : [size, "checked"].compactMap { $0 }.joined(separator: " · "))
      }
      .font(.geistMono(11.5)).foregroundStyle(Palette.muted)
    case .failed(let message)?:
      HStack(spacing: 8) {
        Text(message).font(.geistMono(11.5)).foregroundStyle(Palette.danger).lineLimit(1)
        if f.url != nil {
          Button { downloads.retry(f.path) } label: { ChipLabel(symbol: "arrow.clockwise", title: "Retry", on: true) }
            .buttonStyle(.plain)
        }
      }
    }
  }

  private var spaceRow: some View {
    let free = ModelDownloads.freeSpace
    return HStack(alignment: .firstTextBaseline, spacing: 10) {
      Text("space").font(.geistMono(12.5)).foregroundStyle(Palette.muted)
      Spacer(minLength: 8)
      Text(fits || downloadable.isEmpty ? "\(ModelDownloads.gb(free)) free" : "\(ModelDownloads.gb(free)) free · needs \(ModelDownloads.gb(needed))")
        .font(.geistMono(11.5)).foregroundStyle(fits || downloadable.isEmpty ? Palette.muted : Palette.danger)
    }
    .padding(.vertical, 13)
  }

  private func strong(_ text: String) -> some View { Text(text).font(.geist(14, .semibold)).foregroundStyle(Palette.fg) }
  private func quiet(_ text: String) -> some View { Text(text).font(.geistMono(11.5)).foregroundStyle(Palette.muted).lineLimit(1) }
  private func foot(_ text: String) -> some View {
    Text(text).font(.geistMono(11)).foregroundStyle(Palette.muted).frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 8)
  }

  // MARK: Buttons

  @ViewBuilder private var buttons: some View {
    HStack(spacing: 6) {
      if active {
        if downloads.isPaused(workflow.id) {
          Button { downloads.resume(workflow.id) } label: { face("RESUME", left) }
            .buttonStyle(RaisedButtonStyle(accent: appearance.accent))
        } else {
          Button { downloads.pause(workflow.id) } label: { face("PAUSE", "picks up where it stopped", dark: true) }
            .buttonStyle(RaisedButtonStyle(accent: appearance.accent, dark: true))
        }
        Button { downloads.cancel(workflow.id) } label: {
          Image(systemName: "xmark").font(.system(size: 16, weight: .bold))
        }
        .buttonStyle(RaisedButtonStyle(accent: appearance.accent, dark: true))
        .frame(width: 62)
      } else if downloadable.isEmpty {
        // Nothing to download (the files aren't hosted anywhere): only a folder can bring them.
        Button(action: pickFolder) { face("FOLDER", "pick the folder that has these files", dark: true) }
          .buttonStyle(RaisedButtonStyle(accent: appearance.accent, dark: true))
      } else {
        Button(action: pickFolder) { face("FOLDER", "I have them", dark: true) }
          .buttonStyle(RaisedButtonStyle(accent: appearance.accent, dark: true))
          .frame(width: 150)
        Button {
          studio.select(workflow)
          downloads.start(workflow.id, files: missing)
        } label: {
          face("DOWNLOAD", !fits ? "not enough space" : "\(ModelDownloads.gb(needed)) · \(host)")
        }
        .buttonStyle(RaisedButtonStyle(accent: appearance.accent, shine: false))
        .disabled(!fits)
        .opacity(!fits ? 0.55 : 1)
      }
    }
  }

  private var left: String {
    guard let p = downloads.progress(workflow.id) else { return "" }
    return "\(ModelDownloads.gb(p.total - p.done)) left"
  }
  private var host: String {
    let h = downloadable.first?.url?.host() ?? "the web"
    return h.replacingOccurrences(of: "www.", with: "").replacingOccurrences(of: ".co", with: "")
  }

  private func face(_ title: String, _ subtitle: String, dark: Bool = false) -> some View {
    VStack(spacing: 5) {
      Text(title).font(.geist(15, .heavy)).tracking(1.1)
      Text(subtitle).font(.geist(12, .semibold)).opacity(dark ? 1 : 0.75).foregroundStyle(dark ? Palette.muted : appearance.accent.ink)
        .lineLimit(1)
    }
  }
}

/// "6.1 / 15.5 GB · 39%   48 MB/s · ~3 min", over the lemon line.
struct DownloadProgressLine: View {
  let downloads: ModelDownloads
  let workflowID: String
  @Environment(Appearance.self) private var appearance

  var body: some View {
    if let p = downloads.progress(workflowID) {
      VStack(spacing: 7) {
        HStack {
          Text("\(ModelDownloads.gb(p.done)) / \(ModelDownloads.gb(p.total)) · \(Int(p.fraction * 100))%")
          Spacer()
          Text(downloads.isPaused(workflowID) ? "paused" : rate)
        }
        .font(.geistMono(10.5)).foregroundStyle(Palette.muted)
        ProgressBar(fraction: p.fraction, accent: appearance.accent)
      }
    }
  }

  private var rate: String {
    guard downloads.speed > 1 else { return "starting…" }
    let mbs = String(format: "%.0f MB/s", downloads.speed / 1e6)
    guard let s = downloads.secondsLeft(workflowID) else { return mbs }
    return mbs + " · " + (s < 60 ? "<1 min" : "~\(Int((s / 60).rounded(.up))) min")
  }
}

/// A small version of the progress ring, for a row.
struct MiniRing: View {
  var fraction: Double
  var accent: Accent
  var body: some View {
    ZStack {
      Circle().stroke(.white.opacity(0.08), lineWidth: 3.5)
      Circle().trim(from: 0, to: max(0.001, fraction))
        .stroke(
          AngularGradient(stops: accent.stops, center: .center, startAngle: .degrees(0), endAngle: .degrees(360 * max(fraction, 0.01))),
          style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
        .rotationEffect(.degrees(-90))
        .shadow(color: accent.glow, radius: 4)
    }
    .frame(width: 28, height: 28)
    .padding(.horizontal, 4)
    .animation(.spring(response: 0.6, dampingFraction: 0.8), value: fraction)
  }
}
