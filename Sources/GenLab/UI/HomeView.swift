import PhotosUI
import SwiftUI

/// The home screen: the gallery as the page (with the name as a large title that scrolls
/// away), search and settings floating at the top, the composer docked at the bottom.
struct HomeView: View {
  @State private var studio = Studio()
  @Environment(Appearance.self) private var appearance
  @State private var showingSettings = false
  @State private var showingWorkflows = false
  @State private var linkingFolder = false
  @State private var opened: HistoryRecord?
  @State private var searchOpen = false
  @State private var composerHidden = false
  @State private var newProject = false
  @State private var projectName = ""
  @FocusState private var searchFocused: Bool

  private var filtering: Bool { searchOpen || !studio.tokens.isEmpty }

  var body: some View {
    NavigationStack {
      VStack(spacing: 0) {
        if filtering { searchArea.padding(.horizontal, 8).padding(.bottom, 4) }
        ScrollView {
          VStack(alignment: .leading, spacing: 10) {
            if !filtering { header }
            LibraryView(studio: studio, open: { opened = $0 }, linkFolder: { linkingFolder = true })
          }
          .padding(.horizontal, 8)
          .padding(.top, 4)
          .padding(.bottom, 24)
        }
        .scrollDismissesKeyboard(.interactively)
        // Tapping the gallery puts the keyboard away.
        .simultaneousGesture(TapGesture().onEnded { hideKeyboard() })
        // Fade out above the composer instead of ending on a hard line. An overlay, not a
        // mask: a mask makes the whole scrolling gallery render offscreen every frame.
        .overlay(alignment: .bottom) {
          LinearGradient(colors: [Palette.screen.opacity(0), Palette.screen], startPoint: .top, endPoint: .bottom)
            .frame(height: 30)
            .allowsHitTesting(false)
        }
        .overlay(alignment: .topTrailing) {
          if !filtering { floatingButtons.padding(.trailing, 12).padding(.top, 6) }
        }
        if !searchFocused {
          // The dock floats 22 pt from the bottom edge, just above the home indicator.
          // Swipe it down to see only the gallery; the pill brings it back.
          Group {
            if composerHidden {
              Button { withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) { composerHidden = false } } label: {
                ComposerPill(studio: studio)
              }
              .buttonStyle(.plain)
            } else {
              ComposerDock(
                studio: studio, showWorkflows: { showingWorkflows = true }, linkFolder: { linkingFolder = true },
                hide: { withAnimation(.spring(response: 0.4, dampingFraction: 0.85)) { composerHidden = true } })
            }
          }
          .padding(.horizontal, 8)
          .padding(.top, 4)
          .padding(.bottom, 22)
          .transition(.move(edge: .bottom).combined(with: .opacity))
        }
      }
      .ignoresSafeArea(.container, edges: .bottom)
      .background(Palette.screen.ignoresSafeArea())
      .toolbar(.hidden, for: .navigationBar)
      .navigationDestination(isPresented: $showingSettings) { SettingsView(studio: studio) }
      .navigationDestination(isPresented: $showingWorkflows) { WorkflowsView(studio: studio) }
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
      .alert("New project", isPresented: $newProject) {
        TextField("Name", text: $projectName)
        Button("Create") {
          let name = projectName.trimmingCharacters(in: .whitespaces)
          if !name.isEmpty { studio.tags.currentProject = name }
          projectName = ""
        }
        Button("Cancel", role: .cancel) { projectName = "" }
      } message: {
        Text("New results will be tagged with it.")
      }
      .onAppear(perform: studio.syncModels)
    }
    .tint(appearance.accent.solid)
    .preferredColorScheme(.dark)
  }

  // MARK: Title

  /// The mark and name as a large title, the count and project, then the saved views.
  private var header: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack(spacing: 12) {
        NoodleMark(size: 48)
        VStack(alignment: .leading, spacing: 4) {
          Text("unnoodle").font(.geist(30, .bold)).tracking(-1.2).foregroundStyle(Palette.fg)
          Menu {
            let projects = Array(Set(studio.history.records.flatMap(\.projects))).sorted()
            Picker("Project for new results", selection: Binding(get: { studio.tags.currentProject }, set: { studio.tags.currentProject = $0 })) {
              Text("No project").tag(String?.none)
              ForEach(projects, id: \.self) { Text($0).tag(Optional($0)) }
            }
            Button("New project…", systemImage: "plus") { newProject = true }
          } label: {
            HStack(spacing: 4) {
              Text("\(studio.history.records.count) items")
              if let p = studio.tags.currentProject { Text("· project: \(p)") }
              Image(systemName: "chevron.down").font(.system(size: 8, weight: .bold))
            }
            .font(.geistMono(11.5))
            .foregroundStyle(Palette.muted)
          }
        }
        Spacer()
      }
      .padding(.top, 2)
      .padding(.trailing, 100)  // room for the floating buttons
      ScrollView(.horizontal, showsIndicators: false) {
        HStack(spacing: 6) {
          TagPill(text: "All", color: nil, count: studio.history.records.count)
          ForEach(studio.tags.views) { view in
            Button { studio.tokens = view.tokens } label: {
              TagPill(text: view.name, label: "view", color: view.tokens.first.flatMap(tokenColor), count: studio.history.records.filter { $0.matches(all: view.tokens) }.count)
            }
            .buttonStyle(.plain)
            .contextMenu {
              Button("Delete view", systemImage: "trash", role: .destructive) { studio.tags.delete(view: view) }
            }
          }
        }
      }
      .padding(.horizontal, 2)
    }
    .padding(.horizontal, 6)
    .padding(.bottom, 4)
  }

  private var floatingButtons: some View {
    HStack(spacing: 6) {
      Button {
        searchOpen = true
        searchFocused = true
      } label: { GlassIcon(symbol: "magnifyingglass") }
      Button { showingSettings = true } label: { GlassIcon(symbol: "gearshape") }
    }
    .buttonStyle(.plain)
  }

  // MARK: Search

  private var searchArea: some View {
    VStack(spacing: 6) {
      HStack(spacing: 6) {
        SearchField(
          tokens: studio.tokens, text: $studio.searchText, placeholder: "Search prompts and tags", color: tokenColor,
          remove: studio.removeToken, focus: $searchFocused)
        if searchFocused {
          Button("Done") {
            searchFocused = false
            if studio.tokens.isEmpty, studio.searchText.isEmpty { searchOpen = false }
          }
          .font(.geist(15, .semibold))
          .foregroundStyle(appearance.accent.solid)
        } else {
          if !studio.tokens.isEmpty, !studio.tags.views.contains(where: { $0.tokens == studio.tokens }) {
            Button(action: studio.saveView) { GlassIcon(symbol: "bookmark") }.buttonStyle(.plain)
          }
          Button {
            studio.tokens = []
            studio.searchText = ""
            searchOpen = false
          } label: { GlassIcon(symbol: "xmark") }
          .buttonStyle(.plain)
        }
      }
      if searchFocused || !studio.searchText.isEmpty {
        SuggestionRow(items: studio.suggestions, color: tokenColor) { studio.addToken($0) }
      }
    }
    .onSubmit {
      let text = studio.searchText.trimmingCharacters(in: .whitespaces)
      if !text.isEmpty { studio.addToken(TagToken(kind: .prompt, value: text.lowercased())) }
    }
  }

  private func tokenColor(_ t: TagToken) -> Color? { Color(hexString: studio.tags.color(for: t)) }
}

// MARK: - Library

private struct LibraryView: View {
  @Bindable var studio: Studio
  var open: (HistoryRecord) -> Void
  var linkFolder: () -> Void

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
      // Separate views, so a progress update redraws the run card, not the whole gallery.
      RunSection(studio: studio)
      DaysSection(studio: studio, open: open)
    }
  }
}

/// The run in flight, the queue and the last failure.
private struct RunSection: View {
  @Bindable var studio: Studio
  var body: some View {
    // Newest first, like the gallery: jobs still to come on top (the latest queued first),
    // then the one running, then the results.
    ForEach(Array(studio.queue.enumerated()).reversed(), id: \.element.id) { i, job in
      QueuedCard(job: job, position: i + 1) { studio.cancel(job.id) }
    }
    if let run = studio.run {
      LiveRunCard(run: run) { studio.cancel(run.job.id) }
    }
    if let failure = studio.failure {
      FailureCard(message: failure, log: studio.lastLog) { studio.failure = nil }
    }
  }
}

/// The filtered results, by day.
private struct DaysSection: View {
  @Bindable var studio: Studio
  var open: (HistoryRecord) -> Void

  private var days: [(date: Date, records: [HistoryRecord])] {
    let calendar = Calendar.current
    var groups: [(Date, [HistoryRecord])] = []
    for record in studio.filtered {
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
    let days = days
    if days.isEmpty {
      if studio.tokens.isEmpty {
        if studio.history.records.isEmpty { EmptyLibrary() }
      } else {
        Text("Nothing matches.").font(.geist(14)).foregroundStyle(Palette.muted).frame(maxWidth: .infinity).padding(.vertical, 60)
      }
    }
    ForEach(days, id: \.date) { day in
      DaySection(date: day.date, records: day.records, open: open)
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
        // The workflow's name, one line; it drifts when it doesn't fit.
        ViewThatFits(in: .horizontal) {
          Text(record.workflowTag).font(.geist(10.5, .semibold)).lineLimit(1).fixedSize()
          MarqueeText(text: record.workflowTag, font: .geist(10.5, .semibold))
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 7)
        .padding(.vertical, 4)
        .background(.ultraThinMaterial.opacity(0.9), in: .rounded(Radius.tag))
        .environment(\.colorScheme, .dark)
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
  var color: Color?
  @Environment(Appearance.self) private var appearance
  var body: some View {
    HStack(spacing: 4) {
      if let symbol { Image(systemName: symbol).font(.system(size: 9, weight: .bold)) }
      Text(text).font(.geistMono(10, .semibold))
    }
    .foregroundStyle(color ?? (strong ? appearance.accent.solid : .white))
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
      Text("Write a prompt below and press Queue.").font(.geist(13)).foregroundStyle(Palette.muted)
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
      Image(uiImage: latest).resizable().interpolation(.medium).scaledToFit()
        .transition(.opacity)
    } else if let preview = run.preview {
      Image(uiImage: preview).resizable().scaledToFit().blur(radius: 20).opacity(0.5)
    } else {
      // Static on purpose: continuous animation here competed with the model for the GPU.
      RadialGradient(colors: [appearance.accent.solid.opacity(0.2), Palette.panel], center: .center, startRadius: 10, endRadius: 300)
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
        Text("queued · \(job.workflow.name) · ~\(Int(job.estimate.rounded())) s")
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

/// Puts the keyboard away, whichever field has it.
@MainActor func hideKeyboard() {
  UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
}

/// The composer when hidden: one line with the workflow and the start of the prompt.
private struct ComposerPill: View {
  @Bindable var studio: Studio
  var body: some View {
    HStack(spacing: 10) {
      if let wf = studio.workflow { WorkflowIcon(workflow: wf, size: 30) }
      Text(studio.prompt.isEmpty ? "Write a prompt…" : studio.prompt)
        .font(.geist(14)).foregroundStyle(studio.prompt.isEmpty ? Palette.muted : Palette.fg).lineLimit(1)
      Spacer(minLength: 4)
      if studio.running { ProgressView().controlSize(.small).tint(Palette.muted) }
      Image(systemName: "chevron.up").font(.system(size: 13, weight: .bold)).foregroundStyle(Palette.muted)
    }
    .padding(.leading, 7)
    .padding(.trailing, 14)
    .frame(height: 46)
    .background(.ultraThinMaterial, in: .rounded(Radius.panel))
    .overlay(RoundedRectangle(cornerRadius: Radius.panel, style: .continuous).strokeBorder(Palette.line2))
    .environment(\.colorScheme, .dark)
    .contentShape(.rounded(Radius.panel))
  }
}
