import SwiftUI
import UniformTypeIdentifiers

/// Every workflow the app has, as files: search by name or tag, tap to use. Workflows
/// arrive from the share folder or by import; the app never edits them.
struct WorkflowsView: View {
  @Bindable var studio: Studio
  @Environment(\.dismiss) private var dismiss
  @Environment(Appearance.self) private var appearance
  @State private var tokens: [TagToken] = []
  @State private var text = ""
  @State private var importing = false
  @State private var importError: String?
  @State private var info: WorkflowFile?
  @FocusState private var searching: Bool

  private var library: WorkflowLibrary { studio.workflows }

  private var shown: [WorkflowFile] {
    let q = text.trimmingCharacters(in: .whitespaces).lowercased()
    return library.all.filter { wf in
      tokens.allSatisfy { t in wf.tags.contains { $0.lowercased() == t.value.lowercased() } }
        && (q.isEmpty || wf.name.lowercased().contains(q) || wf.tags.contains { $0.lowercased().contains(q) })
    }
  }

  private var suggestions: [(token: TagToken, count: Int)] {
    let q = text.trimmingCharacters(in: .whitespaces).lowercased()
    var counts: [String: Int] = [:]
    for wf in shown { for tag in wf.tags { counts[tag, default: 0] += 1 } }
    return counts.filter { tag, _ in
      !tokens.contains { $0.value == tag } && (q.isEmpty || tag.lowercased().contains(q))
    }
    .sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
    .map { (TagToken(kind: .tag, value: $0.key), $0.value) }
  }

  private func tagColor(_ token: TagToken) -> Color? {
    library.all.lazy.compactMap { $0.color(forTag: token.value) }.first
  }

  var body: some View {
    VStack(spacing: 8) {
      HStack(spacing: 6) {
        Button { dismiss() } label: { SquareIcon(symbol: "chevron.left") }.buttonStyle(.plain)
        HeaderPill(symbol: "square.stack.3d.up", label: "unnoodle", value: "Workflows · \(library.all.count)")
      }
      SearchField(
        tokens: tokens, text: $text, placeholder: "Search workflows", color: tagColor,
        remove: { t in tokens.removeAll { $0 == t } }, focus: $searching)
      if !suggestions.isEmpty {
        SuggestionRow(items: suggestions, color: tagColor) { t in
          tokens.append(t)
          text = ""
        }
      }
      ScrollView {
        VStack(spacing: 6) {
          ForEach(shown) { wf in row(wf) }
          if shown.isEmpty {
            Text("No workflows match.").font(.geist(13)).foregroundStyle(Palette.muted).padding(.vertical, 30)
          }
          HStack(spacing: 6) {
            Button { importing = true } label: { ChipLabel(symbol: "square.and.arrow.down", title: "Import file") }
              .buttonStyle(.plain)
            Spacer()
          }
          .padding(.top, 4)
          Text("Workflows are text files (name.workflow.json). Put them in workflows/ in your share folder, or import one. Change a file and the app picks up the new version.")
            .font(.geist(12)).foregroundStyle(Palette.dim).frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 4)
          if let importError {
            Text(importError).font(.geistMono(11)).foregroundStyle(Palette.danger).frame(maxWidth: .infinity, alignment: .leading)
          }
          ForEach(library.problems, id: \.self) { problem in
            Text(problem).font(.geistMono(11)).foregroundStyle(Palette.danger).frame(maxWidth: .infinity, alignment: .leading)
          }
        }
        .padding(.bottom, 30)
      }
      .scrollIndicators(.hidden)
      .scrollDismissesKeyboard(.interactively)
    }
    .padding(.horizontal, 8)
    .background(Palette.screen.ignoresSafeArea())
    .toolbar(.hidden, for: .navigationBar)
    .navigationDestination(item: $info) { wf in WorkflowInfoView(studio: studio, workflow: wf) }
    .fileImporter(isPresented: $importing, allowedContentTypes: [.json, .data]) { result in
      switch result {
      case .success(let url):
        do {
          try library.importFile(url)
          importError = nil
        } catch {
          importError = "Could not import \(url.lastPathComponent): \(error.localizedDescription)"
        }
      case .failure(let error):
        importError = error.localizedDescription
      }
    }
  }

  private func row(_ wf: WorkflowFile) -> some View {
    let on = wf.id == studio.selectedID
    let missing = !wf.missingFiles.isEmpty
    return HStack(spacing: 12) {
      WorkflowIcon(workflow: wf, size: 38)
      VStack(alignment: .leading, spacing: 5) {
        Text(wf.name).font(.geist(15, .semibold)).foregroundStyle(Palette.fg).lineLimit(1)
        ScrollView(.horizontal, showsIndicators: false) {
          HStack(spacing: 4) {
            ForEach(wf.tags, id: \.self) { tag in TagPill(text: tag, color: wf.color(forTag: tag), small: true) }
          }
        }
      }
      Spacer(minLength: 4)
      VStack(alignment: .trailing, spacing: 3) {
        Text("v\(wf.version ?? 1)").font(.geistMono(11, .semibold)).foregroundStyle(Palette.fg)
        Text(missing ? "model missing" : dateLabel(wf)).font(.geistMono(10)).foregroundStyle(missing ? Palette.danger : Palette.muted)
      }
      Menu {
        Button("Info", systemImage: "info.circle") { info = wf }
        if let url = wf.url { ShareLink(item: url) { Label("Share file", systemImage: "square.and.arrow.up") } }
        if wf.source == .imported {
          Button("Remove", systemImage: "trash", role: .destructive) { library.remove(wf) }
        }
      } label: {
        Image(systemName: "ellipsis").font(.system(size: 15, weight: .semibold)).foregroundStyle(Palette.muted)
          .frame(width: 30, height: 40).contentShape(.rect)
      }
    }
    .padding(10)
    .panel(outline: on ? appearance.accent.line : Palette.line)
    .background(RoundedRectangle(cornerRadius: Radius.panel + 4, style: .continuous).fill(on ? appearance.accent.ring : .clear).padding(-4))
    .opacity(missing ? 0.6 : 1)
    .contentShape(.rounded(Radius.panel))
    .onTapGesture {
      studio.select(wf)
      dismiss()
    }
  }

  private func dateLabel(_ wf: WorkflowFile) -> String {
    switch wf.source {
    case .builtIn: return "built in"
    case .synced, .imported:
      guard let d = wf.modified else { return wf.source == .synced ? "synced" : "imported" }
      return Calendar.current.isDateInToday(d) ? "today " + d.formatted(.dateTime.hour().minute())
        : d.formatted(.dateTime.month(.abbreviated).day())
    }
  }
}

/// A workflow, read-only: everything comes from its file.
struct WorkflowInfoView: View {
  @Bindable var studio: Studio
  let workflow: WorkflowFile
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    let s = workflow.settings
    VStack(spacing: 8) {
      HStack(spacing: 6) {
        Button { dismiss() } label: { SquareIcon(symbol: "chevron.left") }.buttonStyle(.plain)
        HStack(spacing: 10) {
          WorkflowIcon(workflow: workflow, size: 38)
          VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 4) {
              ForEach(workflow.tags, id: \.self) { TagPill(text: $0, color: workflow.color(forTag: $0), small: true) }
            }
            Text(workflow.name).font(.geist(14, .semibold)).foregroundStyle(Palette.fg)
          }
          Spacer(minLength: 0)
        }
        .padding(6)
        .panel()
      }
      ScrollView {
        VStack(spacing: 8) {
          section("doc.text", "From file", workflow.url?.lastPathComponent ?? "\(workflow.id).json") {
            row("version") { value("v\(workflow.version ?? 1)") }
            row("source", divider: false) {
              value(
                workflow.source == .builtIn ? "built into the app"
                  : workflow.source == .synced ? "workflows/ in the share folder" : "imported on this phone", small: true)
            }
          }
          section("cpu", "Runs", workflow.modelName) {
            row("LoRAs") {
              value(s.loras.isEmpty ? "none" : s.loras.map { (($0.file as NSString).lastPathComponent as NSString).deletingPathExtension + " \($0.strength.formatted())" }.joined(separator: ", "), small: true)
            }
            row("sampling") {
              value("\(s.sampler.sampler.rawValue) · \(s.sampler.scheduler.rawValue) · \(s.sampler.steps) steps · shift \(s.sampler.shift.formatted())", small: true)
            }
            row("asks for") { value(workflow.inputsSummary, small: true) }
            row("model files", divider: false) {
              value(workflow.missingFiles.isEmpty ? "all present" : "\(workflow.missingFiles.count) missing", small: true)
                .foregroundStyle(workflow.missingFiles.isEmpty ? Palette.muted : Palette.danger)
            }
          }
          if let url = workflow.url {
            ShareLink(item: url) { ChipLabel(symbol: "square.and.arrow.up", title: "Share the file") }
              .frame(maxWidth: .infinity, alignment: .leading)
          }
        }
        .padding(.bottom, 30)
      }
      .scrollIndicators(.hidden)
    }
    .padding(.horizontal, 8)
    .background(Palette.screen.ignoresSafeArea())
    .toolbar(.hidden, for: .navigationBar)
  }

  private func section<Content: View>(_ symbol: String, _ label: String, _ title: String, @ViewBuilder content: () -> Content)
    -> some View
  {
    VStack(spacing: 6) {
      HStack(spacing: 10) {
        IconTile(symbol: symbol, small: true)
        LabelValue(label: label, value: title)
        Spacer()
      }
      .padding(.horizontal, 6)
      .padding(.top, 4)
      VStack(spacing: 0) { content() }.padding(.horizontal, 14).panel()
    }
    .shell()
  }

  private func row<Content: View>(_ key: String, divider: Bool = true, @ViewBuilder content: () -> Content) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Text(key).font(.geistMono(12.5)).foregroundStyle(Palette.muted)
      Spacer(minLength: 8)
      content()
    }
    .padding(.vertical, 14)
    .overlay(alignment: .bottom) { if divider { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  private func value(_ text: String, small: Bool = false) -> some View {
    Text(text).font(small ? .geistMono(11.5) : .geist(14, .semibold)).foregroundStyle(Palette.fg).multilineTextAlignment(.trailing)
  }
}
