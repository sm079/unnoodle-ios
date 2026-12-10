import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Diagnostic suites the app can run; each produces a saved, exportable report.
enum Suite: String, CaseIterable, Identifiable {
  case speed = "Speed check"
  case pipeline = "Pipeline check"
  case moss = "MOSS check"
  case formats = "Format compare"
  case anima = "Anima check"
  case quant = "Quant bench"
  case engine = "Engine bench"

  var id: String { rawValue }
  var reportKind: String {
    switch self {
    case .speed: return "speed"
    case .pipeline: return "pipeline"
    case .moss: return "moss"
    case .formats: return "formats"
    case .anima: return "anima"
    case .quant: return "quant"
    case .engine: return "bench"
    }
  }

  func run(log: @escaping (String) -> Void) {
    switch self {
    case .speed: SpeedCheck.run(log: log)
    case .pipeline: PipelineCheck.run(log: log)
    case .moss: MOSSCheck.run(log: log)
    case .formats: FormatCompare.run(log: log)
    case .anima: AnimaCheck.run(log: log)
    case .quant: QuantBenchmark.run(log: log)
    case .engine: Benchmark.run(log: log)
    }
  }
}

struct DiagnosticsView: View {
  @State private var report = ""
  @State private var running: String?
  @State private var savedReport: URL?
  /// The report plus any images the run saved next to it.
  @State private var savedFiles: [URL] = []
  @State private var crashedReport: URL?
  @State private var importing = false
  @State private var choosingFolder = false

  var body: some View {
    VStack(spacing: 0) {
      ScrollView {
        if let crashedReport {
          VStack(alignment: .leading, spacing: 8) {
            Text("The previous run did not finish.")
              .font(.headline)
            Text("Its log, up to where it stopped, is saved as \(crashedReport.lastPathComponent).")
              .font(.footnote)
            ShareLink(item: crashedReport) {
              Label("Export unfinished log", systemImage: "square.and.arrow.up")
            }
          }
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding()
          .background(Color.orange.opacity(0.15), in: RoundedRectangle(cornerRadius: 10))
          .padding(.horizontal)
        }
        Text(
          report.isEmpty
            ? (ModelSync.hasFolder
              ? "Share folder linked; model files are picked up automatically when the app opens."
              : "Import › Choose share folder… once: model files placed there are then copied in "
                + "automatically whenever the app opens.")
            : report)
          .font(.system(.footnote, design: .monospaced))
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding()
          .textSelection(.enabled)
      }
      .navigationTitle(running ?? "Diagnostics")
      .toolbar {
        ToolbarItemGroup(placement: .topBarLeading) {
          if savedReport != nil, running == nil {
            ShareLink(items: savedFiles) {
              Label("Export", systemImage: "square.and.arrow.up")
            }
          }
          Button("Copy") { UIPasteboard.general.string = report }
            .disabled(report.isEmpty || running != nil)
        }
        ToolbarItemGroup(placement: .topBarTrailing) {
          Menu("Import") {
            Button("Choose share folder…") { choosingFolder = true }
            Button("Sync from share folder now") {
              start(title: "Syncing models", kind: "sync") { ModelSync.run(log: $0) }
            }
            .disabled(!ModelSync.hasFolder)
            Button("From app folder") {
              start(title: "Importing", kind: "import") { ImportFiles.runFromAppFolder(log: $0) }
            }
            Button("Pick files…") { importing = true }
          }
          .disabled(running != nil)
          Menu(running == nil ? "Run" : "Running…") {
            ForEach(Suite.allCases) { suite in
              Button(suite.rawValue) {
                start(title: suite.rawValue, kind: suite.reportKind) { suite.run(log: $0) }
              }
            }
          }
          .disabled(running != nil)
        }
      }
      .fileImporter(
        isPresented: $importing, allowedContentTypes: [.data, .item], allowsMultipleSelection: true
      ) { result in
        switch result {
        case .success(let urls) where !urls.isEmpty:
          start(title: "Importing", kind: "import") { ImportFiles.run(urls: urls, log: $0) }
        case .success:
          report = "No file was picked."
        case .failure(let error):
          report = "The file picker failed: \(error.localizedDescription)"
        }
      }
    }
    .fileImporter(isPresented: $choosingFolder, allowedContentTypes: [.folder]) { result in
      switch result {
      case .success(let folder):
        do {
          try ModelSync.remember(folder: folder)
          start(title: "Syncing models", kind: "sync") { ModelSync.run(log: $0) }
        } catch {
          report = "Could not remember that folder: \(error.localizedDescription)"
        }
      case .failure(let error):
        report = "The folder picker failed: \(error.localizedDescription)"
      }
    }
    .onAppear {
      if let unfinished = ReportStore.unfinishedReports().first {
        crashedReport = ReportStore.markSeen(unfinished)
      } else if ModelSync.hasFolder && running == nil {
        // Pick up new model files from the share folder on every launch.
        start(title: "Syncing models", kind: "sync") { ModelSync.run(log: $0) }
      }
    }
  }

  /// Runs `body` off the main thread, streaming its log to the screen and to a
  /// crash-safe report file.
  private func start(title: String, kind: String, _ body: @escaping (@escaping (String) -> Void) -> Void) {
    running = title
    report = ""
    savedReport = nil
    savedFiles = []
    crashedReport = nil
    let started = Date()
    // Keep the screen on: imports and checks take minutes.
    UIApplication.shared.isIdleTimerDisabled = true
    Task.detached(priority: .userInitiated) {
      let live = ReportStore.LiveReport(kind: kind)
      body { line in
        live.append(line)
        Task { @MainActor in report += line + "\n" }
      }
      let url = live.finish()
      // Images a run saves in the reports folder are exported with its report.
      let images =
        ((try? FileManager.default.contentsOfDirectory(
          at: ReportStore.directory, includingPropertiesForKeys: [.creationDateKey])) ?? [])
        .filter { $0.pathExtension == "png" }
        .filter {
          ((try? $0.resourceValues(forKeys: [.creationDateKey]))?.creationDate ?? .distantPast)
            >= started
        }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
      await MainActor.run {
        savedReport = url
        savedFiles = (url.map { [$0] } ?? []) + images
        running = nil
        UIApplication.shared.isIdleTimerDisabled = false
      }
    }
  }
}
