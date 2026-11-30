import SwiftUI
import UIKit

/// Diagnostic suites the app can run; each produces a saved, exportable report.
enum Suite: String, CaseIterable, Identifiable {
  case quant = "Quant bench"
  case engine = "Engine bench"

  var id: String { rawValue }
  var reportKind: String { self == .quant ? "quant" : "bench" }

  func run(log: @escaping (String) -> Void) {
    switch self {
    case .quant: QuantBenchmark.run(log: log)
    case .engine: Benchmark.run(log: log)
    }
  }
}

struct ContentView: View {
  @State private var report = ""
  @State private var running: Suite?
  @State private var savedReport: URL?
  @State private var crashedReport: URL?

  var body: some View {
    NavigationStack {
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
        Text(report.isEmpty ? "Pick a suite from Run." : report)
          .font(.system(.footnote, design: .monospaced))
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding()
          .textSelection(.enabled)
      }
      .navigationTitle(running?.rawValue ?? "GenLab")
      .toolbar {
        ToolbarItemGroup(placement: .topBarLeading) {
          if let savedReport, running == nil {
            ShareLink(item: savedReport) {
              Label("Export", systemImage: "square.and.arrow.up")
            }
          }
          Button("Copy") { UIPasteboard.general.string = report }
            .disabled(report.isEmpty || running != nil)
        }
        ToolbarItem(placement: .topBarTrailing) {
          Menu(running == nil ? "Run" : "Running…") {
            ForEach(Suite.allCases) { suite in
              Button(suite.rawValue) { run(suite) }
            }
          }
          .disabled(running != nil)
        }
      }
    }
    .onAppear {
      if let unfinished = ReportStore.unfinishedReports().first {
        crashedReport = ReportStore.markSeen(unfinished)
      }
    }
  }

  private func run(_ suite: Suite) {
    running = suite
    report = ""
    savedReport = nil
    crashedReport = nil
    Task.detached(priority: .userInitiated) {
      let live = ReportStore.LiveReport(kind: suite.reportKind)
      suite.run { line in
        live.append(line)
        Task { @MainActor in report += line + "\n" }
      }
      let url = live.finish()
      await MainActor.run {
        savedReport = url
        running = nil
      }
    }
  }
}
