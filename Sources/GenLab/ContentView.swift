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

  var body: some View {
    NavigationStack {
      ScrollView {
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
  }

  private func run(_ suite: Suite) {
    running = suite
    report = ""
    savedReport = nil
    Task.detached(priority: .userInitiated) {
      var lines: [String] = []
      suite.run { line in
        lines.append(line)
        Task { @MainActor in report += line + "\n" }
      }
      let text = lines.joined(separator: "\n") + "\n"
      let url = try? ReportStore.save(text, kind: suite.reportKind)
      await MainActor.run {
        savedReport = url
        running = nil
      }
    }
  }
}
