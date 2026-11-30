import SwiftUI
import UIKit

struct ContentView: View {
  @State private var report = ""
  @State private var running = false
  @State private var savedReport: URL?

  var body: some View {
    NavigationStack {
      ScrollView {
        Text(report.isEmpty ? "No results yet." : report)
          .font(.system(.footnote, design: .monospaced))
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding()
          .textSelection(.enabled)
      }
      .navigationTitle("Engine bench")
      .toolbar {
        ToolbarItemGroup(placement: .topBarLeading) {
          if let savedReport, !running {
            ShareLink(item: savedReport) {
              Label("Export", systemImage: "square.and.arrow.up")
            }
          }
          Button("Copy") { UIPasteboard.general.string = report }
            .disabled(report.isEmpty || running)
        }
        ToolbarItem(placement: .topBarTrailing) {
          Button(running ? "Running…" : "Run") { run() }
            .disabled(running)
        }
      }
    }
  }

  private func run() {
    running = true
    report = ""
    savedReport = nil
    Task.detached(priority: .userInitiated) {
      var lines: [String] = []
      Benchmark.run { line in
        lines.append(line)
        Task { @MainActor in report += line + "\n" }
      }
      let text = lines.joined(separator: "\n") + "\n"
      let url = try? ReportStore.save(text, kind: "bench")
      await MainActor.run {
        savedReport = url
        running = false
      }
    }
  }
}
