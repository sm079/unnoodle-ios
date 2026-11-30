import SwiftUI
import UIKit

struct ContentView: View {
  @State private var report = ""
  @State private var running = false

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
        ToolbarItem(placement: .topBarLeading) {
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
    Task.detached(priority: .userInitiated) {
      Benchmark.run { line in
        Task { @MainActor in report += line + "\n" }
      }
      await MainActor.run { running = false }
    }
  }
}
