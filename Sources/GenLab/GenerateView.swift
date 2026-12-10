import SwiftUI
import UIKit

/// Text-to-image models the Generate screen offers.
enum ImageModel: String, CaseIterable, Identifiable {
  case moss = "MOSS"
  case anima = "Anima"
  var id: String { rawValue }
}

/// Main screen: prompt in, image out.
struct GenerateView: View {
  @State private var prompt = "A red teapot on a wooden table beside a window, soft morning light."
  @State private var size = 768
  @State private var model = ImageModel.moss
  @State private var running = false
  @State private var status = ""
  @State private var image: UIImage?
  @State private var imageFile: URL?
  @State private var logFile: URL?
  @State private var syncing = false

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 14) {
          TextField("Describe the image", text: $prompt, axis: .vertical)
            .lineLimit(3...8)
            .textFieldStyle(.roundedBorder)
            .disabled(running)
          Picker("Model", selection: $model) {
            ForEach(ImageModel.allCases) { Text($0.rawValue).tag($0) }
          }
          .pickerStyle(.segmented)
          .disabled(running)
          Picker("Size", selection: $size) {
            Text("512").tag(512)
            Text("768").tag(768)
            Text("1024").tag(1024)
          }
          .pickerStyle(.segmented)
          .disabled(running)
          Button {
            generate()
          } label: {
            Text(running ? "Generating…" : "Generate")
              .frame(maxWidth: .infinity)
          }
          .buttonStyle(.borderedProminent)
          .controlSize(.large)
          .disabled(running || prompt.trimmingCharacters(in: .whitespaces).isEmpty)

          if let image {
            Image(uiImage: image)
              .resizable()
              .scaledToFit()
              .clipShape(RoundedRectangle(cornerRadius: 12))
          }
          if !status.isEmpty {
            Text(status)
              .font(.system(.footnote, design: .monospaced))
              .foregroundStyle(.secondary)
              .textSelection(.enabled)
          }
        }
        .padding()
      }
      .navigationTitle("GenLab")
      .toolbar {
        ToolbarItemGroup(placement: .topBarLeading) {
          if let imageFile, !running {
            ShareLink(item: imageFile) { Label("Share image", systemImage: "square.and.arrow.up") }
          }
          if let logFile, !running {
            ShareLink(item: logFile) { Label("Export log", systemImage: "doc.text") }
          }
        }
        ToolbarItem(placement: .topBarTrailing) {
          NavigationLink("Diagnostics") { DiagnosticsView() }
            .disabled(running)
        }
      }
      .onAppear(perform: syncModels)
    }
  }

  /// Copies new model files from the linked share folder, then reports what is missing.
  private func syncModels() {
    guard !syncing, !running else { return }
    syncing = true
    Task.detached(priority: .utility) {
      if ModelSync.hasFolder {
        await MainActor.run { status = "Checking the share folder for model files…" }
        ModelSync.run { line in
          if line.hasPrefix("copied") || line.hasPrefix("FAILED") {
            Task { @MainActor in status = line }
          }
        }
      }
      let missing = MOSSPipeline.missingFiles()
      await MainActor.run {
        syncing = false
        if !missing.isEmpty {
          status =
            ModelSync.hasFolder
            ? "Missing model files: \(missing.joined(separator: ", "))"
            : "Link the share folder once: Diagnostics › Import › Choose share folder…"
        } else if status.hasPrefix("Checking") || status.hasPrefix("copied") {
          status = "Models ready."
        }
      }
    }
  }

  private func generate() {
    running = true
    status = "Starting…"
    UIApplication.shared.isIdleTimerDisabled = true
    let request = MOSSPipeline.Request(prompt: prompt, size: size)
    let model = model
    Task.detached(priority: .userInitiated) {
      let live = ReportStore.LiveReport(kind: "generate")
      live.append(DeviceInfo.summary())
      var lines: [String] = []
      let log: (String) -> Void = { line in
        live.append(line)
        lines.append(line)
        let shown = lines.suffix(8).joined(separator: "\n")
        Task { @MainActor in status = shown }
      }
      do {
        let result =
          model == .anima
          ? try AnimaPipeline.generate(
            prompt: request.prompt, size: request.size, seed: request.seed, log: log)
          : try MOSSPipeline.generate(request, log: log)
        let uiImage = UIImage(cgImage: result.image)
        await MainActor.run {
          image = uiImage
          imageFile = result.file
        }
      } catch {
        log("FAILED: \(error)")
      }
      let url = live.finish()
      await MainActor.run {
        logFile = url
        running = false
        UIApplication.shared.isIdleTimerDisabled = false
      }
    }
  }
}
