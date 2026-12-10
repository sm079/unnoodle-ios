import PhotosUI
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
  /// A photo to edit (MOSS only); the prompt is then the edit instruction.
  @State private var photoItem: PhotosPickerItem?
  @State private var photo: UIImage?
  private var editing: Bool { model == .moss && photo != nil }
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
          TextField(editing ? "Describe the change" : "Describe the image", text: $prompt, axis: .vertical)
            .lineLimit(3...8)
            .textFieldStyle(.roundedBorder)
            .disabled(running)
          Picker("Model", selection: $model) {
            ForEach(ImageModel.allCases) { Text($0.rawValue).tag($0) }
          }
          .pickerStyle(.segmented)
          .disabled(running)
          if model == .moss {
            HStack(spacing: 12) {
              PhotosPicker(selection: $photoItem, matching: .images) {
                Label(photo == nil ? "Choose a photo to edit" : "Change photo", systemImage: "photo")
              }
              .disabled(running)
              if let photo {
                Image(uiImage: photo)
                  .resizable()
                  .scaledToFill()
                  .frame(width: 44, height: 44)
                  .clipShape(RoundedRectangle(cornerRadius: 6))
                Button("Remove", role: .destructive) {
                  self.photo = nil
                  photoItem = nil
                }
                .disabled(running)
              }
            }
            .onChange(of: photoItem) { _, item in loadPhoto(item) }
          }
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
            Text(running ? (editing ? "Editing…" : "Generating…") : (editing ? "Edit" : "Generate"))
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

  /// Loads the picked photo, upright (EXIF orientation applied), as a CGImage-backed UIImage.
  private func loadPhoto(_ item: PhotosPickerItem?) {
    guard let item else { return }
    Task {
      guard let data = try? await item.loadTransferable(type: Data.self),
        let image = UIImage(data: data)
      else {
        status = "Could not load that photo."
        return
      }
      let format = UIGraphicsImageRendererFormat()
      format.scale = 1
      let upright = UIGraphicsImageRenderer(size: image.size, format: format).image { _ in
        image.draw(in: CGRect(origin: .zero, size: image.size))
      }
      photo = upright
    }
  }

  private func generate() {
    running = true
    status = "Starting…"
    UIApplication.shared.isIdleTimerDisabled = true
    let request = MOSSPipeline.Request(prompt: prompt, size: size)
    let model = model
    let source = editing ? photo?.cgImage : nil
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
          source != nil
          ? try MOSSPipeline.edit(
            image: source!, prompt: request.prompt, size: request.size, seed: request.seed, log: log)
          : model == .anima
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
