import PhotosUI
import SwiftUI
import UIKit

/// Built-in photos with an edit instruction, for testing edits without picking a photo.
struct EditExample: Identifiable {
  let file: String
  let instruction: String
  /// A fixed region for testing regional edits (normalized, origin top left).
  let region: CGRect
  /// For the region (MOSS AnyPaint): a description of the whole finished image.
  let regionPrompt: String
  var id: String { file }

  static let all = [
    EditExample(
      file: "teapot", instruction: "Change the teapot to glossy blue ceramic. Keep everything else unchanged.",
      region: CGRect(x: 0.16, y: 0.30, width: 0.76, height: 0.52),
      regionPrompt:
        "A glossy blue ceramic teapot on a wooden table beside a window, soft morning light, a potted plant on the left."),
    EditExample(
      file: "bookshop",
      instruction: "Make the sleeping cat orange. Keep the sign, the books and the window unchanged.",
      region: CGRect(x: 0.40, y: 0.54, width: 0.60, height: 0.30),
      regionPrompt:
        "An orange tabby cat sleeping on old books in a bookshop window, beside a hand-painted OPEN DAILY sign."),
  ]

  var image: UIImage? {
    Bundle.module.url(forResource: file, withExtension: "jpg", subdirectory: "EditExamples")
      .flatMap { UIImage(contentsOfFile: $0.path) }
  }
}

/// Text-to-image models the Generate screen offers.
enum ImageModel: String, CaseIterable, Identifiable {
  case moss = "MOSS"
  case anima = "Anima"
  var id: String { rawValue }
}

/// Main screen: prompt in, image out.
struct GenerateView: View {
  @State private var prompt = EditExample.all.first?.regionPrompt
    ?? "A red teapot on a wooden table beside a window, soft morning light."
  @State private var size = 768
  @State private var model = ImageModel.moss
  /// A photo to edit (MOSS only); the prompt is then the edit instruction.
  @State private var photoItem: PhotosPickerItem?
  // While testing edits, start with the first built-in example.
  @State private var photo: UIImage? = EditExample.all.first?.image
  /// The selected example's fixed region; nil for a picked photo (no mask editor yet).
  @State private var region: CGRect? = EditExample.all.first?.region
  @State private var regional = true
  /// The selected example, to switch between its instruction and its region prompt.
  @State private var example: EditExample? = EditExample.all.first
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
          TextField(
            editing ? (regional && region != nil ? "Describe the whole finished image" : "Describe the change")
              : "Describe the image", text: $prompt, axis: .vertical)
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
                  .overlay(alignment: .topLeading) {
                    if let region, regional {
                      Rectangle()
                        .stroke(Color.yellow, lineWidth: 1.5)
                        .frame(width: 44 * region.width, height: 44 * region.height)
                        .offset(x: 44 * region.minX, y: 44 * region.minY)
                    }
                  }
                  .clipShape(RoundedRectangle(cornerRadius: 6))
                Button("Remove", role: .destructive) {
                  self.photo = nil
                  photoItem = nil
                  region = nil
                  example = nil
                }
                .disabled(running)
              }
            }
            .onChange(of: photoItem) { _, item in
              region = nil
              example = nil
              loadPhoto(item)
            }
            if photo != nil, region != nil {
              Toggle("Only change the marked area", isOn: $regional)
                .font(.footnote)
                .disabled(running)
                .onChange(of: regional) { _, on in
                  if let example { prompt = on ? example.regionPrompt : example.instruction }
                }
            }
            HStack(spacing: 8) {
              Text("Examples").font(.footnote).foregroundStyle(.secondary)
              ForEach(EditExample.all) { example in
                Button {
                  photo = example.image
                  photoItem = nil
                  self.example = example
                  region = example.region
                  prompt = regional ? example.regionPrompt : example.instruction
                } label: {
                  if let image = example.image {
                    Image(uiImage: image)
                      .resizable()
                      .scaledToFill()
                      .frame(width: 44, height: 44)
                      .clipShape(RoundedRectangle(cornerRadius: 6))
                  }
                }
                .disabled(running)
              }
            }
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
    let editRegion = regional ? region : nil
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
          source != nil && editRegion != nil
          ? try MOSSPipeline.paint(
            image: source!, region: editRegion!, prompt: request.prompt, size: request.size,
            seed: request.seed, log: log)
          : source != nil
          ? try MOSSPipeline.edit(
            image: source!, prompt: request.prompt, size: request.size, seed: request.seed,
            region: editRegion, log: log)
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
