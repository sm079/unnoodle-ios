import Foundation
import NNC

/// Where imported models and check files live (Documents/Models).
enum ModelFiles {
  /// Models are large and slow to import, so they must survive app updates.
  /// Inside LiveContainer each install can get a fresh data folder
  /// (<host Documents>/Data/Application/<id>/Documents), so models go in the
  /// host's Documents instead: On My iPhone › LiveContainer › GenLab › Models.
  /// Outside LiveContainer they live in the app's own Documents/Models.
  static var directory: URL {
    let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    if let host = liveContainerHostDocuments(of: documents) {
      return host.appendingPathComponent("GenLab/Models", isDirectory: true)
    }
    return documents.appendingPathComponent("Models", isDirectory: true)
  }

  /// The host app's Documents when `documents` is a LiveContainer guest folder.
  static func liveContainerHostDocuments(of documents: URL) -> URL? {
    let application = documents.deletingLastPathComponent().deletingLastPathComponent()
    let data = application.deletingLastPathComponent()
    guard application.lastPathComponent == "Application", data.lastPathComponent == "Data"
    else { return nil }
    let host = data.deletingLastPathComponent()
    return host.lastPathComponent == "Documents" ? host : nil
  }
  static var mossStore: URL { directory.appendingPathComponent(DiTWeights.q8p.fileName) }

  /// How the DiT's block weights are stored, from tools/convert_moss.py.
  enum DiTWeights: String, CaseIterable {
    /// int8 rows with fp16 row scales: multiplied by int8 matmuls on the GPU.
    case i8x
    /// 8-bit palettized: decoded to fp16 before each matmul.
    case q8p

    var fileName: String { "moss_image_sft_\(rawValue).ckpt" }
    var codec: DynamicGraph.Store.Codec {
      self == .i8x ? [.jit, .i8x, .externalOnDemand] : [.jit, .q8p, .externalOnDemand]
    }
    var isPresent: Bool {
      let store = directory.appendingPathComponent(fileName)
      return FileManager.default.fileExists(atPath: store.path)
        && FileManager.default.fileExists(atPath: externalData(for: store).path)
    }
  }

  /// Forces one format (the format comparison); nil picks automatically.
  static var ditWeightsOverride: DiTWeights?

  /// The DiT weights to use: i8x when it is in the models folder, else q8p.
  static var ditWeights: DiTWeights {
    ditWeightsOverride ?? (DiTWeights.i8x.isPresent ? .i8x : .q8p)
  }
  /// Large weights live next to the store in `<store>-tensordata` and are streamed on demand.
  static func externalData(for store: URL) -> URL {
    URL(fileURLWithPath: store.path + "-tensordata")
  }
  static var mossReference: URL {
    directory.appendingPathComponent("moss-check-reference.safetensors")
  }

  /// Inside LiveContainer, installing a new build can give it a fresh data folder
  /// (…/Data/Application/<id>/Documents) next to the old one. Moves converted models
  /// left in sibling folders into this one; a rename on the same volume, so instant.
  /// Returns a line per file moved.
  @discardableResult
  static func adoptModelsFromPreviousInstalls() -> [String] {
    let fm = FileManager.default
    let documents = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
    guard liveContainerHostDocuments(of: documents) != nil else { return [] }
    let applications = documents.deletingLastPathComponent().deletingLastPathComponent()
    let siblings: [URL]
    do {
      siblings = try fm.contentsOfDirectory(at: applications, includingPropertiesForKeys: nil)
    } catch {
      return ["cannot list previous install folders: \(error.localizedDescription)"]
    }
    var moved: [String] = ["\(siblings.count) install folder(s) in LiveContainer"]
    try? fm.createDirectory(at: directory, withIntermediateDirectories: true)
    for sibling in siblings {
      let models = sibling.appendingPathComponent("Documents/Models")
      guard let files = try? fm.contentsOfDirectory(at: models, includingPropertiesForKeys: nil) else {
        continue
      }
      moved.append("\(sibling.lastPathComponent): \(files.map(\.lastPathComponent))")
      for file in files where !file.lastPathComponent.hasSuffix(".partial") {
        let target = directory.appendingPathComponent(file.lastPathComponent)
        guard !fm.fileExists(atPath: target.path) else { continue }
        if (try? fm.moveItem(at: file, to: target)) != nil {
          moved.append("moved \(file.lastPathComponent) from previous install \(sibling.lastPathComponent)")
        }
      }
    }
    return moved
  }
}

/// Storage format for 2-D weights. q8p (8-bit palettized, 256 centroids per 16,384
/// weights, decoded to fp16 for the matmul) is Draw Things' default for MOSS-Image.
enum MOSSWeightFormat: String {
  case q8p = "q8p"

  var codec: DynamicGraph.Store.Codec { .q8p }
}

/// Permutations and conversions between the reference checkpoint layout and ours.
enum MOSSLayout {
  /// Reorders `rowCount`-row blocks of 128-channel heads so pair (p, p+64) becomes
  /// (2p, 2p+1). Works on any element type; `columns` is the row length.
  static func interleaveHeads<T>(
    _ values: inout [T], rowStart: Int, heads: Int, columns: Int
  ) {
    let d = MOSSConfig.headDim
    for head in 0..<heads {
      let base = rowStart + head * d
      let original = Array(values[(base * columns)..<((base + d) * columns)])
      for p in 0..<(d / 2) {
        for (target, source) in [(2 * p, p), (2 * p + 1, p + d / 2)] {
          let dst = (base + target) * columns
          let src = source * columns
          for c in 0..<columns { values[dst + c] = original[src + c] }
        }
      }
    }
  }

  static func apply(
    _ transforms: [MOSSBinding.Transform], to values: inout [Float], columns: Int
  ) {
    for transform in transforms {
      switch transform {
      case .identity:
        break
      case .qkRows(let rowStart):
        interleaveHeads(&values, rowStart: rowStart, heads: MOSSConfig.heads, columns: columns)
      case .qkNorm:
        interleaveHeads(&values, rowStart: 0, heads: 1, columns: 1)
      }
    }
  }

  /// `hadamard256()` as row-major Floats, for CPU use.
  static func hadamard256Floats() -> [Float] {
    let h4: [[Float]] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
    var out = [Float](repeating: 0, count: 256 * 256)
    for i in 0..<256 {
      for j in 0..<256 {
        var v: Float = 1
        var a = i
        var b = j
        for _ in 0..<4 {
          v *= h4[a & 3][b & 3]
          a >>= 2
          b >>= 2
        }
        out[i * 256 + j] = v / 16
      }
    }
    return out
  }

  /// The 256x256 regular Hadamard used by ConvRot (and ccv's HADAMARD_256):
  /// H4^⊗4 / 16, H4 = all ones except -1 on the anti-diagonal.
  static func hadamard256() -> Tensor<Float16> {
    let h4: [[Float]] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
    var tensor = Tensor<Float16>(.CPU, .NC(256, 256))
    for i in 0..<256 {
      for j in 0..<256 {
        var v: Float = 1
        var a = i
        var b = j
        for _ in 0..<4 {
          v *= h4[a & 3][b & 3]
          a >>= 2
          b >>= 2
        }
        tensor[i, j] = Float16(v / 16)
      }
    }
    return tensor
  }
}

/// Converts a ComfyUI MOSS-Image checkpoint (bf16, or int8 tensorwise with ConvRot)
/// into an s4nnc store of the three graphs, quantizing the block projections.
final class MOSSImporter {
  let source: SafeTensorsFile
  let format: MOSSWeightFormat
  let log: (String) -> Void
  private let graph = DynamicGraph()
  private lazy var hadamard: DynamicGraph.Tensor<Float16> = graph.variable(
    MOSSLayout.hadamard256().toGPU(0))

  init(source: SafeTensorsFile, format: MOSSWeightFormat, log: @escaping (String) -> Void) {
    self.source = source
    self.format = format
    self.log = log
  }

  func run() throws {
    try FileManager.default.createDirectory(
      at: ModelFiles.directory, withIntermediateDirectories: true)
    // The earlier Q6_K per-layer store is replaced by this format; free its space.
    try? FileManager.default.removeItem(at: ModelFiles.directory.appendingPathComponent("moss-image.sqlite3"))
    let partial = ModelFiles.mossStore.appendingPathExtension("partial")
    let partialData = ModelFiles.externalData(for: partial)
    try? FileManager.default.removeItem(at: partial)
    try? FileManager.default.removeItem(at: partialData)
    let start = Date()

    var failure: Error?
    graph.withNoGrad {
      let (dit, bindings) = MOSSDiT(pixels: 1, textLength: 1)
      compile(
        dit, [.WC(1, 128), .WC(1, 4096), .NHWC(1, 1, 1, 128), .NHWC(1, 2, 1, 128), .WC(1, 256)])
      log("graph compiled (\(bindings.count) tensors), footprint \(DeviceInfo.footprintMB()) MB")
      graph.openStore(partial.path, externalStore: partialData.path) { store in
        do {
          var layerStart = Date()
          var layer = -1
          for binding in bindings {
            if let current = Self.layerIndex(binding.source), current != layer {
              if layer >= 0 { logLayer(layer, since: layerStart) }
              layer = current
              layerStart = Date()
            }
            // Time every large tensor outside the blocks and in the first block, so a
            // slow conversion shows progress instead of looking stuck.
            let parameters = (try? source.entry(binding.source).count) ?? 0
            let detailed = parameters >= 1_000_000 && layer <= 0
            let tensorStart = Date()
            if detailed {
              log("  \(binding.source) (\(parameters / 1_000_000)M) …")
            }
            try autoreleasepool {
              try write(binding, store: store)
            }
            if detailed {
              log("  … \(String(format: "%.1f", Date().timeIntervalSince(tensorStart))) s")
            }
          }
          logLayer(layer, since: layerStart)
        } catch {
          failure = error
        }
      }
    }
    if let failure { throw failure }
    for (from, to) in [
      (partial, ModelFiles.mossStore),
      (partialData, ModelFiles.externalData(for: ModelFiles.mossStore)),
    ] {
      try? FileManager.default.removeItem(at: to)
      try FileManager.default.moveItem(at: from, to: to)
    }
    let size = [ModelFiles.mossStore, ModelFiles.externalData(for: ModelFiles.mossStore)].reduce(0) {
      $0 + ((try? FileManager.default.attributesOfItem(atPath: $1.path)[.size] as? Int) ?? 0)
    }
    log(
      "import done in \(Int(Date().timeIntervalSince(start))) s, "
        + "\(size / 1_048_576) MB, format \(format.rawValue)")
  }

  private static func layerIndex(_ source: String) -> Int? {
    guard source.hasPrefix("layers.") else { return nil }
    return Int(source.dropFirst(7).prefix { $0.isNumber })
  }

  private func logLayer(_ layer: Int, since start: Date) {
    guard layer >= 0 else { return }
    let seconds = Date().timeIntervalSince(start)
    let remaining = Double(MOSSConfig.layers - layer - 1) * seconds
    log(
      "layer \(layer + 1)/\(MOSSConfig.layers) "
        + String(format: "%.1f s, ~%.0f min left", seconds, remaining / 60)
        + ", footprint \(DeviceInfo.footprintMB()) MB, available \(DeviceInfo.availableMemoryMB()) MB")
  }

  private func compile(_ model: Model, _ shapes: [TensorShapeFormat]) {
    let inputs: [DynamicGraph.AnyTensor] = shapes.map {
      let v = graph.variable(.GPU(0), $0, of: Float16.self)
      v.full(0)
      return v
    }
    model.compile(inputs: inputs)
  }

  /// Converts one source tensor and writes it under `__dit__[<parameter id>]`:
  /// 2-D weights as q8p in the external data file, everything else as fp16.
  private func write(_ binding: MOSSBinding, store: DynamicGraph.Store) throws {
    let name = binding.source
    let entry = try source.entry(name)
    let rows = entry.shape.first ?? 1
    let columns = entry.shape.count > 1 ? entry.shape[1...].reduce(1, *) : 1
    let weightName = name.hasSuffix(".weight") ? String(name.dropLast(7)) : nil
    let quant = weightName.flatMap { source.string($0 + ".comfy_quant") }
    let tensor: Tensor<Float16>
    if let quant, entry.dtype == "I8" {
      tensor = try int8Weight(
        name: name, base: weightName!, config: quant, rows: rows, columns: columns,
        transforms: binding.transforms
      ).rawValue.toCPU()
    } else {
      var values = try source.floats(name)
      MOSSLayout.apply(binding.transforms, to: &values, columns: columns)
      var cpu = Tensor<Float16>(.CPU, parameterShape(binding, rows: rows, columns: columns))
      cpu.withUnsafeMutableBytes { raw in
        let p = raw.bindMemory(to: Float16.self)
        for i in 0..<values.count { p[i] = Float16(values[i]) }
      }
      tensor = cpu
    }
    let isMatrix = binding.slot == .weight && entry.shape.count == 2
    try store.write(
      "__dit__[\(binding.parameterName)]", tensor: tensor, strict: true,
      codec: isMatrix ? format.codec.union(.externalData) : [])
  }

  private func parameterShape(_ binding: MOSSBinding, rows: Int, columns: Int)
    -> TensorShapeFormat
  {
    switch binding.slot {
    case .weight: return .NC(rows, columns)
    case .bias: return .C(rows)
    case .parameter:
      if case .qkNorm = binding.transforms.first { return .NHWC(1, 1, 1, rows) }
      return .WC(1, rows)
    }
  }

  /// int8 * per-row scale, rows permuted as needed, ConvRot undone on the GPU.
  private func int8Weight(
    name: String, base: String, config: String, rows: Int, columns: Int,
    transforms: [MOSSBinding.Transform]
  ) throws -> DynamicGraph.Tensor<Float16> {
    let convrot = config.contains("\"convrot\": true") || config.contains("\"convrot\":true")
    if convrot && !config.contains("256") {
      throw SafeTensorsFile.Failure.badHeader("unsupported convrot group size in \(config)")
    }
    var q = [Int8](repeating: 0, count: rows * columns)
    try source.data(name).withUnsafeBytes { raw in
      _ = q.withUnsafeMutableBytes { raw.copyBytes(to: $0) }
    }
    var scales = try source.floats(base + ".weight_scale")
    for transform in transforms {
      if case .qkRows(let rowStart) = transform {
        MOSSLayout.interleaveHeads(&q, rowStart: rowStart, heads: MOSSConfig.heads, columns: columns)
        MOSSLayout.interleaveHeads(&scales, rowStart: rowStart, heads: MOSSConfig.heads, columns: 1)
      }
    }
    var cpu = Tensor<Float16>(.CPU, .NC(rows * columns / 256, 256))
    cpu.withUnsafeMutableBytes { raw in
      let p = raw.bindMemory(to: Float16.self)
      for r in 0..<rows {
        let s = scales[r]
        let offset = r * columns
        for c in 0..<columns { p[offset + c] = Float16(Float(q[offset + c]) * s) }
      }
    }
    let rotated = graph.variable(cpu.toGPU(0))
    // Stored W_rot = W·Hᵀ with H symmetric and orthonormal, so W = W_rot·H.
    let weight = convrot ? Functional.matmul(left: rotated, right: hadamard) : rotated
    return weight.reshaped(.NC(rows, columns))
  }
}
