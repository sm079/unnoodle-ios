import Metal
import NNC

/// Engine flags, following what Draw Things ships: the Neural Engine + GPU hybrid
/// matmul is used only on Apple9 GPUs (A17 Pro / M3 / M4). On Apple10 (A19 / M5),
/// which has neural accelerators in the GPU, it is turned off. With it on, our MOSS
/// check gave wrong, run-to-run varying results in single blocks.
enum EngineSettings {
  static let useNeuralEngineHybrid: Bool = {
    guard let device = MTLCreateSystemDefaultDevice() else { return false }
    return device.supportsFamily(.apple9) && !device.supportsFamily(.apple10)
  }()

  static func apply() {
    if useNeuralEngineHybrid {
      DynamicGraph.flags.remove([.disableMFAAppleNeuralEngine, .disableMFAAppleNeuralEngineAndGpu])
    } else {
      DynamicGraph.flags.insert(.disableMFAAppleNeuralEngine)
    }
  }

  static var summary: String {
    "Neural Engine hybrid: \(useNeuralEngineHybrid ? "on" : "off")"
  }
}
