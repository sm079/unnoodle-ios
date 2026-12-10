import Metal
import NNC

// Weight streaming controls added to ccv by patches/ccv/0003 (not exported through NNC).
@_silgen_name("ccv_nnc_mps_stream_stats")
func ccv_nnc_mps_stream_stats(
  _ readSeconds: UnsafeMutablePointer<Double>, _ wrapSeconds: UnsafeMutablePointer<Double>,
  _ bytes: UnsafeMutablePointer<UInt64>, _ count: UnsafeMutablePointer<UInt64>, _ reset: Int32)
@_silgen_name("ccv_nnc_mps_set_stream_mode")
func ccv_nnc_mps_set_stream_mode(_ mode: Int32)

/// Engine flags, following what Draw Things ships: the Neural Engine + GPU hybrid
/// matmul is used only on Apple9 GPUs (A17 Pro / M3 / M4). On Apple10 (A19 / M5),
/// which has neural accelerators in the GPU, it is turned off. With it on, our MOSS
/// check gave wrong, run-to-run varying results in single blocks.
enum EngineSettings {
  /// How weights kept in the external data file reach the GPU.
  enum StreamMode: Int32, CustomStringConvertible {
    /// Memory-map each weight's slice (s4nnc's default).
    case mmap = 0
    /// Read each slice with pread: 1.5x faster for the text encoder on iPhone 17.
    case pread = 1
    /// pread, plus reading the following bytes in the background during compute.
    case prefetch = 2

    var description: String { ["mmap", "pread", "pread + prefetch"][Int(rawValue)] }
  }

  static var streamMode = StreamMode.pread {
    didSet { ccv_nnc_mps_set_stream_mode(streamMode.rawValue) }
  }

  static let useNeuralEngineHybrid: Bool = {
    guard let device = MTLCreateSystemDefaultDevice() else { return false }
    return device.supportsFamily(.apple9) && !device.supportsFamily(.apple10)
  }()

  static func apply() {
    ccv_nnc_mps_set_stream_mode(streamMode.rawValue)
    if useNeuralEngineHybrid {
      DynamicGraph.flags.remove([.disableMFAAppleNeuralEngine, .disableMFAAppleNeuralEngineAndGpu])
    } else {
      DynamicGraph.flags.insert(.disableMFAAppleNeuralEngine)
    }
  }

  static var summary: String {
    "Neural Engine hybrid: \(useNeuralEngineHybrid ? "on" : "off"), weights: \(streamMode)"
  }
}
