import Metal
import NNC

// Weight streaming controls added to ccv by patches/ccv/0003 (not exported through NNC).
@_silgen_name("ccv_nnc_mps_stream_stats")
func ccv_nnc_mps_stream_stats(
  _ readSeconds: UnsafeMutablePointer<Double>, _ wrapSeconds: UnsafeMutablePointer<Double>,
  _ bytes: UnsafeMutablePointer<UInt64>, _ count: UnsafeMutablePointer<UInt64>, _ reset: Int32)
@_silgen_name("ccv_nnc_mps_set_stream_mode")
func ccv_nnc_mps_set_stream_mode(_ mode: Int32)
@_silgen_name("ccv_nnc_mps_stream_trace")
func ccv_nnc_mps_stream_trace(
  _ offsets: UnsafeMutablePointer<UInt64>, _ sizes: UnsafeMutablePointer<UInt64>, _ capacity: Int32
) -> Int32

/// Engine flags, following what Draw Things ships: the Neural Engine + GPU hybrid
/// matmul is used only on Apple9 GPUs (A17 Pro / M3 / M4). On Apple10 (A19 / M5),
/// which has neural accelerators in the GPU, it is turned off. With it on, our MOSS
/// check gave wrong, run-to-run varying results in single blocks.
enum EngineSettings {
  /// How weights kept in the external data file reach the GPU.
  enum StreamMode: Int32, CaseIterable, CustomStringConvertible {
    /// Memory-map each weight's slice (s4nnc's default).
    case mmap = 0
    /// Read each slice with pread: 1.5x faster for the text encoder on iPhone 17.
    case pread = 1
    /// pread, served from a ring buffer a background thread fills by reading the file
    /// front to back ahead of the requests (each byte read once).
    case prefetch = 2

    var description: String { ["mmap", "pread", "pread + prefetch"][Int(rawValue)] }
  }

  static var streamMode = StreamMode.pread {
    didSet { ccv_nnc_mps_set_stream_mode(streamMode.rawValue) }
  }

  /// Per stage, measured on iPhone 17 at 1024x1024: the DiT reads its weights in file
  /// order, so prefetching cuts the wait per step from 3.1 s to under 1 s; the text
  /// encoder does not, and prefetch made it slower (14.3 s against 10.0 s).
  static let textStream = StreamMode.pread
  static let ditStream = StreamMode.prefetch
  /// Set by the speed check to time one mode for every stage.
  static var streamOverride: StreamMode?

  static func useStream(_ preferred: StreamMode) { streamMode = streamOverride ?? preferred }

  static let neuralEngineHybridAuto: Bool = {
    guard let device = MTLCreateSystemDefaultDevice() else { return false }
    return device.supportsFamily(.apple9) && !device.supportsFamily(.apple10)
  }()
  /// Set from the Advanced sheet; nil follows the GPU family.
  static var neuralEngineOverride: Bool?
  static var useNeuralEngineHybrid: Bool { neuralEngineOverride ?? neuralEngineHybridAuto }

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
