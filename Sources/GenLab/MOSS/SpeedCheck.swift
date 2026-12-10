import Foundation
import NNC

// Streaming timers added to ccv by patches/ccv/0003 (not exported through NNC).
@_silgen_name("ccv_nnc_mps_stream_stats")
private func ccv_nnc_mps_stream_stats(
  _ readSeconds: UnsafeMutablePointer<Double>, _ wrapSeconds: UnsafeMutablePointer<Double>,
  _ bytes: UnsafeMutablePointer<UInt64>, _ count: UnsafeMutablePointer<UInt64>, _ reset: Int32)
@_silgen_name("ccv_nnc_mps_set_stream_mode")
private func ccv_nnc_mps_set_stream_mode(_ mode: Int32)

/// Where generation time goes: storage read speed, then the text encoder and DiT
/// steps with weights streamed by memory-mapping (the default) and by reading them
/// with pread, with how long streaming took inside each run.
enum SpeedCheck {
  enum StreamMode: Int32 {
    case mmap = 0
    case pread = 1
  }

  /// Streaming totals since the last call, as one report line.
  static func streamStats() -> String {
    var read = 0.0
    var wrap = 0.0
    var bytes: UInt64 = 0
    var count: UInt64 = 0
    ccv_nnc_mps_stream_stats(&read, &wrap, &bytes, &count, 1)
    return String(
      format: "streamed %.2f GB in %llu tensors: read/map %.1f s, wrap %.1f s",
      Double(bytes) / 1e9, count, read, wrap)
  }

  static func run(log: @escaping (String) -> Void) {
    EngineSettings.apply()
    log(DeviceInfo.summary())
    log(EngineSettings.summary)
    let missing = MOSSPipeline.missingFiles()
    guard missing.isEmpty else {
      log("Missing model files: \(missing.joined(separator: ", "))")
      return
    }
    let ditData = MOSSPipeline.path(MOSSPipeline.ditStore + "-tensordata").path
    defer { ccv_nnc_mps_set_stream_mode(StreamMode.mmap.rawValue) }
    do {
      log("")
      log("== Storage read speed (DiT weights file, first 2 GB)")
      for pass in 1...2 {
        let (speed, bytes) = FileWarmer.readSpeed(path: ditData, limit: 2_000_000_000)
        log("pass \(pass): \(String(format: "%.2f", speed)) GB/s over \(bytes / 1_048_576) MB")
      }

      let prompt = "A red teapot on a wooden table beside a window, soft morning light."
      var context: Tensor<Float16>?
      // pread at 1024 last: its buffers count against the memory limit.
      let runs: [(StreamMode, [Int])] = [(.mmap, [512, 1024]), (.pread, [512, 1024])]
      for (mode, sizes) in runs {
        ccv_nnc_mps_set_stream_mode(mode.rawValue)
        _ = streamStats()
        log("")
        log("==== Weights streamed with \(mode)")
        log("")
        log("== Text encoder (read-ahead on)")
        let t0 = Date()
        context = try autoreleasepool { try MOSSPipeline.encode(prompt: prompt) { _ in } }
        log(String(format: "total %.1f s, ", Date().timeIntervalSince(t0)) + streamStats())

        for size in sizes {
          log("")
          log("== DiT + LoRA at \(size)x\(size), 3 steps, read-ahead on (step 1 includes shader compile)")
          var steps: [String] = []
          var stats: [String] = []
          let request = MOSSPipeline.Request(prompt: prompt, size: size, steps: 3, seed: 1)
          _ = streamStats()
          let t1 = Date()
          _ = try autoreleasepool {
            try MOSSPipeline.sample(context: context!, request: request, useLoRA: true) {
              steps.append($0.replacingOccurrences(of: "step ", with: ""))
              stats.append(streamStats())
            }
          }
          log(String(format: "total %.1f s", Date().timeIntervalSince(t1)))
          for (step, stat) in zip(steps, stats) { log("  \(step) - \(stat)") }
          log("  footprint \(DeviceInfo.footprintMB()) MB, thermal \(DeviceInfo.thermalState())")
        }
      }
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }
}
