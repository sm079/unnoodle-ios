import Foundation
import NNC

/// Where generation time goes: storage read speed, and the text encoder and DiT
/// steps with and without reading the weights file ahead of the GPU.
enum SpeedCheck {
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
    do {
      log("")
      log("== Storage read speed (DiT weights file, first 2 GB)")
      for pass in 1...2 {
        let (speed, bytes) = FileWarmer.readSpeed(path: ditData, limit: 2_000_000_000)
        log("pass \(pass): \(String(format: "%.2f", speed)) GB/s over \(bytes / 1_048_576) MB")
      }

      log("")
      log("== Text encoder (same prompt): cold, with read-ahead, without again")
      let prompt = "A red teapot on a wooden table beside a window, soft morning light."
      var context: Tensor<Float16>?
      for (label, warm) in [("no read-ahead", false), ("read-ahead", true), ("no read-ahead", false)] {
        let t0 = Date()
        context = try autoreleasepool { try MOSSPipeline.encode(prompt: prompt, warm: warm) { _ in } }
        log("\(label.padding(toLength: 14, withPad: " ", startingAt: 0)) \(String(format: "%.1f", Date().timeIntervalSince(t0))) s")
      }

      for size in [512, 1024] {
        log("")
        log("== DiT + LoRA at \(size)x\(size), 3 steps (step 1 includes shader compile)")
        for (label, warm) in [("no read-ahead", false), ("read-ahead", true)] {
          var steps: [String] = []
          let request = MOSSPipeline.Request(prompt: prompt, size: size, steps: 3, seed: 1)
          let t0 = Date()
          _ = try autoreleasepool {
            try MOSSPipeline.sample(context: context!, request: request, useLoRA: true, warm: warm) {
              steps.append($0.replacingOccurrences(of: "step ", with: ""))
            }
          }
          log(
            "\(label.padding(toLength: 14, withPad: " ", startingAt: 0)) total "
              + String(format: "%.1f s", Date().timeIntervalSince(t0)) + " [\(steps.joined(separator: ", "))]"
              + ", footprint \(DeviceInfo.footprintMB()) MB, thermal \(DeviceInfo.thermalState())")
        }
      }
    } catch {
      log("FAILED: \(error)")
    }
    log("")
    log("Done.")
  }
}
