import Foundation
import os

/// Header lines for every report: device, OS, memory and thermal state.
enum DeviceInfo {
  static func summary() -> String {
    var info = utsname()
    uname(&info)
    let machine = withUnsafeBytes(of: &info.machine) { raw in
      String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
    let process = ProcessInfo.processInfo
    let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "?"
    return """
      Device: \(machine), iOS \(process.operatingSystemVersionString), app build \(build)
      Physical memory: \(mb(Int(process.physicalMemory))) MB, \
      available to app: \(mb(os_proc_available_memory())) MB
      Thermal: \(thermalState()), low power: \(process.isLowPowerModeEnabled)
      """
  }

  static func thermalState() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "nominal"
    case .fair: return "fair"
    case .serious: return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
  }

  static func availableMemoryMB() -> Int { mb(os_proc_available_memory()) }

  private static func mb(_ bytes: Int) -> Int { bytes / 1_048_576 }
}
