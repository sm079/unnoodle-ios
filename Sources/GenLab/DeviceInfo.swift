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
      App folder: \(ImportFiles.displayPath(ImportFiles.appFolder))
      Models folder: \(ImportFiles.displayPath(ModelFiles.directory))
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

  /// The app's physical footprint, the figure iOS's memory limit applies to.
  static func footprintMB() -> Int {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return result == KERN_SUCCESS ? mb(Int(info.phys_footprint)) : -1
  }

  private static func mb(_ bytes: Int) -> Int { bytes / 1_048_576 }
}
