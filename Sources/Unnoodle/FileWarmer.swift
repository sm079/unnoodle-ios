import Darwin
import Foundation

/// Reads a weights file front to back on a background thread so its pages are in
/// the system file cache before the GPU reaches them.
///
/// s4nnc streams on-demand weights by memory-mapping each tensor's slice of the
/// -tensordata file just before it is used, so without this the GPU waits on page
/// faults one tensor at a time. Weights are laid out in the order the model uses
/// them, so a sequential reader running ahead overlaps storage reads with compute.
/// File cache pages are clean and do not count against the app's memory limit.
final class FileWarmer {
  private let path: String
  private let chunk = 16 * 1_048_576
  private var thread: Thread?
  private let lock = NSLock()
  private var cancelled = false
  private(set) var bytesRead = 0
  private(set) var seconds = 0.0

  init(path: String) { self.path = path }

  /// Starts reading from the beginning of the file. Restarts if already running.
  func start() {
    stop()
    lock.lock()
    cancelled = false
    bytesRead = 0
    lock.unlock()
    let thread = Thread { [weak self] in self?.run() }
    thread.qualityOfService = .userInitiated
    thread.name = "FileWarmer"
    self.thread = thread
    thread.start()
  }

  func stop() {
    lock.lock()
    cancelled = true
    lock.unlock()
    thread = nil
  }

  private var isCancelled: Bool {
    lock.lock()
    defer { lock.unlock() }
    return cancelled
  }

  private func run() {
    let fd = open(path, O_RDONLY)
    guard fd >= 0 else { return }
    defer { close(fd) }
    let buffer = UnsafeMutableRawPointer.allocate(byteCount: chunk, alignment: 16_384)
    defer { buffer.deallocate() }
    let start = DispatchTime.now().uptimeNanoseconds
    var offset: off_t = 0
    while !isCancelled {
      let n = pread(fd, buffer, chunk, offset)
      if n <= 0 { break }
      offset += off_t(n)
      lock.lock()
      bytesRead = Int(offset)
      lock.unlock()
    }
    seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
  }

  /// Sequential read speed of a file in GB/s (reads up to `limit` bytes).
  static func readSpeed(path: String, limit: Int) -> (gbPerSecond: Double, bytes: Int) {
    let fd = open(path, O_RDONLY)
    guard fd >= 0 else { return (0, 0) }
    defer { close(fd) }
    let size = 16 * 1_048_576
    let buffer = UnsafeMutableRawPointer.allocate(byteCount: size, alignment: 16_384)
    defer { buffer.deallocate() }
    let start = DispatchTime.now().uptimeNanoseconds
    var total = 0
    while total < limit {
      let n = pread(fd, buffer, min(size, limit - total), off_t(total))
      if n <= 0 { break }
      total += n
    }
    let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
    return (Double(total) / 1e9 / max(seconds, 1e-9), total)
  }
}
