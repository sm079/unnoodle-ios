import Foundation

/// Progress and cancellation for the run in flight. A run sets `current`; workflows report
/// their stages, samplers their steps, and both check for cancellation between them, so a
/// cancel takes effect after the step that is running.
final class RunProgress: @unchecked Sendable {
  struct Update: Equatable {
    var stage = ""
    var step = 0
    var steps = 0
  }

  /// The run in flight, if any.
  nonisolated(unsafe) static var current: RunProgress?

  private let lock = NSLock()
  private var cancelled = false
  private var state = Update()
  /// Called on the running thread after every change.
  var onUpdate: ((Update) -> Void)?

  var isCancelled: Bool { lock.withLock { cancelled } }

  func cancel() { lock.withLock { cancelled = true } }

  func stage(_ name: String) {
    let update = lock.withLock {
      state.stage = name
      return state
    }
    onUpdate?(update)
  }

  func step(_ step: Int, of steps: Int) {
    let update = lock.withLock {
      state.step = step
      state.steps = steps
      return state
    }
    onUpdate?(update)
  }

  func checkCancelled() throws {
    if isCancelled { throw RunCancelled() }
  }
}

struct RunCancelled: Error, CustomStringConvertible {
  var description: String { "cancelled" }
}
