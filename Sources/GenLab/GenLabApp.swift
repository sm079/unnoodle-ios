import SwiftUI

@main
struct GenLabApp: App {
  init() {
    EngineSettings.apply()
  }

  var body: some Scene {
    WindowGroup {
      GenerateView()
    }
  }
}
