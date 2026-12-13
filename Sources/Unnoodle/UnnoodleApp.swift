import SwiftUI

@main
struct UnnoodleApp: App {
  @State private var appearance = Appearance()

  init() {
    EngineSettings.apply()
    Fonts.register()
  }

  var body: some Scene {
    WindowGroup {
      HomeView()
        .environment(appearance)
    }
  }
}
