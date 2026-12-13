import SwiftUI

@main
struct UnnoodleApp: App {
  @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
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
