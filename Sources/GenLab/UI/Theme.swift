import CoreText
import SwiftUI

// MARK: - Colours

/// One dark look. Surfaces step up from the screen to chips; the accent is the only colour.
enum Palette {
  static let screen = Color(hex: 0x0E0E10)
  static let shell = Color(hex: 0x19191C)
  static let panel = Color(hex: 0x222226)
  static let panelHi = Color(hex: 0x29292E)
  static let chip = Color(hex: 0x2E2E33)
  static let chipHi = Color(hex: 0x3A3A40)
  static let line = Color.white.opacity(0.06)
  static let line2 = Color.white.opacity(0.10)
  static let fg = Color(hex: 0xEFEFF1)
  static let muted = Color(hex: 0x8C8C94)
  static let dim = Color(hex: 0x55555C)
  static let danger = Color(hex: 0xFF8A8F)
}

extension Color {
  init(hex: UInt32, opacity: Double = 1) {
    self.init(
      .sRGB, red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
      blue: Double(hex & 0xFF) / 255, opacity: opacity)
  }
}

/// The accent: metals with a highlight band, or flat colours shaded within one hue.
enum Accent: String, CaseIterable, Identifiable {
  case chrome, gold, lemon, chartreuse
  var id: String { rawValue }

  var name: String {
    switch self {
    case .chrome: "Chrome"
    case .gold: "Gold"
    case .lemon: "Lemon"
    case .chartreuse: "Chartreuse"
    }
  }

  var stops: [Gradient.Stop] {
    switch self {
    case .chrome:
      [.init(color: Color(hex: 0xFFFFFF), location: 0), .init(color: Color(hex: 0xB4BCC6), location: 0.42),
       .init(color: Color(hex: 0xF7F9FB), location: 0.56), .init(color: Color(hex: 0x7F8892), location: 1)]
    case .gold:
      [.init(color: Color(hex: 0xFFF0B5), location: 0), .init(color: Color(hex: 0xD4A234), location: 0.42),
       .init(color: Color(hex: 0xFFE285), location: 0.56), .init(color: Color(hex: 0xA2700F), location: 1)]
    case .lemon:
      [.init(color: Color(hex: 0xFFF45C), location: 0), .init(color: Color(hex: 0xFFD60A), location: 1)]
    case .chartreuse:
      [.init(color: Color(hex: 0xE4FF4A), location: 0), .init(color: Color(hex: 0xB6F500), location: 1)]
    }
  }

  /// One colour standing for the accent: tints, outlines, the caret.
  var solid: Color {
    switch self {
    case .chrome: Color(hex: 0xD3D9E0)
    case .gold: Color(hex: 0xE8BE52)
    case .lemon: Color(hex: 0xFFE533)
    case .chartreuse: Color(hex: 0xCDFA25)
    }
  }
  /// Text and icons on the accent.
  var ink: Color {
    switch self {
    case .chrome: Color(hex: 0x0A0C0F)
    case .gold: Color(hex: 0x231600)
    case .lemon: Color(hex: 0x221A00)
    case .chartreuse: Color(hex: 0x141A00)
    }
  }
  /// The raised button's bottom edge.
  var edge: Color {
    switch self {
    case .chrome: Color(hex: 0x3C4249)
    case .gold: Color(hex: 0x5A3C04)
    case .lemon: Color(hex: 0x8A6A00)
    case .chartreuse: Color(hex: 0x5F7D00)
    }
  }
  var glow: Color {
    switch self {
    case .chrome: Color(hex: 0xE6F0FF, opacity: 0.32)
    case .gold: Color(hex: 0xF0BE3C, opacity: 0.35)
    case .lemon: Color(hex: 0xFFDC14, opacity: 0.38)
    case .chartreuse: Color(hex: 0xC8FF28, opacity: 0.35)
    }
  }

  /// The fill for raised surfaces, at the mockups' 165° angle.
  var gradient: LinearGradient {
    LinearGradient(stops: stops, startPoint: UnitPoint(x: 0.37, y: 0), endPoint: UnitPoint(x: 0.63, y: 1))
  }
  var horizontal: LinearGradient { LinearGradient(stops: stops, startPoint: .leading, endPoint: .trailing) }
  var line: Color { solid.opacity(0.38) }
  var tint: Color { solid.opacity(0.15) }
  var ring: Color { solid.opacity(0.09) }
}

/// The chosen accent, saved between launches.
@Observable
final class Appearance {
  var accent: Accent {
    didSet { UserDefaults.standard.set(accent.rawValue, forKey: "accent") }
  }
  init() {
    accent = UserDefaults.standard.string(forKey: "accent").flatMap(Accent.init(rawValue:)) ?? .chrome
  }
}

// MARK: - Type

enum Fonts {
  /// Registers the bundled Geist and Geist Mono (SIL Open Font License, Resources/Fonts/OFL.txt).
  static func register() {
    for name in ["Geist", "GeistMono"] {
      guard let url = Bundle.module.url(forResource: name, withExtension: "ttf", subdirectory: "Fonts") else { continue }
      CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
    }
  }
}

extension Font {
  static func geist(_ size: CGFloat, _ weight: Font.Weight = .regular, relativeTo style: Font.TextStyle = .body) -> Font {
    .custom("Geist", size: size, relativeTo: style).weight(weight)
  }
  static func geistMono(_ size: CGFloat, _ weight: Font.Weight = .medium, relativeTo style: Font.TextStyle = .caption)
    -> Font
  {
    .custom("Geist Mono", size: size, relativeTo: style).weight(weight)
  }
}

// MARK: - Radii

/// Containers nest concentrically: a child's radius is its parent's minus the gap between
/// them. Shell 28 (padding 6 + border 1) holds 21; 21 with 6 of padding holds 15.
enum Radius {
  static let shell: CGFloat = 28
  static let panel: CGFloat = 21
  static let inner: CGFloat = 15
  static let chip: CGFloat = 11
  static let tag: CGFloat = 7
}

extension Shape where Self == RoundedRectangle {
  static func rounded(_ radius: CGFloat) -> RoundedRectangle { RoundedRectangle(cornerRadius: radius, style: .continuous) }
}
