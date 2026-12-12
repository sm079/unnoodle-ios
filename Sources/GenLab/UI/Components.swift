import SwiftUI
import UIKit

// MARK: - Surfaces

extension View {
  /// The outer surface: shell colour, hairline border, 6 pt padding.
  func shell(radius: CGFloat = Radius.shell, padding: CGFloat = 6) -> some View {
    self.padding(padding)
      .background(Palette.shell, in: .rounded(radius))
      .overlay(RoundedRectangle(cornerRadius: radius, style: .continuous).strokeBorder(Palette.line))
      .shadow(color: .black.opacity(0.5), radius: 20, y: 12)
  }

  /// A raised panel inside a shell.
  func panel(radius: CGFloat = Radius.panel, outline: Color = Palette.line) -> some View {
    self.background(Palette.panel, in: .rounded(radius))
      .overlay(RoundedRectangle(cornerRadius: radius, style: .continuous).strokeBorder(outline))
  }
}

// MARK: - Small parts

/// A rounded square holding an icon, lit from the top left.
struct IconTile: View {
  let symbol: String
  var small = false
  var body: some View {
    let side: CGFloat = small ? 30 : 38
    Image(systemName: symbol)
      .font(.system(size: small ? 13 : 16, weight: .semibold))
      .foregroundStyle(Palette.fg)
      .frame(width: side, height: side)
      .background {
        RoundedRectangle(cornerRadius: small ? 10 : Radius.inner, style: .continuous)
          .fill(Palette.chip)
          .overlay(
            RadialGradient(
              colors: [.white.opacity(0.2), .clear], center: UnitPoint(x: 0.25, y: 0.08), startRadius: 0,
              endRadius: side * 0.7)
          )
          .clipShape(.rounded(small ? 10 : Radius.inner))
          .shadow(color: .black.opacity(0.35), radius: 3, y: 2)
      }
      .overlay(
        RoundedRectangle(cornerRadius: small ? 10 : Radius.inner, style: .continuous)
          .strokeBorder(LinearGradient(colors: [.white.opacity(0.14), .white.opacity(0.03)], startPoint: .top, endPoint: .bottom))
      )
  }
}

/// A small mono label over a bold value.
struct LabelValue: View {
  let label: String
  let value: String
  var mono = false
  var body: some View {
    VStack(alignment: .leading, spacing: 1) {
      Text(label).font(.geistMono(10.5)).foregroundStyle(Palette.muted)
      Text(value).font(mono ? .geistMono(14, .semibold) : .geist(14, .semibold)).foregroundStyle(Palette.fg)
        .lineLimit(1)
    }
  }
}

/// Icon tile, label and value in a rounded panel: headers and context.
struct HeaderPill<Trailing: View>: View {
  let symbol: String
  let label: String
  let value: String
  var outline: Color = Palette.line
  @ViewBuilder var trailing: Trailing

  var body: some View {
    HStack(spacing: 10) {
      IconTile(symbol: symbol)
      LabelValue(label: label, value: value)
      Spacer(minLength: 0)
      trailing
    }
    .padding(6)
    .padding(.trailing, 8)
    .panel(outline: outline)
  }
}

extension HeaderPill where Trailing == EmptyView {
  init(symbol: String, label: String, value: String, outline: Color = Palette.line) {
    self.init(symbol: symbol, label: label, value: value, outline: outline) { EmptyView() }
  }
}

/// A 52 pt square icon button beside a header pill.
struct SquareIcon: View {
  let symbol: String
  var tint: Color = Palette.fg
  var body: some View {
    Image(systemName: symbol)
      .font(.system(size: 17, weight: .semibold))
      .foregroundStyle(tint)
      .frame(width: 52, height: 52)
      .panel()
      .contentShape(.rounded(Radius.panel))
  }
}

/// A chip in the composer: icon, title, optional detail.
struct ChipLabel: View {
  var symbol: String?
  var title: String?
  var detail: String?
  var on = false
  @Environment(Appearance.self) private var appearance

  var body: some View {
    HStack(spacing: 7) {
      if let symbol { Image(systemName: symbol).font(.system(size: 14, weight: .semibold)) }
      if let title { Text(title).font(.geist(13, .semibold)).lineLimit(1) }
      if let detail { Text(detail).font(.geist(13, .medium)).foregroundStyle(Palette.muted).lineLimit(1) }
    }
    .foregroundStyle(on ? appearance.accent.solid : Palette.fg)
    .padding(.horizontal, title == nil ? 0 : 12)
    .frame(minWidth: 36, minHeight: 36)
    .background(on ? appearance.accent.tint : Palette.chip, in: .rounded(Radius.chip))
    .overlay {
      if on { RoundedRectangle(cornerRadius: Radius.chip, style: .continuous).strokeBorder(appearance.accent.line) }
    }
    .contentShape(.rounded(Radius.chip))
  }
}

/// Mono text in a small rounded tag.
struct Tag: View {
  let text: String
  var strong: String?
  var body: some View {
    HStack(spacing: 3) {
      if let strong { Text(strong).foregroundStyle(Palette.fg).fontWeight(.semibold) }
      Text(text)
    }
    .font(.geistMono(10.5))
    .foregroundStyle(Palette.muted)
    .padding(.horizontal, 7)
    .padding(.vertical, 4)
    .background(Palette.chip, in: .rounded(Radius.tag))
  }
}

// MARK: - Segmented

/// Segments with a raised indicator; icon over title, or title only.
struct SegmentBar<Value: Hashable>: View {
  struct Item {
    let value: Value
    let title: String
    var symbol: String?
  }
  let items: [Item]
  @Binding var selection: Value
  var height: CGFloat = 46
  var disabled: Set<Value> = []

  var body: some View {
    HStack(spacing: 2) {
      ForEach(items, id: \.value) { item in
        let on = item.value == selection
        Button {
          withAnimation(.spring(response: 0.4, dampingFraction: 0.75)) { selection = item.value }
        } label: {
          VStack(spacing: 3) {
            if let symbol = item.symbol { Image(systemName: symbol).font(.system(size: 15, weight: .semibold)) }
            Text(item.title).font(item.symbol == nil ? .geist(13, .semibold) : .geist(10.5, .semibold))
          }
          .foregroundStyle(on ? Palette.fg : Palette.muted)
          .frame(maxWidth: .infinity, minHeight: height)
          .frame(minWidth: 52)
          .background {
            if on {
              RoundedRectangle(cornerRadius: height > 40 ? Radius.panel - 4 : 10, style: .continuous)
                .fill(Palette.chipHi)
                .shadow(color: .black.opacity(0.5), radius: 5, y: 4)
                .overlay(alignment: .top) {
                  RoundedRectangle(cornerRadius: height > 40 ? Radius.panel - 4 : 10, style: .continuous)
                    .strokeBorder(LinearGradient(colors: [.white.opacity(0.08), .clear], startPoint: .top, endPoint: .center))
                }
            }
          }
          .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .disabled(disabled.contains(item.value))
        .opacity(disabled.contains(item.value) ? 0.4 : 1)
      }
    }
    .padding(3)
    .panel(radius: height > 40 ? Radius.panel : 14)
  }
}

// MARK: - The raised button

/// The accent button: shaded fill, a bottom edge it presses into, a glow, a passing sheen.
struct RaisedButtonStyle: ButtonStyle {
  var accent: Accent
  var dark = false
  /// Off while a run is going: the GPU is busy.
  var shine = true

  func makeBody(configuration: Configuration) -> some View {
    let pressed = configuration.isPressed
    let shape = RoundedRectangle(cornerRadius: Radius.panel, style: .continuous)
    configuration.label
      .foregroundStyle(dark ? Palette.fg : accent.ink)
      .frame(maxWidth: .infinity, maxHeight: .infinity)
      .background {
        ZStack {
          if dark {
            shape.fill(LinearGradient(colors: [Palette.chipHi, Palette.chip], startPoint: .top, endPoint: .bottom))
          } else {
            shape.fill(accent.gradient)
            if shine { Sheen().clipShape(shape) }
          }
          shape.strokeBorder(
            LinearGradient(
              colors: [.white.opacity(dark ? 0.1 : 0.55), .clear, .black.opacity(0.08)], startPoint: .top,
              endPoint: .bottom), lineWidth: 1)
        }
      }
      .background(shape.fill(dark ? Color(hex: 0x151517) : accent.edge).offset(y: pressed ? 1 : 4))
      .shadow(color: dark ? .black.opacity(0.4) : accent.glow.opacity(0.45), radius: 8, y: 5)
      .offset(y: pressed ? 3 : 0)
      .padding(.bottom, 4)
      .animation(.spring(response: 0.3, dampingFraction: 0.55), value: pressed)
  }
}

/// A light band crossing the button every few seconds. Driven by a repeating animation
/// rather than a per-frame timeline, so the view isn't rebuilt every frame.
private struct Sheen: View {
  @State private var across = false
  var body: some View {
    GeometryReader { geo in
      // A soft diagonal band, much taller than the button so its ends never show.
      LinearGradient(
        stops: [
          .init(color: .clear, location: 0), .init(color: .white.opacity(0.18), location: 0.3),
          .init(color: .white.opacity(0.5), location: 0.5), .init(color: .white.opacity(0.18), location: 0.7),
          .init(color: .clear, location: 1),
        ], startPoint: .leading, endPoint: .trailing
      )
      .frame(width: geo.size.width * 0.5, height: geo.size.height * 4)
      .rotationEffect(.degrees(20))
      .position(x: across ? geo.size.width * 1.35 : -geo.size.width * 0.35, y: geo.size.height / 2)
    }
    .allowsHitTesting(false)
    .onAppear {
      withAnimation(.easeInOut(duration: 1.2).delay(5.3).repeatForever(autoreverses: false)) { across = true }
    }
  }
}

// MARK: - Controls

/// A switch filled with the accent when on.
struct AccentToggleStyle: ToggleStyle {
  var accent: Accent
  func makeBody(configuration: Configuration) -> some View {
    Button {
      withAnimation(.spring(response: 0.35, dampingFraction: 0.7)) { configuration.isOn.toggle() }
    } label: {
      HStack {
        configuration.label
        Spacer(minLength: 8)
        Capsule()
          .fill(configuration.isOn ? AnyShapeStyle(accent.gradient) : AnyShapeStyle(Palette.chipHi))
          .frame(width: 46, height: 28)
          .overlay(alignment: configuration.isOn ? .trailing : .leading) {
            Circle().fill(.white).frame(width: 22, height: 22).padding(3).shadow(color: .black.opacity(0.3), radius: 2, y: 1)
          }
          .shadow(color: configuration.isOn ? accent.glow : .clear, radius: 8)
      }
    }
    .buttonStyle(.plain)
  }
}

/// − value + in a chip.
struct StepperChip<Value: Strideable & Comparable>: View where Value.Stride: SignedNumeric {
  @Binding var value: Value
  let range: ClosedRange<Value>
  let step: Value.Stride
  let format: (Value) -> String

  var body: some View {
    HStack(spacing: 2) {
      button("minus", enabled: value > range.lowerBound) { value = max(range.lowerBound, value.advanced(by: -step)) }
      Text(format(value)).font(.geistMono(14, .semibold)).foregroundStyle(Palette.fg).frame(minWidth: 38)
      button("plus", enabled: value < range.upperBound) { value = min(range.upperBound, value.advanced(by: step)) }
    }
    .padding(2)
    .background(Palette.chip, in: .rounded(Radius.chip))
  }

  private func button(_ symbol: String, enabled: Bool, action: @escaping () -> Void) -> some View {
    Button(action: action) {
      Image(systemName: symbol).font(.system(size: 12, weight: .bold))
        .frame(width: 30, height: 30)
        .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .foregroundStyle(enabled ? Palette.fg : Palette.dim)
    .disabled(!enabled)
  }
}

/// Step progress: a glowing accent arc.
struct ProgressRing: View {
  var fraction: Double
  var accent: Accent
  var body: some View {
    ZStack {
      Circle().stroke(.white.opacity(0.08), lineWidth: 12)
      Circle().trim(from: 0, to: max(0.001, fraction))
        .stroke(accent.solid.opacity(0.6), style: StrokeStyle(lineWidth: 12, lineCap: .round))
        .blur(radius: 6)
      Circle().trim(from: 0, to: max(0.001, fraction))
        .stroke(
          AngularGradient(stops: accent.stops, center: .center, startAngle: .degrees(0), endAngle: .degrees(360 * max(fraction, 0.01))),
          style: StrokeStyle(lineWidth: 12, lineCap: .round))
    }
    .rotationEffect(.degrees(-90))
    .animation(.spring(response: 0.6, dampingFraction: 0.8), value: fraction)
  }
}

// MARK: - Tags

extension Color {
  /// Linear blend towards `other` (iOS 17 has no Color.mix).
  func mixed(with other: Color, by t: Double) -> Color {
    var (r1, g1, b1, a1): (CGFloat, CGFloat, CGFloat, CGFloat) = (0, 0, 0, 0)
    var (r2, g2, b2, a2): (CGFloat, CGFloat, CGFloat, CGFloat) = (0, 0, 0, 0)
    UIColor(self).getRed(&r1, green: &g1, blue: &b1, alpha: &a1)
    UIColor(other).getRed(&r2, green: &g2, blue: &b2, alpha: &a2)
    let t = CGFloat(t)
    return Color(
      .sRGB, red: Double(r1 + (r2 - r1) * t), green: Double(g1 + (g2 - g1) * t), blue: Double(b1 + (b2 - b1) * t),
      opacity: Double(a1 + (a2 - a1) * t))
  }

  /// "#RRGGBB"; nil for anything else.
  init?(hexString: String?) {
    guard var h = hexString?.trimmingCharacters(in: .whitespaces) else { return nil }
    if h.hasPrefix("#") { h.removeFirst() }
    guard h.count == 6, let v = UInt32(h, radix: 16) else { return nil }
    self.init(hex: v)
  }
}

/// The one tag pill, used everywhere: an optional kind label, the value, then a count or a
/// remove button. Tinted by the tag's colour, else neutral.
struct TagPill: View {
  let text: String
  var label: String?
  var color: Color?
  var count: Int?
  var removable = false
  var small = false

  var body: some View {
    HStack(spacing: 5) {
      if let label { Text(label).font(.geistMono(small ? 9 : 10)).opacity(0.62) }
      Text(text).font(.geist(small ? 10.5 : 12, .semibold)).lineLimit(1)
      if let count { Text("\(count)").font(.geistMono(small ? 9 : 10)).opacity(0.55) }
      if removable {
        Image(systemName: "xmark").font(.system(size: 7.5, weight: .heavy))
          .frame(width: 16, height: 16)
          .background(.white.opacity(0.1), in: .circle)
          .padding(.trailing, -4)
      }
    }
    .foregroundStyle(color.map { $0.mixed(with: .white, by: 0.25) } ?? Palette.fg)
    .padding(.horizontal, small ? 7 : 10)
    .frame(height: small ? 18 : 28)
    .background(color.map { $0.opacity(0.2) } ?? Palette.chip, in: .capsule)
    .fixedSize()
  }
}

/// A tile with a workflow's icon in its colour.
struct WorkflowIcon: View {
  let workflow: WorkflowFile
  var size: CGFloat = 38
  var body: some View {
    let tint = Color(hexString: workflow.color)
    Image(systemName: workflow.symbol)
      .font(.system(size: size * 0.42, weight: .semibold))
      .foregroundStyle(tint.map { $0.mixed(with: .white, by: 0.3) } ?? Palette.fg)
      .frame(width: size, height: size)
      .background {
        RoundedRectangle(cornerRadius: size * 0.39, style: .continuous)
          .fill(tint.map { $0.mixed(with: Color(hex: 0x17171A), by: 0.7) } ?? Palette.chip)
          .overlay(
            RadialGradient(colors: [.white.opacity(0.2), .clear], center: UnitPoint(x: 0.25, y: 0.08), startRadius: 0, endRadius: size * 0.7)
          )
          .clipShape(.rounded(size * 0.39))
      }
      .overlay(
        RoundedRectangle(cornerRadius: size * 0.39, style: .continuous)
          .strokeBorder(LinearGradient(colors: [.white.opacity(0.14), .white.opacity(0.03)], startPoint: .top, endPoint: .bottom))
      )
  }
}

extension WorkflowFile {
  func color(forTag tag: String) -> Color? { Color(hexString: tagColors?[tag]) }
}

// MARK: - Input groups

/// An input in the composer's chip row: a tiny icon, then its options side by side.
struct InputGroup<Content: View>: View {
  var highlight: Accent?
  @ViewBuilder var content: Content
  var body: some View {
    HStack(spacing: 3) { content }
      .padding(3)
      .background(highlight.map { $0.tint } ?? Palette.chip, in: .rounded(12))
      .overlay {
        if let highlight { RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(highlight.line) }
      }
  }
}

/// One option inside an input group.
struct GroupOption: View {
  var symbol: String?
  var title: String?
  var detail: String?
  var dashed = false
  var on = false
  @Environment(Appearance.self) private var appearance

  var body: some View {
    HStack(spacing: 5) {
      if let symbol { Image(systemName: symbol).font(.system(size: 12, weight: .bold)) }
      if let title { Text(title).font(.geist(12, .semibold)).lineLimit(1) }
      if let detail { Text(detail).font(.geistMono(10)).foregroundStyle(Palette.muted) }
    }
    .foregroundStyle(on ? appearance.accent.solid : dashed ? Palette.muted : Palette.fg)
    .padding(.horizontal, title == nil ? 0 : 8)
    .frame(minWidth: 30, minHeight: 30)
    .background {
      if dashed {
        RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(Palette.chipHi, style: StrokeStyle(lineWidth: 1.5, dash: [4, 3]))
      } else {
        RoundedRectangle(cornerRadius: 9, style: .continuous).fill(on ? appearance.accent.tint : Palette.chipHi)
      }
    }
    .overlay {
      if on { RoundedRectangle(cornerRadius: 9, style: .continuous).strokeBorder(appearance.accent.line) }
    }
    .contentShape(.rounded(9))
  }
}

// MARK: - Edge fade

extension View {
  /// A horizontal scroll row that runs past its container's padding and fades in and out
  /// at both ends, so items never end on a hard cut.
  func fadingRow(inset: CGFloat) -> some View {
    self
      .contentMargins(.horizontal, inset, for: .scrollContent)
      .padding(.horizontal, -inset)
      .mask(
        HStack(spacing: 0) {
          LinearGradient(colors: [.clear, .black], startPoint: .leading, endPoint: .trailing).frame(width: max(inset, 14))
          Color.black
          LinearGradient(colors: [.black, .clear], startPoint: .leading, endPoint: .trailing).frame(width: 24)
        }
      )
  }
}

// MARK: - Page header

/// A round icon on glass, floating over content.
struct GlassIcon: View {
  let symbol: String
  var tint: Color = Palette.fg
  var body: some View {
    Image(systemName: symbol)
      .font(.system(size: 16, weight: .semibold))
      .foregroundStyle(tint)
      .frame(width: 44, height: 44)
      .background(.ultraThinMaterial, in: .rounded(15))
      .overlay(RoundedRectangle(cornerRadius: 15, style: .continuous).strokeBorder(Palette.line2))
      .environment(\.colorScheme, .dark)
      .contentShape(.rounded(15))
  }
}

/// A full page's top: a back (or close) button, then the title as part of the page,
/// with an optional small line under it; no container. Trailing buttons on the right.
struct PageHeader<Trailing: View>: View {
  let title: String
  var subtitle: String?
  var back = "chevron.left"
  var action: () -> Void
  @ViewBuilder var trailing: Trailing

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack {
        Button(action: action) { GlassIcon(symbol: back) }.buttonStyle(.plain)
        Spacer()
        trailing
      }
      VStack(alignment: .leading, spacing: 3) {
        Text(title).font(.geist(30, .bold)).tracking(-1.2).foregroundStyle(Palette.fg).lineLimit(1)
        if let subtitle { Text(subtitle).font(.geistMono(11.5)).foregroundStyle(Palette.muted).lineLimit(1) }
      }
      .padding(.horizontal, 4)
    }
    .padding(.top, 2)
    .padding(.bottom, 6)
  }
}

extension PageHeader where Trailing == EmptyView {
  init(title: String, subtitle: String? = nil, back: String = "chevron.left", action: @escaping () -> Void) {
    self.init(title: title, subtitle: subtitle, back: back, action: action) { EmptyView() }
  }
}

// MARK: - Marquee

/// One line of text; when it doesn't fit, it drifts to show the rest and back.
struct MarqueeText: View {
  let text: String
  var font: Font
  @State private var textWidth: CGFloat = 0
  @State private var boxWidth: CGFloat = 0
  @State private var drift = false

  var body: some View {
    let overflow = max(0, textWidth - boxWidth)
    Text(text).font(font).lineLimit(1).fixedSize()
      .background(GeometryReader { g in Color.clear.onAppear { textWidth = g.size.width } })
      .offset(x: drift ? -overflow : 0)
      .frame(maxWidth: .infinity, alignment: .leading)
      .background(GeometryReader { g in Color.clear.onAppear { boxWidth = g.size.width } })
      .clipped()
      .onChange(of: overflow) { _, o in
        drift = false
        if o > 0 {
          withAnimation(.easeInOut(duration: Double(o) / 18 + 1).delay(1.5).repeatForever(autoreverses: true)) { drift = true }
        }
      }
  }
}
