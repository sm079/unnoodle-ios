import SwiftUI

/// Draws a mask over a rectangle the size of the photo.
enum MaskDrawing {
  static func draw(_ mask: PaintMask, in context: inout GraphicsContext, size: CGSize, color: Color) {
    let full = CGRect(origin: .zero, size: size)
    context.drawLayer { outer in
      if mask.inverted {
        outer.fill(Path(full), with: .color(color))
        outer.blendMode = .destinationOut
      }
      outer.drawLayer { marks in
        let paint: Color = mask.inverted ? .black : color
        if let rect = mask.rect {
          marks.fill(
            Path(CGRect(x: rect.minX * size.width, y: rect.minY * size.height, width: rect.width * size.width, height: rect.height * size.height)),
            with: .color(paint))
        }
        for stroke in mask.strokes {
          marks.blendMode = stroke.erase ? .destinationOut : .normal
          let points = stroke.points.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) }
          let width = stroke.width * size.width
          if points.count == 1, let p = points.first {
            marks.fill(Path(ellipseIn: CGRect(x: p.x - width / 2, y: p.y - width / 2, width: width, height: width)), with: .color(stroke.erase ? .black : paint))
          } else {
            var path = Path()
            path.addLines(points)
            marks.stroke(path, with: .color(stroke.erase ? .black : paint), style: StrokeStyle(lineWidth: width, lineCap: .round, lineJoin: .round))
          }
        }
      }
    }
  }
}

/// Paint what should change: brush, erase, invert, undo, clear.
struct MaskEditor: View {
  let photo: UIImage
  @Binding var mask: PaintMask
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss

  @State private var draft = PaintMask()
  @State private var erasing = false
  /// Brush diameter in points on screen.
  @State private var brush: Double = 36
  @State private var cursor: CGPoint?
  @State private var loaded = false

  var body: some View {
    VStack(spacing: 8) {
      HStack(spacing: 6) {
        Button { dismiss() } label: { SquareIcon(symbol: "xmark") }.buttonStyle(.plain)
        HeaderPill(symbol: "paintbrush.pointed", label: "Paint", value: "Mark the area")
        Button {
          mask = draft
          dismiss()
        } label: {
          SquareIcon(symbol: "checkmark", tint: appearance.accent.solid)
        }
        .buttonStyle(.plain)
      }

      GeometryReader { geo in
        let fitted = fit(photo.size, in: geo.size)
        ZStack(alignment: .topLeading) {
          Image(uiImage: photo).resizable().frame(width: fitted.width, height: fitted.height)
          Canvas { context, size in
            MaskDrawing.draw(draft, in: &context, size: size, color: appearance.accent.solid.opacity(0.5))
          }
          .frame(width: fitted.width, height: fitted.height)
          if let cursor {
            Circle().strokeBorder(.white, lineWidth: 1.5)
              .frame(width: brush, height: brush)
              .position(cursor)
              .allowsHitTesting(false)
          }
        }
        .frame(width: fitted.width, height: fitted.height)
        .clipShape(.rounded(Radius.panel))
        .contentShape(.rect)
        .gesture(
          DragGesture(minimumDistance: 0)
            .onChanged { value in
              let p = CGPoint(x: value.location.x / fitted.width, y: value.location.y / fitted.height)
              cursor = value.location
              if !strokeOpen {
                strokeOpen = true
                draft.strokes.append(.init(points: [p], width: brush / fitted.width, erase: erasing))
              } else {
                draft.strokes[draft.strokes.count - 1].points.append(p)
              }
            }
            .onEnded { _ in
              cursor = nil
              strokeOpen = false
            }
        )
        .position(x: geo.size.width / 2, y: geo.size.height / 2)
      }
      .padding(6)
      .shell()

      VStack(spacing: 6) {
        HStack(spacing: 12) {
          Text("size").font(.geistMono(11)).foregroundStyle(Palette.muted)
          Slider(value: $brush, in: 8...120)
          Text("\(Int(brush))").font(.geistMono(13, .semibold)).foregroundStyle(Palette.fg).frame(width: 32)
        }
        .padding(.horizontal, 14)
        .frame(height: 48)
        .panel()
        HStack(spacing: 2) {
          tool("Brush", "paintbrush.pointed", on: !erasing) { erasing = false }
          tool("Erase", "eraser", on: erasing) { erasing = true }
          tool("Invert", "circle.lefthalf.filled", on: draft.inverted) { draft.inverted.toggle() }
          tool("Undo", "arrow.uturn.backward", on: false) { if !draft.strokes.isEmpty { draft.strokes.removeLast() } }
          tool("Clear", "trash", on: false) { draft = PaintMask() }
        }
        .padding(3)
        .panel()
      }
      .shell()
    }
    .padding(.horizontal, 8)
    .padding(.bottom, 8)
    .background(Palette.screen.ignoresSafeArea())
    .preferredColorScheme(.dark)
    .onAppear {
      if !loaded {
        draft = mask
        loaded = true
      }
    }
  }

  /// Whether a drag is drawing: its first change starts a stroke, later ones extend it.
  @State private var strokeOpen = false

  private func tool(_ title: String, _ symbol: String, on: Bool, action: @escaping () -> Void) -> some View {
    Button(action: action) {
      VStack(spacing: 3) {
        Image(systemName: symbol).font(.system(size: 15, weight: .semibold))
        Text(title).font(.geist(10.5, .semibold))
      }
      .foregroundStyle(on ? Palette.fg : Palette.muted)
      .frame(maxWidth: .infinity, minHeight: 50)
      .background {
        if on { RoundedRectangle(cornerRadius: Radius.panel - 4, style: .continuous).fill(Palette.chipHi) }
      }
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
  }

  private func fit(_ image: CGSize, in box: CGSize) -> CGSize {
    guard image.width > 0, image.height > 0 else { return box }
    let scale = min(box.width / image.width, box.height / image.height)
    return CGSize(width: image.width * scale, height: image.height * scale)
  }
}
