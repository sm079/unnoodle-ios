import SwiftUI

/// The unnoodle mark: a noodle on a tile in the accent.
struct NoodleMark: View {
  var size: CGFloat = 38
  @Environment(Appearance.self) private var appearance

  var body: some View {
    NoodleShape()
      .stroke(appearance.accent.ink, style: StrokeStyle(lineWidth: size * 0.075, lineCap: .round, lineJoin: .round))
      .padding(size * 0.12)
      .frame(width: size, height: size)
      .background(appearance.accent.gradient, in: .rounded(size * 0.39))
      .overlay(
        RoundedRectangle(cornerRadius: size * 0.39, style: .continuous)
          .strokeBorder(LinearGradient(colors: [.white.opacity(0.5), .clear], startPoint: .top, endPoint: .center))
      )
      .shadow(color: .black.opacity(0.35), radius: 3, y: 2)
  }
}

/// The unnoodle mark on a 24 x 24 grid: one stroke that writes "un" (u and n sharing their
/// middle stem) and runs out into a straight line, the noodle undone.
private struct NoodleShape: Shape {
  func path(in rect: CGRect) -> Path {
    let s = rect.width / 24
    func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * s, y: rect.minY + y * s) }
    var path = Path()
    path.move(to: p(4, 7.5))
    path.addLine(to: p(4, 12.5))
    path.addCurve(to: p(9.5, 12.5), control1: p(4, 16.6), control2: p(9.5, 16.6))
    path.addLine(to: p(9.5, 11.5))
    path.addCurve(to: p(15, 11.5), control1: p(9.5, 7.4), control2: p(15, 7.4))
    path.addLine(to: p(15, 14))
    path.addCurve(to: p(17.4, 16.4), control1: p(15, 15.6), control2: p(15.9, 16.4))
    path.addLine(to: p(20.5, 16.4))
    return path
  }
}

/// App-wide settings: look, models, engine, diagnostics.
struct SettingsView: View {
  @Bindable var studio: Studio
  @Environment(Appearance.self) private var appearance
  @Environment(\.dismiss) private var dismiss
  @State private var linkingFolder = false

  var body: some View {
    @Bindable var appearance = appearance
    @Bindable var store = studio.settings
    VStack(spacing: 8) {
      PageHeader(title: "Settings", subtitle: "unnoodle") { dismiss() }
      ScrollView {
        VStack(spacing: 8) {
          section("paintpalette", "Look", "Accent") {
            HStack(spacing: 6) {
              ForEach(Accent.allCases) { accent in
                Button { appearance.accent = accent } label: {
                  VStack(spacing: 6) {
                    RoundedRectangle(cornerRadius: 9, style: .continuous).fill(accent.gradient).frame(height: 30)
                    Text(accent.name).font(.geist(11.5, .semibold))
                      .foregroundStyle(accent == appearance.accent ? Palette.fg : Palette.muted)
                  }
                  .padding(6)
                  .background(accent == appearance.accent ? Palette.chipHi : .clear, in: .rounded(Radius.inner))
                }
                .buttonStyle(.plain)
              }
            }
            .padding(.vertical, 8)
          }

          // Developer tools: the share-folder sync, engine switches and checks. Users get
          // their models from each workflow (Workflows › model files).
          if BuildFlavor.devTools {
          section("externaldrive", "Models", modelsSummary) {
            row("MOSS-Image") { status(MOSSPipeline.missingFiles()) }
            row("Anima Turbo") { status(AnimaPipeline.missingFiles()) }
            row("share folder") {
              Text(ModelSync.hasFolder ? "linked" : "not linked").font(.geist(14, .semibold))
                .foregroundStyle(ModelSync.hasFolder ? Palette.fg : Palette.danger)
            }
            HStack(spacing: 6) {
              Button { linkingFolder = true } label: {
                ChipLabel(symbol: "folder.badge.plus", title: ModelSync.hasFolder ? "Change folder" : "Link folder")
              }
              Button { studio.syncModels() } label: { ChipLabel(symbol: "arrow.triangle.2.circlepath", title: "Sync now") }
                .disabled(!ModelSync.hasFolder)
              Spacer()
            }
            .buttonStyle(.plain)
            .padding(.vertical, 10)
          }
          if let notice = studio.notice {
            Text(notice).font(.geist(12)).foregroundStyle(Palette.muted).frame(maxWidth: .infinity, alignment: .leading)
              .padding(.horizontal, 10)
          }

          section("cpu", "All workflows", "Engine") {
            row("DiT weights (MOSS)") {
              menu(
                [("Automatic", ModelFiles.DiTWeights?.none)] + ModelFiles.DiTWeights.allCases.map { ($0.rawValue, Optional($0)) },
                selection: $store.engine.ditWeights)
            }
            row("weight streaming") {
              menu(
                [("Automatic", Int32?.none)]
                  + EngineSettings.StreamMode.allCases.map { ($0.description, Optional($0.rawValue)) },
                selection: $store.engine.streamMode)
            }
            row("Neural Engine hybrid", divider: false) {
              menu(
                [("Automatic (\(EngineSettings.neuralEngineHybridAuto ? "on" : "off"))", Bool?.none), ("On", Optional(true)),
                 ("Off", Optional(false))],
                selection: $store.engine.neuralEngine)
            }
          }

          section("stethoscope", "Checks and logs", "Diagnostics") {
            NavigationLink {
              DiagnosticsView()
                .toolbar(.visible, for: .navigationBar)
                .preferredColorScheme(.dark)
            } label: {
              row("speed, parity and engine checks", divider: false) {
                Image(systemName: "chevron.right").foregroundStyle(Palette.muted)
              }
            }
            .buttonStyle(.plain)
            .disabled(studio.running)
          }
          }

          // In every build: the last run's log, to send along with a problem.
          if let log = studio.lastLog {
            section("doc.text", "Logs", "Last run") {
              ShareLink(item: log) {
                row("last run's log", divider: false) {
                  Image(systemName: "square.and.arrow.up").foregroundStyle(Palette.muted)
                }
              }
              .buttonStyle(.plain)
            }
          }
        }
        .padding(.bottom, 30)
      }
      .scrollIndicators(.hidden)
    }
    .padding(.horizontal, 8)
    .background(Palette.screen.ignoresSafeArea())
    .toolbar(.hidden, for: .navigationBar)
    .fileImporter(isPresented: $linkingFolder, allowedContentTypes: [.folder]) { result in
      if case .success(let folder) = result {
        do {
          try ModelSync.remember(folder: folder)
          studio.syncModels()
        } catch {
          studio.notice = "Could not link that folder: \(error.localizedDescription)"
        }
      }
    }
  }

  private var modelsSummary: String {
    let ready = [MOSSPipeline.missingFiles(), AnimaPipeline.missingFiles()].filter(\.isEmpty).count
    return "\(ready) of 2 ready"
  }

  private func status(_ missing: [String]) -> some View {
    Text(missing.isEmpty ? "ready" : "\(missing.count) file\(missing.count == 1 ? "" : "s") missing")
      .font(.geist(14, .semibold))
      .foregroundStyle(missing.isEmpty ? Palette.fg : Palette.danger)
  }

  private func section<Content: View>(
    _ symbol: String, _ label: String, _ value: String, @ViewBuilder content: () -> Content
  ) -> some View {
    VStack(spacing: 6) {
      HStack(spacing: 10) {
        IconTile(symbol: symbol, small: true)
        LabelValue(label: label, value: value)
        Spacer()
      }
      .padding(.horizontal, 6)
      .padding(.top, 4)
      VStack(spacing: 0) { content() }
        .padding(.horizontal, 14)
        .panel()
    }
    .shell()
  }

  private func row<Content: View>(_ key: String, divider: Bool = true, @ViewBuilder content: () -> Content) -> some View {
    HStack(spacing: 10) {
      Text(key).font(.geistMono(12.5)).foregroundStyle(Palette.muted)
      Spacer(minLength: 8)
      content()
    }
    .frame(minHeight: 50)
    .contentShape(.rect)
    .overlay(alignment: .bottom) { if divider { Rectangle().fill(Palette.line).frame(height: 1) } }
  }

  private func menu<V: Hashable>(_ options: [(String, V)], selection: Binding<V>) -> some View {
    Menu {
      Picker("", selection: selection) {
        ForEach(options.indices, id: \.self) { i in Text(options[i].0).tag(options[i].1) }
      }
    } label: {
      HStack(spacing: 6) {
        Text(options.first { $0.1 == selection.wrappedValue }?.0 ?? "").font(.geist(14, .semibold))
        Image(systemName: "chevron.up.chevron.down").font(.system(size: 11, weight: .semibold)).foregroundStyle(Palette.muted)
      }
      .foregroundStyle(Palette.fg)
      .padding(.horizontal, 12)
      .frame(minHeight: 34)
      .background(Palette.chip, in: .rounded(Radius.chip))
    }
  }
}
