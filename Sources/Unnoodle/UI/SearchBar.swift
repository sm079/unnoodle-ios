import SwiftUI

/// A compact search field: tokens, then typed text. Used by the gallery and the workflows page.
struct SearchField: View {
  let tokens: [TagToken]
  @Binding var text: String
  var placeholder = "Search"
  var color: (TagToken) -> Color? = { _ in nil }
  var remove: (TagToken) -> Void
  var focus: FocusState<Bool>.Binding
  @Environment(Appearance.self) private var appearance

  var body: some View {
    HStack(spacing: 6) {
      Image(systemName: "magnifyingglass").font(.system(size: 14, weight: .semibold)).foregroundStyle(Palette.muted)
      ScrollView(.horizontal, showsIndicators: false) {
        HStack(spacing: 5) {
          ForEach(tokens) { t in
            Button { remove(t) } label: { TagPill(text: t.display, label: t.label, color: color(t), removable: true) }
              .buttonStyle(.plain)
          }
          TextField(tokens.isEmpty ? placeholder : "", text: $text)
            .font(.geist(15))
            .foregroundStyle(Palette.fg)
            .textInputAutocapitalization(.never)
            .autocorrectionDisabled()
            .focused(focus)
            .frame(minWidth: 90)
        }
      }
    }
    .padding(.leading, 14)
    .padding(.trailing, 8)
    .frame(height: 44)
    // Same surface as the composer's text box, and the same corners as the round buttons
    // beside it.
    .panel(radius: 15, outline: focus.wrappedValue ? appearance.accent.line : Palette.line)
    .tint(appearance.accent.solid)
    .contentShape(.rounded(15))
    .onTapGesture { focus.wrappedValue = true }
  }
}

/// Suggestions under a search field: one line that scrolls sideways.
struct SuggestionRow: View {
  let items: [(token: TagToken, count: Int)]
  var color: (TagToken) -> Color? = { _ in nil }
  var pick: (TagToken) -> Void

  var body: some View {
    ScrollView(.horizontal, showsIndicators: false) {
      HStack(spacing: 6) {
        ForEach(items.indices, id: \.self) { i in
          let item = items[i]
          Button { pick(item.token) } label: {
            TagPill(text: item.token.display, label: item.token.label, color: color(item.token), count: item.count)
          }
          .buttonStyle(.plain)
        }
      }
      .padding(.horizontal, 2)
    }
    .mask(LinearGradient(stops: [.init(color: .black, location: 0.85), .init(color: .clear, location: 1)], startPoint: .leading, endPoint: .trailing))
  }
}
