import Foundation
import Observation

/// One filter term: a tag of some kind, or words in the prompt. No folders: everything is
/// found by combining tokens (all must match).
struct TagToken: Codable, Hashable, Identifiable {
  enum Kind: String, Codable, CaseIterable {
    /// Automatic, from the run.
    case type, model, workflow, size, date
    /// The user's.
    case project, tag
    /// Words in the prompt.
    case prompt
  }
  var kind: Kind
  var value: String
  var id: String { "\(kind.rawValue):\(value)" }

  /// The label shown before the value ("model", "project"…); none for plain tags.
  var label: String? { kind == .tag ? nil : kind.rawValue }
  var display: String { kind == .prompt ? "“\(value)”" : value }
}

/// Date tokens offered in search.
enum DateBucket: String, CaseIterable {
  case today, yesterday, thisWeek = "this week", thisMonth = "this month"

  func contains(_ date: Date) -> Bool {
    let cal = Calendar.current
    switch self {
    case .today: return cal.isDateInToday(date)
    case .yesterday: return cal.isDateInYesterday(date)
    case .thisWeek: return cal.isDate(date, equalTo: Date(), toGranularity: .weekOfYear)
    case .thisMonth: return cal.isDate(date, equalTo: Date(), toGranularity: .month)
    }
  }
}

extension HistoryRecord {
  var modelTag: String { kind == .anima ? "anima" : "moss" }
  var workflowTag: String { workflowName ?? kindLabel }
  var sizeTag: String { width == height ? "\(width)²" : "\(width)×\(height)" }
  var dateTag: String { date.formatted(.dateTime.month(.abbreviated).day()) }
  var userTags: [String] { tags ?? [] }
  var projects: [String] { userTags.compactMap { $0.hasPrefix("project:") ? String($0.dropFirst(8)) : nil } }
  var plainTags: [String] { userTags.filter { !$0.hasPrefix("project:") } }

  /// Tags made from the run itself; shown but not editable.
  var automaticTokens: [TagToken] {
    [
      .init(kind: .type, value: "image"), .init(kind: .model, value: modelTag),
      .init(kind: .workflow, value: workflowTag), .init(kind: .date, value: dateTag), .init(kind: .size, value: sizeTag),
    ]
  }
  var userTokens: [TagToken] {
    projects.map { .init(kind: .project, value: $0) } + plainTags.map { .init(kind: .tag, value: $0) }
  }

  func matches(_ token: TagToken) -> Bool {
    let v = token.value.lowercased()
    switch token.kind {
    case .type: return v == "image"
    case .model: return modelTag == v
    case .workflow: return workflowTag.lowercased() == v
    case .size: return sizeTag == token.value
    case .date:
      if let bucket = DateBucket(rawValue: token.value) { return bucket.contains(date) }
      return dateTag.lowercased() == v
    case .project: return projects.contains { $0.lowercased() == v }
    case .tag: return plainTags.contains { $0.lowercased() == v }
    case .prompt: return prompt.lowercased().contains(v)
    }
  }

  func matches(all tokens: [TagToken]) -> Bool { tokens.allSatisfy(matches) }
}

/// Search over the library: suggestions for typed text, with counts.
enum Search {
  /// Tokens worth suggesting for `text` among `records` (already filtered by the other
  /// tokens), most common first. Empty text suggests the most common tags.
  static func suggestions(_ text: String, records: [HistoryRecord], excluding taken: [TagToken], limit: Int = 12)
    -> [(token: TagToken, count: Int)]
  {
    let query = text.trimmingCharacters(in: .whitespaces).lowercased()
    var candidates = Set<TagToken>()
    for r in records {
      for t in r.automaticTokens where t.kind != .date && t.kind != .type { candidates.insert(t) }
      for t in r.userTokens { candidates.insert(t) }
    }
    for b in DateBucket.allCases { candidates.insert(.init(kind: .date, value: b.rawValue)) }
    if records.contains(where: { $0.matches(TagToken(kind: .type, value: "image")) }) {
      candidates.insert(.init(kind: .type, value: "image"))
    }
    var out: [(TagToken, Int)] = candidates
      .filter { !taken.contains($0) && (query.isEmpty || $0.value.lowercased().contains(query)) }
      .map { t in (t, records.filter { $0.matches(t) }.count) }
      .filter { $0.1 > 0 }
    // Words in prompts, when typed.
    if query.count >= 2 {
      let prompt = TagToken(kind: .prompt, value: query)
      let n = records.filter { $0.matches(prompt) }.count
      if n > 0 { out.append((prompt, n)) }
    }
    return out.sorted {
      let a = $0.0.value.lowercased().hasPrefix(query), b = $1.0.value.lowercased().hasPrefix(query)
      return a != b ? a : $0.1 > $1.1
    }
    .prefix(limit).map { ($0.0, $0.1) }
  }
}

/// A saved filter, shown as a pill under the title.
struct SavedView: Codable, Identifiable, Hashable {
  var id = UUID()
  var name: String
  var tokens: [TagToken]
}

/// The user's views, tag colours and current project, saved between launches.
@Observable
final class TagStore {
  private(set) var views: [SavedView] = []
  /// Colours (hex) for user tags and projects, keyed by tag ("project:teapot", "client").
  private(set) var colors: [String: String] = [:]
  /// New results are tagged with this project.
  var currentProject: String? {
    didSet { UserDefaults.standard.set(currentProject, forKey: "currentProject") }
  }

  /// Presets for tag colours.
  static let palette = ["#3DDC97", "#5AA9FF", "#A98BFF", "#FF6FAE", "#FFB547", "#FFE14D", "#FF8A5C"]

  init() {
    let d = UserDefaults.standard
    views = d.data(forKey: "savedViews").flatMap { try? JSONDecoder().decode([SavedView].self, from: $0) } ?? []
    colors = (d.dictionary(forKey: "tagColors") as? [String: String]) ?? [:]
    currentProject = d.string(forKey: "currentProject")
  }

  func save(view: SavedView) {
    views.append(view)
    persist()
  }

  func delete(view: SavedView) {
    views.removeAll { $0.id == view.id }
    persist()
  }

  func setColor(_ hex: String?, for tag: String) {
    colors[tag] = hex
    UserDefaults.standard.set(colors, forKey: "tagColors")
  }

  /// The colour for a token, if it has one: user colours, then fixed model colours.
  func color(for token: TagToken, workflow: WorkflowFile? = nil) -> String? {
    switch token.kind {
    case .project: return colors["project:\(token.value)"] ?? "#FFB547"
    case .tag: return colors[token.value]
    case .model: return token.value == "anima" ? "#FF6FAE" : "#3DDC97"
    default: return nil
    }
  }

  private func persist() {
    if let data = try? JSONEncoder().encode(views) { UserDefaults.standard.set(data, forKey: "savedViews") }
  }
}
