import Foundation

/// Byte-level BPE tokenizer reading a Hugging Face tokenizer.json (Qwen style):
/// NFC normalization, regex pre-tokenization, GPT-2 byte-to-unicode mapping, and
/// merges applied by rank.
final class BPETokenizer {
  enum Failure: Error { case unreadable(String) }

  private let vocab: [String: Int32]
  private let ranks: [String: Int]
  private let pattern: NSRegularExpression
  private let byteToUnicode: [Character]
  private let special: [String: Int32]
  private var cache: [String: [Int32]] = [:]

  convenience init(url: URL) throws { try self.init(data: Data(contentsOf: url)) }

  init(data: Data) throws {
    guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      let model = json["model"] as? [String: Any],
      let vocab = model["vocab"] as? [String: Int],
      let merges = model["merges"] as? [Any]
    else { throw Failure.unreadable("tokenizer.json") }
    self.vocab = vocab.mapValues { Int32($0) }
    var ranks: [String: Int] = [:]
    ranks.reserveCapacity(merges.count)
    for (rank, merge) in merges.enumerated() {
      if let pair = merge as? [String], pair.count == 2 {
        ranks[pair[0] + " " + pair[1]] = rank
      } else if let line = merge as? String {
        ranks[line] = rank
      }
    }
    self.ranks = ranks
    var special: [String: Int32] = [:]
    for token in json["added_tokens"] as? [[String: Any]] ?? [] {
      if let content = token["content"] as? String, let id = token["id"] as? Int {
        special[content] = Int32(id)
      }
    }
    self.special = special
    // The split pattern from the pre-tokenizer; Qwen's is the default.
    var regex =
      #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    if let pre = json["pre_tokenizer"] as? [String: Any],
      let steps = pre["pretokenizers"] as? [[String: Any]],
      let split = steps.first(where: { $0["type"] as? String == "Split" }),
      let p = split["pattern"] as? [String: Any], let r = p["Regex"] as? String
    {
      regex = r
    }
    pattern = try NSRegularExpression(pattern: regex)
    // GPT-2 byte-to-unicode table: printable bytes map to themselves, the rest to 256+.
    var table = [Character](repeating: " ", count: 256)
    var printable = Set<Int>()
    for range in [33...126, 161...172, 174...255] { printable.formUnion(range) }
    var next = 256
    for b in 0..<256 {
      if printable.contains(b) {
        table[b] = Character(Unicode.Scalar(UInt32(b))!)
      } else {
        table[b] = Character(Unicode.Scalar(UInt32(next))!)
        next += 1
      }
    }
    byteToUnicode = table
  }

  func specialToken(_ content: String) -> Int32? { special[content] }

  /// Token ids for plain text (no special tokens inside).
  func encode(_ text: String) -> [Int32] {
    let normalized = text.precomposedStringWithCanonicalMapping
    let ns = normalized as NSString
    var ids: [Int32] = []
    for match in pattern.matches(in: normalized, range: NSRange(location: 0, length: ns.length)) {
      let piece = ns.substring(with: match.range)
      ids += encodePiece(piece)
    }
    return ids
  }

  /// MOSS-Image's prompt: Qwen chat template with an open think block.
  func mossPrompt(_ prompt: String) -> [Int32] {
    let start = special["<|im_start|>"] ?? 248_045
    let end = special["<|im_end|>"] ?? 248_046
    let think = special["<think>"] ?? 248_068
    let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
    return [start] + encode("user\n" + text) + [end] + encode("\n") + [start]
      + encode("assistant\n") + [think] + encode("\n")
  }

  private func encodePiece(_ piece: String) -> [Int32] {
    if let cached = cache[piece] { return cached }
    let mapped = String(piece.utf8.map { byteToUnicode[Int($0)] })
    var parts = mapped.map { String($0) }
    while parts.count > 1 {
      var best = Int.max
      var bestIndex = -1
      for i in 0..<(parts.count - 1) {
        if let rank = ranks[parts[i] + " " + parts[i + 1]], rank < best {
          best = rank
          bestIndex = i
        }
      }
      if bestIndex < 0 { break }
      let merged = parts[bestIndex] + parts[bestIndex + 1]
      // Merge every occurrence of this pair, left to right.
      var next: [String] = []
      next.reserveCapacity(parts.count)
      var i = 0
      while i < parts.count {
        if i < parts.count - 1, parts[i] + parts[i + 1] == merged,
          ranks[parts[i] + " " + parts[i + 1]] == best
        {
          next.append(merged)
          i += 2
        } else {
          next.append(parts[i])
          i += 1
        }
      }
      parts = next
    }
    let ids = parts.compactMap { vocab[$0] }
    cache[piece] = ids
    return ids
  }
}
