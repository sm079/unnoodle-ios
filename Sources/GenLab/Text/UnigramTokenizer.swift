import Foundation

/// SentencePiece Unigram tokenizer read from a Hugging Face tokenizer.json (T5's): text is
/// normalized (NFKC, standing in for the precompiled charmap), split on whitespace, each
/// word gets the "▁" prefix, and is cut into the pieces with the highest total score
/// (Viterbi). Unknown characters become <unk>, consecutive ones fused. "</s>" is appended.
final class UnigramTokenizer {
  private var pieces: [String: (id: Int32, score: Double)] = [:]
  private var maxPieceLength = 1
  private let unknownID: Int32
  private let unknownScore: Double
  private let endID: Int32?

  convenience init(url: URL) throws { try self.init(data: Data(contentsOf: url)) }

  init(data: Data) throws {
    guard
      let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
      let model = json["model"] as? [String: Any],
      let vocab = model["vocab"] as? [[Any]]
    else { throw PipelineError("not a Unigram tokenizer.json") }
    var minScore = 0.0
    for (index, entry) in vocab.enumerated() {
      guard entry.count == 2, let piece = entry[0] as? String, let score = entry[1] as? Double
      else { continue }
      pieces[piece] = (Int32(index), score)
      minScore = min(minScore, score)
      maxPieceLength = max(maxPieceLength, piece.count)
    }
    unknownID = Int32(model["unk_id"] as? Int ?? 2)
    // As sentencepiece: an unknown character costs more than any known piece.
    unknownScore = minScore - 10
    endID = pieces["</s>"]?.id
      ?? ((json["added_tokens"] as? [[String: Any]])?.first { $0["content"] as? String == "</s>" }?["id"]
        as? Int).map(Int32.init)
  }

  func encode(_ text: String, addEnd: Bool = true) -> [Int32] {
    let normalized = text.precomposedStringWithCompatibilityMapping
    var ids: [Int32] = []
    for word in normalized.split(whereSeparator: { $0.isWhitespace }) {
      ids += viterbi(Array("▁" + word))
    }
    if addEnd, let endID { ids.append(endID) }
    return ids
  }

  private func viterbi(_ chars: [Character]) -> [Int32] {
    let n = chars.count
    var best = [Double](repeating: -.infinity, count: n + 1)
    var back = [(start: Int, id: Int32)](repeating: (0, 0), count: n + 1)
    best[0] = 0
    for end in 1...n {
      for length in 1...min(maxPieceLength, end) {
        let start = end - length
        guard best[start] > -.infinity else { continue }
        let piece = String(chars[start..<end])
        if let match = pieces[piece] {
          let score = best[start] + match.score
          if score > best[end] { best[end] = score; back[end] = (start, match.id) }
        } else if length == 1 {
          let score = best[start] + unknownScore
          if score > best[end] { best[end] = score; back[end] = (start, unknownID) }
        }
      }
    }
    var ids: [Int32] = []
    var end = n
    while end > 0 {
      let step = back[end]
      // Fuse runs of unknown characters into one <unk>.
      if !(step.id == unknownID && ids.last == unknownID) { ids.append(step.id) }
      end = step.start
    }
    return ids.reversed()
  }
}
