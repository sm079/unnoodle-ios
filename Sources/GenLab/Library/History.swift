import Foundation
import ImageIO
import Observation
import UIKit

/// One saved result: the PNG in Documents/Images and what made it.
struct HistoryRecord: Codable, Identifiable, Equatable {
  var id = UUID()
  /// File name inside Documents/Images.
  var file: String
  var date: Date
  var prompt: String
  var kind: WorkflowKind?
  var width: Int
  var height: Int
  var seconds: Double?
  var settings: RunSettings?
  /// The workflow that made it (id and name as they were then).
  var workflowID: String?
  var workflowName: String?
  /// Tags the user gave it; projects are "project:<name>".
  var tags: [String]?

  var model: ImageModel { kind == .anima ? .anima : .moss }

  /// Short label for the kind of run, as shown on thumbnails.
  var kindLabel: String {
    switch kind {
    case .moss: "MOSS"
    case .anima: "Anima"
    case .edit: "Edit"
    case .repaint: "Paint"
    case nil: "Image"
    }
  }

  var url: URL { History.folder.appendingPathComponent(file) }
}

/// Every result the app has made, newest first, kept in Documents/Images/history.json.
/// PNGs in the folder without a record (from before the history existed) are listed too.
@Observable
final class History {
  static var folder: URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
      .appendingPathComponent("Images", isDirectory: true)
  }
  private static var indexFile: URL { folder.appendingPathComponent("history.json") }

  private(set) var records: [HistoryRecord] = []

  init() { load() }

  func load() {
    let decoder = JSONDecoder()
    decoder.dateDecodingStrategy = .iso8601
    var loaded =
      (try? Data(contentsOf: Self.indexFile)).flatMap { try? decoder.decode([HistoryRecord].self, from: $0) } ?? []
    let fm = FileManager.default
    loaded.removeAll { !fm.fileExists(atPath: $0.url.path) }
    let known = Set(loaded.map(\.file))
    let keys: [URLResourceKey] = [.contentModificationDateKey]
    let files = (try? fm.contentsOfDirectory(at: Self.folder, includingPropertiesForKeys: keys)) ?? []
    for file in files where file.pathExtension.lowercased() == "png" && !known.contains(file.lastPathComponent) {
      let date = (try? file.resourceValues(forKeys: Set(keys)))?.contentModificationDate ?? .distantPast
      let size = Self.pixelSize(file) ?? (0, 0)
      loaded.append(
        HistoryRecord(file: file.lastPathComponent, date: date, prompt: "", width: size.0, height: size.1))
    }
    records = loaded.sorted { $0.date > $1.date }
  }

  func add(_ record: HistoryRecord) {
    records.insert(record, at: 0)
    save()
  }

  func update(_ record: HistoryRecord) {
    guard let i = records.firstIndex(where: { $0.id == record.id }) else { return }
    records[i] = record
    save()
  }

  func delete(_ record: HistoryRecord) {
    try? FileManager.default.removeItem(at: record.url)
    records.removeAll { $0.id == record.id }
    Thumbnails.shared.forget(record.url)
    save()
  }

  private func save() {
    let encoder = JSONEncoder()
    encoder.dateEncodingStrategy = .iso8601
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try? FileManager.default.createDirectory(at: Self.folder, withIntermediateDirectories: true)
    if let data = try? encoder.encode(records) { try? data.write(to: Self.indexFile, options: .atomic) }
  }

  /// Expected seconds for a run: the median of recent matching runs (same workflow, size
  /// within 10%, same steps), else a typical time scaled by pixels and steps.
  func estimate(kind: WorkflowKind, pixels: Int, steps: Int) -> Double {
    let matching = records.lazy.filter {
      $0.kind == kind && $0.seconds != nil && $0.settings?.sampler.steps == steps
        && abs(Double($0.width * $0.height) / Double(max(pixels, 1)) - 1) < 0.1
    }.prefix(5).compactMap(\.seconds).sorted()
    if !matching.isEmpty { return matching[matching.count / 2] }
    // Typical times on iPhone 17 (fixed cost + cost per step at the reference size).
    let (fixed, perStep, reference): (Double, Double, Double) =
      switch kind {
      case .moss: (14, 8, 768 * 768)
      case .anima: (6, 4.6, 1024 * 1024)
      case .edit: (24, 10.5, 768 * 768)
      case .repaint: (22, 10.5, 768 * 768)
      }
    return fixed + perStep * Double(steps) * Double(pixels) / reference
  }

  private static func pixelSize(_ url: URL) -> (Int, Int)? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
      let w = props[kCGImagePropertyPixelWidth] as? Int, let h = props[kCGImagePropertyPixelHeight] as? Int
    else { return nil }
    return (w, h)
  }
}

/// Downsampled images for the library grid, cached in memory.
final class Thumbnails: @unchecked Sendable {
  static let shared = Thumbnails()
  private let cache = NSCache<NSString, UIImage>()
  private var sizes: [URL: Set<Int>] = [:]
  private let lock = NSLock()

  func image(_ url: URL, maxPixels: Int = 600) -> UIImage? {
    let key = "\(url.path)#\(maxPixels)" as NSString
    if let cached = cache.object(forKey: key) { return cached }
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    let options: [CFString: Any] = [
      kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: maxPixels,
      kCGImageSourceCreateThumbnailWithTransform: true,
    ]
    guard let cg = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
    let image = UIImage(cgImage: cg)
    cache.setObject(image, forKey: key)
    lock.withLock { sizes[url, default: []].insert(maxPixels) }
    return image
  }

  func forget(_ url: URL) {
    let known = lock.withLock { sizes.removeValue(forKey: url) ?? [] }
    for size in known { cache.removeObject(forKey: "\(url.path)#\(size)" as NSString) }
  }
}
