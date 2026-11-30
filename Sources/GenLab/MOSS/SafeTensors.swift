import Foundation

/// Minimal reader for .safetensors files: an 8-byte little-endian header size,
/// a JSON header mapping names to {dtype, shape, data_offsets}, then raw data.
/// Tensors are read on demand, so multi-gigabyte files are never loaded whole.
final class SafeTensorsFile {
  struct Entry {
    let dtype: String
    let shape: [Int]
    let start: UInt64
    let end: UInt64
    var count: Int { shape.reduce(1, *) }
  }

  enum Failure: Error, CustomStringConvertible {
    case badHeader(String)
    case missing(String)
    case unexpectedType(String, String)

    var description: String {
      switch self {
      case .badHeader(let why): return "bad safetensors header: \(why)"
      case .missing(let name): return "missing tensor \(name)"
      case .unexpectedType(let name, let dtype): return "tensor \(name) has unexpected dtype \(dtype)"
      }
    }
  }

  let url: URL
  let entries: [String: Entry]
  let metadata: [String: String]
  private let handle: FileHandle
  private let dataStart: UInt64

  init(url: URL) throws {
    self.url = url
    handle = try FileHandle(forReadingFrom: url)
    guard let sizeData = try handle.read(upToCount: 8), sizeData.count == 8 else {
      throw Failure.badHeader("file too short")
    }
    let headerSize = sizeData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
    guard headerSize < 512 * 1_048_576,
      let headerData = try handle.read(upToCount: Int(headerSize)),
      headerData.count == Int(headerSize),
      let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
    else { throw Failure.badHeader("unreadable JSON") }
    dataStart = 8 + headerSize
    var entries: [String: Entry] = [:]
    var metadata: [String: String] = [:]
    for (name, value) in json {
      guard let info = value as? [String: Any] else { continue }
      if name == "__metadata__" {
        for (k, v) in info { metadata[k] = v as? String }
        continue
      }
      guard let dtype = info["dtype"] as? String, let shape = info["shape"] as? [Int],
        let offsets = info["data_offsets"] as? [Int], offsets.count == 2
      else { throw Failure.badHeader("entry \(name)") }
      entries[name] = Entry(
        dtype: dtype, shape: shape, start: UInt64(offsets[0]), end: UInt64(offsets[1]))
    }
    self.entries = entries
    self.metadata = metadata
  }

  deinit { try? handle.close() }

  func entry(_ name: String) throws -> Entry {
    guard let entry = entries[name] else { throw Failure.missing(name) }
    return entry
  }

  /// Raw bytes of a tensor.
  func data(_ name: String) throws -> Data {
    let entry = try entry(name)
    try handle.seek(toOffset: dataStart + entry.start)
    let size = Int(entry.end - entry.start)
    guard let data = try handle.read(upToCount: size), data.count == size else {
      throw Failure.badHeader("short read for \(name)")
    }
    return data
  }

  /// A tensor converted to Float, from F32, F16 or BF16 storage.
  func floats(_ name: String) throws -> [Float] {
    let entry = try entry(name)
    let raw = try data(name)
    var out = [Float](repeating: 0, count: entry.count)
    raw.withUnsafeBytes { bytes in
      switch entry.dtype {
      case "F32":
        let p = bytes.bindMemory(to: Float.self)
        for i in 0..<out.count { out[i] = p[i] }
      case "F16":
        let p = bytes.bindMemory(to: Float16.self)
        for i in 0..<out.count { out[i] = Float(p[i]) }
      case "BF16":
        let p = bytes.bindMemory(to: UInt16.self)
        for i in 0..<out.count { out[i] = Float(bitPattern: UInt32(p[i]) << 16) }
      default:
        break
      }
    }
    guard ["F32", "F16", "BF16"].contains(entry.dtype) else {
      throw Failure.unexpectedType(name, entry.dtype)
    }
    return out
  }

  /// A UTF-8 string stored as a U8 tensor (ComfyUI quantization configs).
  func string(_ name: String) -> String? {
    guard let data = try? data(name) else { return nil }
    return String(data: data, encoding: .utf8)
  }
}
