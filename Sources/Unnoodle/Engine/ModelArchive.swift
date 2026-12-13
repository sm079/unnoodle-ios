import Foundation
import SQLite3

/// Single-file model stores (tools/unnoodle/store.py make_single_file): an s4nnc store whose
/// tensor data follows the SQLite part in the same file (s4nnc's trailer layout, found
/// through header bytes 60-63), plus extra blobs (embedding tables, tokenizers) listed in a
/// `genlab_blobs` table with offsets relative to the start of the tensor data. (The table
/// name dates from the app's earlier name; it is part of the file format, so it stays and
/// existing model files keep loading.)
enum ModelArchive {
  /// Where the tensor data starts, or nil for a plain store.
  static func trailerOffset(_ url: URL) -> Int? {
    guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? handle.close() }
    guard let header = try? handle.read(upToCount: 64), header.count == 64 else { return nil }
    let offset = header[60..<64].reduce(0) { $0 << 8 | Int($1) }
    return offset > 0 ? offset : nil
  }

  /// Absolute byte range of a blob in the file.
  static func blob(_ name: String, in url: URL) throws -> (offset: Int, length: Int) {
    guard let trailer = trailerOffset(url) else {
      throw PipelineError("\(url.lastPathComponent) is not a single-file model")
    }
    var db: OpaquePointer?
    guard sqlite3_open_v2(url.path, &db, SQLITE_OPEN_READONLY, nil) == SQLITE_OK else {
      sqlite3_close(db)
      throw PipelineError("cannot open \(url.lastPathComponent)")
    }
    defer { sqlite3_close(db) }
    var statement: OpaquePointer?
    guard
      sqlite3_prepare_v2(db, "SELECT offset, length FROM genlab_blobs WHERE name = ?", -1, &statement, nil)
        == SQLITE_OK
    else { throw PipelineError("\(url.lastPathComponent) has no blob table") }
    defer { sqlite3_finalize(statement) }
    let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    sqlite3_bind_text(statement, 1, name, -1, transient)
    guard sqlite3_step(statement) == SQLITE_ROW else {
      throw PipelineError("\(url.lastPathComponent) has no \(name)")
    }
    return (trailer + Int(sqlite3_column_int64(statement, 0)), Int(sqlite3_column_int64(statement, 1)))
  }

  /// A small blob's bytes (tokenizers), copied out.
  static func data(_ name: String, in url: URL) throws -> Data {
    // Read just the blob: mapping a whole multi-GB file fails on iOS.
    let range = try blob(name, in: url)
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    try handle.seek(toOffset: UInt64(range.offset))
    guard let data = try handle.read(upToCount: range.length), data.count == range.length else {
      throw PipelineError("\(url.lastPathComponent): \(name) is truncated")
    }
    return data
  }
}
