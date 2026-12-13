"""Writes s4nnc DynamicGraph.Store files: a SQLite `tensors` table plus a -tensordata
file for large weights, laid out exactly as s4nnc writes them.

Formats for 2-D weights:
  * i8x: int8 per row with one fp16 scale per row, as ccv_nnc_quantize_8i_rowwise fits
    them. Payload: int8 values padded to a multiple of 128, then the fp16 scales. Row
    {u64 offset, u64 length}, identifier 0x8a1e9b | 0x10000000. ccv multiplies these with
    int8 matmuls on the GPU's neural accelerators.
  * q8p: 8-bit palettized, a 256-entry fp16 codebook per 16,384 weights and one uint8
    index per weight. Row {u32 block size, pad, u64 offset, u64 length}, identifier
    0x8a1e8b | 0x10000000. Decoded to fp16 before each matmul.
  * plain fp16 (or fp32) inside the SQLite row.

Parameter ids follow s4nnc: "__<graph>__[t-<model name>-0-<index>]", index 0 for a
weight and 1 for a bias. Write tensors in the order the model uses them: on-device
streaming reads the external file front to back.
"""
import math
import os
import sqlite3
import struct

import torch

from .quant import BLOCK, kmeans_q8p, quantize_8i_rowwise

CHUNK = 16_384        # -tensordata offset alignment (s4nnc chunkSize)
CPU_MEMORY = 0x1
FORMAT_NCHW, FORMAT_NHWC = 0x01, 0x02
DTYPE_F16 = 0x20000
Q8P_EXTERNAL = 0x8A1E8B | 0x1000_0000
I8X_EXTERNAL = 0x8A1E9B | 0x1000_0000



def dims_blob(dims):
    dims = list(dims) + [0] * (12 - len(dims))
    return struct.pack("<12i", *dims)



DTYPE_F32 = 0x04000



def param_key(graph, name, index=0):
    """s4nnc's id for parameter `index` of the model called `name` in `graph`."""
    return f"__{graph}__[t-{name}-0-{index}]"


class StoreWriter:
    """Writes an s4nnc DynamicGraph.Store: SQLite `tensors` rows plus a
    -tensordata file for q8p payloads."""

    def __init__(self, path):
        self.path = path
        self.data_path = path + "-tensordata"
        for p in (path, self.data_path):
            if os.path.exists(p):
                os.remove(p)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS tensors (name TEXT, type INTEGER, "
                        "format INTEGER, datatype INTEGER, dim BLOB, data BLOB, "
                        "PRIMARY KEY (name))")
        self.external = None
        self.worst = (0.0, "")

    def _insert(self, row):
        self.db.execute("REPLACE INTO tensors (name, type, format, datatype, dim, data) "
                        "VALUES (?, ?, ?, ?, ?, ?)", row)

    def plain(self, key, tensor, dims, fmt=FORMAT_NCHW, float32=False):
        t = tensor.to(torch.float32 if float32 else torch.float16).contiguous()
        assert t.numel() == math.prod(dims), (key, t.shape, dims)
        self._insert((key, CPU_MEMORY, fmt, DTYPE_F32 if float32 else DTYPE_F16,
                      dims_blob(dims), t.cpu().numpy().tobytes()))

    def q8p(self, key, tensor, label=""):
        """2-D weight as q8p in the external data file."""
        t16 = tensor.to(torch.float16).contiguous()
        rows, cols = t16.shape
        payload, decoded = kmeans_q8p(t16.reshape(-1))
        err = ((decoded.float() - t16.reshape(-1).float()).norm() / t16.float().norm()).item()
        self.worst = max(self.worst, (err, label or key))
        offset = self._external(payload)
        record = struct.pack("<IIQQ", BLOCK, 0, offset, len(payload))
        self._insert((key, (Q8P_EXTERNAL << 32) | CPU_MEMORY, FORMAT_NCHW, DTYPE_F16,
                      dims_blob((rows, cols)), record))

    def _external(self, payload):
        if self.external is None:
            self.external = open(self.data_path, "wb")
        offset = (self.external.tell() + CHUNK - 1) // CHUNK * CHUNK
        self.external.seek(offset)
        self.external.write(payload)
        return offset

    def i8x(self, key, tensor, label=""):
        """2-D weight as int8 rows with fp16 row scales in the external data file."""
        w = tensor.to(torch.float32).contiguous()
        rows, cols = w.shape
        q, scales = quantize_8i_rowwise(w)
        decoded = q.float() * scales.float()[:, None]
        err = ((decoded - w).norm() / w.norm()).item()
        self.worst = max(self.worst, (err, label or key))
        count = rows * cols
        values = q.cpu().numpy().tobytes()
        payload = values + bytes(((count + 127) & -128) - count) + scales.cpu().numpy().tobytes()
        offset = self._external(payload)
        record = struct.pack("<QQ", offset, len(payload))
        self._insert((key, (I8X_EXTERNAL << 32) | CPU_MEMORY, FORMAT_NCHW, DTYPE_F16,
                      dims_blob((rows, cols)), record))

    def close(self):
        self.db.commit()
        self.db.close()
        if self.external is not None:
            self.external.close()
        size = os.path.getsize(self.path)
        if os.path.exists(self.data_path):
            size += os.path.getsize(self.data_path)
        return size



def write_embedding_table(path, weight, convrot=False):
    """Token embeddings as int8 rows with fp32 row scales, the raw file the app looks rows
    up in: header "QEMB", u32 vocab, u32 width, u32 flags (bit 0: rows ConvRot-256
    rotated), then the int8 rows, then the scales. `weight` is int8 with scales already
    (a (q, scales) pair) or a float tensor that is quantized here."""
    if isinstance(weight, tuple):
        q, scales = weight
    else:
        w = weight.float().cpu()
        scales = w.abs().amax(1).clamp(min=1e-12) / 127
        q = (w / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
    vocab, width = q.shape
    with open(path, "wb") as e:
        e.write(b"QEMB" + struct.pack("<III", vocab, width, 1 if convrot else 0))
        e.write(q.contiguous().cpu().numpy().tobytes())
        e.write(scales.float().contiguous().cpu().numpy().astype("<f4").tobytes())
    return vocab, width


def interleave_head_rows(t, heads, head_dim, row_start=0):
    """Rotary pairs (j, j + head_dim/2) of each head become adjacent rows (2j, 2j+1), so the
    app can rotate with an interleaved cos/sin table. Works on weight rows or 1-D gains."""
    t = t.clone()
    half = head_dim // 2
    for h in range(heads):
        base = row_start + h * head_dim
        block = t[base:base + head_dim].clone()
        t[base:base + head_dim:2] = block[:half]
        t[base + 1:base + head_dim:2] = block[half:]
    return t


TRAILER_ALIGNMENT = 16_384


def make_single_file(sqlite_path, data_path, out, blobs=()):
    """One file per component, as s4nnc's Store.makeTrailerStore: the SQLite store, zero
    padding to a 16 KiB boundary, then the external tensor data; the boundary's offset goes
    big-endian into header bytes 60-63, where s4nnc's openStore finds it. External offsets
    stay relative to the tensor data, so streaming works unchanged.

    `blobs` are (name, bytes or path) appended after the tensor data (embedding tables,
    tokenizers) and listed in a `genlab_blobs` table (name, offset, length), offsets
    relative to the tensor data like the tensors'. s4nnc ignores the extra table. (The
    table name dates from the app's earlier name; it is part of the file format.)"""
    data_size = os.path.getsize(data_path) if data_path and os.path.exists(data_path) else 0
    entries = []
    position = data_size
    for name, blob in blobs:
        position = (position + TRAILER_ALIGNMENT - 1) // TRAILER_ALIGNMENT * TRAILER_ALIGNMENT
        length = len(blob) if isinstance(blob, (bytes, bytearray)) else os.path.getsize(blob)
        entries.append((name, position, length, blob))
        position += length
    db = sqlite3.connect(sqlite_path)
    db.execute("CREATE TABLE IF NOT EXISTS genlab_blobs (name TEXT PRIMARY KEY, offset INTEGER, length INTEGER)")
    db.execute("DELETE FROM genlab_blobs")
    db.executemany("INSERT INTO genlab_blobs VALUES (?, ?, ?)", [(n, o, l) for n, o, l, _ in entries])
    db.commit()
    db.execute("VACUUM")
    db.close()
    sqlite_size = os.path.getsize(sqlite_path)
    trailer = (sqlite_size + TRAILER_ALIGNMENT - 1) // TRAILER_ALIGNMENT * TRAILER_ALIGNMENT
    assert trailer <= 0xFFFF_FFFF, "SQLite part too large for a trailer store"
    with open(out, "wb") as o:
        with open(sqlite_path, "rb") as f:
            o.write(f.read())
        o.write(bytes(trailer - sqlite_size))
        if data_size:
            with open(data_path, "rb") as f:
                while chunk := f.read(64 << 20):
                    o.write(chunk)
        end = data_size
        for _, offset, length, blob in entries:
            o.write(bytes(offset - end))
            if isinstance(blob, (bytes, bytearray)):
                o.write(blob)
            else:
                with open(blob, "rb") as f:
                    while chunk := f.read(64 << 20):
                        o.write(chunk)
            end = offset + length
        o.seek(60)
        o.write(struct.pack(">I", trailer))
    return os.path.getsize(out)


def embedding_table_bytes(weight, convrot=False):
    """The QEMB layout of write_embedding_table, as bytes (for a single-file blob)."""
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False) as t:
        path = t.name
    write_embedding_table(path, weight, convrot)
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    return data
