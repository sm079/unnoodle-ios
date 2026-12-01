"""Convert a MOSS-Image transformer checkpoint into the app's s4nnc store, on a PC.

Writes <out>.ckpt (SQLite, as s4nnc's DynamicGraph.Store) and <out>.ckpt-tensordata
(external data), laid out exactly as s4nnc writes them with codec [.q8p, .externalData]:

  * 2-D weights of the 42 blocks: q8p, 8-bit palettized. Each run of 16,384 consecutive weights has a
    256-entry fp16 codebook (fitted here by k-means on the GPU) and one uint8 index
    per weight. The payload sits in -tensordata at a 16 KiB-aligned offset; the SQLite
    row holds {u32 block size, pad, u64 offset, u64 length} with identifier
    0x8a1e8b | 0x10000000.
  * Everything else (embedders, time/modulation projections, biases, norm gains):
    plain fp16 in the SQLite row.

Parameter ids match the app's MOSSDiT graph, where every Dense/Parameter is named
after its source tensor: "__dit__[t-<source>-0-0]" (weight) and "-0-1" (bias).
q/k projection rows and q/k norm gains are permuted for interleaved rotary pairs.

Source: a ComfyUI checkpoint with bf16 tensors and int8_tensorwise (+ ConvRot)
quantized block projections.

Usage:
  python convert_moss.py <source.safetensors> <out.ckpt>
"""
import json
import math
import os
import sqlite3
import struct
import sys
import time

import torch
from safetensors import safe_open

WIDTH, FFN, HEADS, HEAD_DIM, LAYERS = 3072, 8192, 24, 128, 42
BLOCK = 16_384        # weights per q8p codebook
CHUNK = 16_384        # -tensordata offset alignment (s4nnc chunkSize)
CPU_MEMORY = 0x1
FORMAT_NCHW, FORMAT_NHWC = 0x01, 0x02
DTYPE_F16 = 0x20000
Q8P_EXTERNAL = 0x8A1E8B | 0x1000_0000


def bindings():
    """(source base, slot, transforms, shape kind) for every tensor of MOSSDiT, in the
    same set the app builds. slot: 'weight' | 'bias' | 'param'."""
    out = []

    def dense(base, bias=True, transforms=()):
        out.append((base, "weight", transforms))
        if bias:
            out.append((base, "bias", transforms))

    def norm(base, per_head=False):
        out.append((base, "param_head" if per_head else "param", ("qk_norm",) if per_head else ()))

    dense("time_embedding.0")
    dense("time_embedding.2")
    dense("shared_block_modulation")
    dense("video_embedder")
    dense("text_embedder.proj")
    for i in range(2):
        p = f"text_embedder.blocks.{i}"
        norm(p + ".norm1")
        dense(p + ".qkv", transforms=(("qk_rows", 0), ("qk_rows", WIDTH)))
        norm(p + ".q_norm", per_head=True)
        norm(p + ".k_norm", per_head=True)
        dense(p + ".proj")
        norm(p + ".norm2")
        dense(p + ".ffn_up")
        dense(p + ".ffn_gate")
        dense(p + ".ffn_down")
    for layer in range(LAYERS):
        p = f"layers.{layer}"
        norm(p + ".norm1")
        dense(p + ".proj.qkv", bias=False, transforms=(("qk_rows", 0), ("qk_rows", WIDTH)))
        norm(p + ".q_norm", per_head=True)
        norm(p + ".k_norm", per_head=True)
        dense(p + ".proj.o", bias=False)
        norm(p + ".norm2")
        dense(p + ".proj.ffn_up_gate", bias=False)
        dense(p + ".proj.ffn_down", bias=False)
    dense("video_head_modulation")
    norm("final_norm_video")
    dense("final_linear_video", bias=False)
    return out


def hadamard(size, device):
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=torch.float64, device=device)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return (h / math.sqrt(size)).float()


def interleave_rows(t, row_start, heads):
    """Rows of each 128-channel head: pair (p, p+64) becomes (2p, 2p+1)."""
    t = t.clone()
    d = HEAD_DIM
    for h in range(heads):
        base = row_start + h * d
        block = t[base:base + d].clone()
        t[base:base + d:2] = block[: d // 2]
        t[base + 1:base + d:2] = block[d // 2:]
    return t


class Source:
    def __init__(self, path, device):
        self.f = safe_open(path, framework="pt", device="cpu")
        self.keys = set(self.f.keys())
        self.device = device
        self.h = {}

    def quant_config(self, base):
        key = base + ".comfy_quant"
        if key not in self.keys:
            return None
        return json.loads(bytes(self.f.get_tensor(key).tolist()).decode())

    def tensor(self, base, slot):
        name = base + (".bias" if slot == "bias" else ".weight")
        t = self.f.get_tensor(name)
        conf = self.quant_config(base) if slot == "weight" else None
        if conf is None:
            return t.to(self.device, torch.float32)
        assert conf["format"] == "int8_tensorwise", conf
        scale = self.f.get_tensor(base + ".weight_scale").to(self.device, torch.float32)
        w = t.to(self.device, torch.float32) * scale
        if conf.get("convrot"):
            g = int(conf.get("convrot_groupsize", 256))
            if g not in self.h:
                self.h[g] = hadamard(g, self.device)
            rows, cols = w.shape
            w = (w.reshape(rows, cols // g, g) @ self.h[g]).reshape(rows, cols)
        return w


@torch.no_grad()
def kmeans_q8p(values, iterations=20, batch=2048):
    """values: 1-D fp16 tensor on the GPU. Returns the q8p payload (bytes) and the
    decoded tensor for error checks."""
    n = values.numel()
    blocks = (n + BLOCK - 1) // BLOCK
    parts = []
    decoded = torch.empty(n, dtype=torch.float16, device=values.device)
    full = n // BLOCK

    def encode(x):  # x: [B, L] fp32
        b, length = x.shape
        # Seed half the codebook at quantiles and half evenly over the range: quantiles
        # alone leave the tails with no entries, which Lloyd steps barely repair.
        sorted_x, _ = torch.sort(x, dim=1)
        q = ((torch.arange(128, device=x.device) + 0.5) / 128 * length).long().clamp_(max=length - 1)
        lo, hi = sorted_x[:, :1], sorted_x[:, -1:]
        even = lo + (hi - lo) * (torch.arange(128, device=x.device) + 0.5) / 128
        c, _ = torch.sort(torch.cat((sorted_x[:, q], even), 1), dim=1)
        for _ in range(iterations):
            mid = (c[:, 1:] + c[:, :-1]) * 0.5
            a = torch.searchsorted(mid.contiguous(), x.contiguous())
            sums = torch.zeros(b, 256, device=x.device).scatter_add_(1, a, x)
            counts = torch.zeros(b, 256, device=x.device).scatter_add_(1, a, torch.ones_like(x))
            c = torch.where(counts > 0, sums / counts.clamp(min=1), c)
            c, _ = torch.sort(c, dim=1)
        c16 = c.half()
        mid = (c16.float()[:, 1:] + c16.float()[:, :-1]) * 0.5
        a = torch.searchsorted(mid.contiguous(), x.contiguous())
        return c16, a.to(torch.uint8), torch.gather(c16, 1, a)

    flat = values.float()
    for start in range(0, full, batch):
        stop = min(full, start + batch)
        x = flat[start * BLOCK:stop * BLOCK].view(stop - start, BLOCK)
        c16, idx, dec = encode(x)
        decoded[start * BLOCK:stop * BLOCK] = dec.reshape(-1)
        cb = c16.cpu().numpy().view("uint8").reshape(stop - start, 512)
        ib = idx.cpu().numpy()
        for row in range(stop - start):
            parts.append(cb[row].tobytes())
            parts.append(ib[row].tobytes())
    if full < blocks:
        x = flat[full * BLOCK:].view(1, -1)
        c16, idx, dec = encode(x)
        decoded[full * BLOCK:] = dec.reshape(-1)
        parts.append(c16.cpu().numpy().view("uint8").tobytes())
        parts.append(idx.cpu().numpy().tobytes())
    payload = b"".join(parts)
    assert len(payload) == n + blocks * 256 * 2, (len(payload), n, blocks)
    return payload, decoded


def dims_blob(dims):
    dims = list(dims) + [0] * (12 - len(dims))
    return struct.pack("<12i", *dims)


DTYPE_F32 = 0x04000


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
        if self.external is None:
            self.external = open(self.data_path, "wb")
        offset = (self.external.tell() + CHUNK - 1) // CHUNK * CHUNK
        self.external.seek(offset)
        self.external.write(payload)
        record = struct.pack("<IIQQ", BLOCK, 0, offset, len(payload))
        self._insert((key, (Q8P_EXTERNAL << 32) | CPU_MEMORY, FORMAT_NCHW, DTYPE_F16,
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


def main(src, out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = Source(src, device)
    store = StoreWriter(out)
    items = bindings()
    start = time.time()
    for i, (base, slot, transforms) in enumerate(items):
        t = source.tensor(base, "bias" if slot == "bias" else "weight")
        for transform in transforms:
            if transform == "qk_norm":
                t = interleave_rows(t.reshape(-1), 0, 1)
            else:
                _, row_start = transform
                t = interleave_rows(t, row_start, HEADS)
        index = 1 if slot == "bias" else 0
        key = f"__dit__[t-{base}-0-{index}]"
        if slot == "weight" and base.startswith("layers."):
            # Block projections (93% of the weights) as q8p. The embedders, time and
            # modulation projections have extreme outliers and stay fp16.
            store.q8p(key, t, label=base)
        elif slot == "weight":
            store.plain(key, t, tuple(t.shape))
        elif slot == "bias":
            store.plain(key, t, (t.numel(),))
        elif slot == "param_head":
            store.plain(key, t, (1, 1, 1, t.numel()), fmt=FORMAT_NHWC)
        else:
            store.plain(key, t, (1, t.numel()), fmt=FORMAT_NHWC)
        if base.startswith("layers.") and base.endswith("ffn_down") or i == len(items) - 1:
            print(f"{i + 1}/{len(items)} tensors, {time.time() - start:.0f} s, "
                  f"worst q8p rel.err so far {store.worst[0]:.4f} ({store.worst[1]})", flush=True)
    size = store.close()
    print(f"wrote {out} (+ -tensordata), {size / 2**20:.0f} MB, {len(items)} tensors, "
          f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
