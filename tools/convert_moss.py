"""Convert a MOSS-Image transformer checkpoint into the app's s4nnc store, on a PC.

Writes <out>.ckpt (SQLite, as s4nnc's DynamicGraph.Store) and <out>.ckpt-tensordata
(external data), laid out exactly as s4nnc writes them with codec [.q8p or .i8x,
.externalData]. The 2-D weights of the 42 blocks go to -tensordata at 16 KiB-aligned
offsets, in one of two formats:

  * i8x (default): int8 per row with one fp16 scale per row, fitted as ccv's
    ccv_nnc_quantize_8i_rowwise does (max/127, then up to 8 least-squares refits).
    Payload: the int8 values padded to a multiple of 128, then the fp16 scales. The
    SQLite row holds {u64 offset, u64 length} with identifier 0x8a1e9b | 0x10000000.
    ccv multiplies these with int8 matmuls on the GPU's neural accelerators.
  * q8p: 8-bit palettized. Each run of 16,384 consecutive weights has a 256-entry fp16
    codebook (fitted here by k-means on the GPU) and one uint8 index per weight. The
    SQLite row holds {u32 block size, pad, u64 offset, u64 length} with identifier
    0x8a1e8b | 0x10000000. Decoded to fp16 before each matmul.
  * Everything else (embedders, time/modulation projections, biases, norm gains):
    plain fp16 in the SQLite row.

Parameter ids match the app's MOSSDiT graph, where every Dense/Parameter is named
after its source tensor: "__dit__[t-<source>-0-0]" (weight) and "-0-1" (bias).
q/k projection rows and q/k norm gains are permuted for interleaved rotary pairs.

Source: the official diffusers transformer folder (bf16, sharded, separate q/k/v), or
a ComfyUI checkpoint with bf16 tensors and int8_tensorwise (+ ConvRot) quantized
block projections.

Usage:
  python convert_moss.py <source folder or .safetensors> <out.ckpt> [i8x|q8p]
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unnoodle.quant import hadamard, kmeans_q8p, quantize_8i_rowwise  # noqa: E402,F401
from unnoodle.sources import DiffusersSource, Source, open_source  # noqa: E402,F401
from unnoodle.store import *  # noqa: E402,F401,F403

WIDTH, FFN, HEADS, HEAD_DIM, LAYERS = 3072, 8192, 24, 128, 42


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



def main(src, out, fmt="i8x"):
    assert fmt in ("i8x", "q8p"), fmt
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = open_source(src, device)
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
            (store.i8x if fmt == "i8x" else store.q8p)(key, t, label=base)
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
                  f"worst {fmt} rel.err so far {store.worst[0]:.4f} ({store.worst[1]})", flush=True)
    size = store.close()
    print(f"wrote {out} (+ -tensordata), {size / 2**20:.0f} MB, {len(items)} tensors, "
          f"{time.time() - start:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(*sys.argv[1:])
