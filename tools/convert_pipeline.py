"""Convert the rest of the MOSS-Image pipeline into files the app loads.

  python convert_pipeline.py lora <out.ckpt> <lora.safetensors> [<lora.safetensors>...]
      One or more LoRAs (kohya or PEFT keys, q/k/v/o/ffn_up_gate/ffn_down per block)
      as fp16 Dense weights for the DiT graph's LoRA side paths, ranks stacked (the
      LoRAs add up). q, k and v are fused to match the fused qkv projection: lora_down
      stacks the downs, lora_up is block-diagonal; alpha/rank is folded into lora_up;
      q/k rows are permuted for interleaved rotary like the base weights.

  python convert_pipeline.py encoder <flux2 vae .safetensors> <out.ckpt>
      FLUX.2 VAE encoder (with quant_conv) in fp16, for image editing.

  python convert_pipeline.py text <qwen3.5 .safetensors> <out.ckpt> <embedding.bin>
      Qwen3.5-9B text encoder (language model only): 2-D projections as q8p,
      norms and small tensors plain. Token embeddings go to a raw file the app
      looks rows up in: header "QEMB", u32 vocab, u32 width, u32 flags
      (bit 0: rows ConvRot-256 rotated), then int8 rows, then fp32 row scales.

  python convert_pipeline.py vae <flux2 vae .safetensors> <out.ckpt>
      FLUX.2 VAE decoder in fp16, plus the latent batch-norm statistics.

Parameter ids follow the app's graphs, where every model is named after its
source tensor: "__<key>__[t-<name>-0-0]" (weight) and "-0-1" (bias).
"""
import os
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_moss as C  # noqa: E402

TEXT_LAYERS = 32
LP = "model.language_model"


def interleave_partial(x, heads, head_dim, rotary_dim):
    """Qwen rotary uses the first `rotary_dim` channels of each head, pairing j with
    j + rotary_dim/2; make the pairs adjacent for cmul."""
    shape = x.shape
    x = x.reshape(heads, head_dim, -1)
    rotary = x[:, :rotary_dim].reshape(heads, 2, rotary_dim // 2, -1).transpose(1, 2)
    return torch.cat([rotary.reshape(heads, rotary_dim, -1), x[:, rotary_dim:]], 1).reshape(shape)


def lora_pairs(src):
    """(down, up) per module of a MOSS LoRA file, alpha / rank folded into up. Reads kohya
    files (diffusion_model.<module>.lora_down/lora_up + alpha) and PEFT files
    (<module>.lora_A/lora_B, or .lora_A.default.weight as MOSS AnyPaint; no alpha stored,
    so scale 1, as ComfyUI applies them and as Moss-Image-Edit's adapter_config states)."""
    f = safe_open(src, framework="pt", device="cpu")
    keys = set(f.keys())

    def pair(module):
        kohya = f"diffusion_model.{module}"
        if f"{kohya}.lora_down.weight" in keys:
            down = f.get_tensor(f"{kohya}.lora_down.weight").float()
            up = f.get_tensor(f"{kohya}.lora_up.weight").float()
            rank = down.shape[0]
            alpha = f.get_tensor(f"{kohya}.alpha").item() if f"{kohya}.alpha" in keys else rank
            return down, up * (alpha / rank)
        suffix = ".default.weight" if f"{module}.lora_A.default.weight" in keys else ""
        return (f.get_tensor(f"{module}.lora_A{suffix}").float(),
                f.get_tensor(f"{module}.lora_B{suffix}").float())

    return pair


def lora(out, *sources):
    """One fp16 side path per block projection for any number of LoRAs: their ranks are
    stacked (down rows concatenated, up columns concatenated), which sums the LoRAs. q, k
    and v are fused to match the fused qkv projection: lora_down stacks the downs, lora_up
    is block-diagonal; q/k rows are permuted for interleaved rotary like the base weights."""
    pairs = [lora_pairs(src) for src in sources]
    store = C.StoreWriter(out)
    for layer in range(C.LAYERS):
        p = f"layers.{layer}.proj"
        downs, ups = [], []
        for pair in pairs:
            for n in ("q", "k", "v"):
                d, u = pair(f"{p}.{n}")
                downs.append(d)
                ups.append(u)
        total = sum(d.shape[0] for d in downs)
        up = torch.zeros(3 * C.WIDTH, total)
        column = 0
        for i, (d, u) in enumerate(zip(downs, ups)):
            row = (i % 3) * C.WIDTH  # q, k, v of each LoRA in turn
            up[row:row + C.WIDTH, column:column + d.shape[0]] = u
            column += d.shape[0]
        up = C.interleave_rows(up, 0, C.HEADS)
        up = C.interleave_rows(up, C.WIDTH, C.HEADS)
        fused = {"qkv": (torch.cat(downs, 0), up)}
        for name in ("o", "ffn_up_gate", "ffn_down"):
            parts = [pair(f"{p}.{name}") for pair in pairs]
            fused[name] = (torch.cat([d for d, _ in parts], 0), torch.cat([u for _, u in parts], 1))
        for name, (down, up) in fused.items():
            for suffix, t in (("lora_down", down), ("lora_up", up)):
                store.plain(f"__dit__[t-{p}.{name}.{suffix}-0-0]", t, tuple(t.shape))
    size = store.close()
    ranks = {name: d.shape[0] for name, (d, _) in fused.items()}
    print(f"wrote {out}, {size / 2**20:.0f} MB, ranks {ranks}")


def text(src, out, embedding_out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = C.Source(src, device)
    store = C.StoreWriter(out)
    start = time.time()

    def weight(name):
        return source.tensor(name, "weight")

    def raw(name):
        return source.f.get_tensor(name).to(device, torch.float32)

    def dense(name, t):
        key = f"__text__[t-{name}-0-0]"
        if t.numel() >= 1_000_000:
            store.q8p(key, t, label=name)
        else:
            store.plain(key, t, tuple(t.shape))

    def norm(name, t, dims, fmt):
        # Qwen's RMSNorm multiplies by (1 + weight).
        # fp16: inline fp32 rows are not loaded by s4nnc's on-demand read path.
        store.plain(f"__text__[t-{name}-0-0]", t + 1, dims, fmt=fmt)

    for layer in range(TEXT_LAYERS):
        p = f"{LP}.layers.{layer}"
        norm(p + ".input_layernorm", raw(p + ".input_layernorm.weight"), (1, 4096), C.FORMAT_NHWC)
        norm(p + ".post_attention_layernorm", raw(p + ".post_attention_layernorm.weight"),
             (1, 4096), C.FORMAT_NHWC)
        if (layer + 1) % 4 == 0:
            a = p + ".self_attn"
            q = weight(a + ".q_proj").reshape(16, 2, 256, 4096)
            dense(a + ".q_proj", interleave_partial(q[:, 0].reshape(4096, 4096), 16, 256, 64))
            dense(a + ".q_gate_proj", q[:, 1].reshape(4096, 4096))
            dense(a + ".k_proj", interleave_partial(weight(a + ".k_proj"), 4, 256, 64))
            dense(a + ".v_proj", weight(a + ".v_proj"))
            dense(a + ".o_proj", weight(a + ".o_proj"))
            for n in ("q_norm", "k_norm"):
                w = interleave_partial(raw(f"{a}.{n}.weight") + 1, 1, 256, 64) - 1
                norm(f"{a}.{n}", w, (1, 1, 1, 256), C.FORMAT_NHWC)
        else:
            a = p + ".linear_attn"
            for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                dense(f"{a}.{n}", weight(f"{a}.{n}"))
            conv = raw(a + ".conv1d.weight").reshape(8192, 1, 4, 1)
            store.plain(f"__text__[t-{a}.conv1d-0-0]", conv, (8192, 1, 4, 1))
            store.plain(f"__text__[t-{a}.A_log-0-0]", raw(a + ".A_log").exp(), (32,))
            store.plain(f"__text__[t-{a}.dt_bias-0-0]", raw(a + ".dt_bias"), (32,))
            store.plain(f"__text__[t-{a}.norm-0-0]", raw(a + ".norm.weight"), (1, 128),
                        fmt=C.FORMAT_NHWC)
        for n in ("gate_proj", "up_proj", "down_proj"):
            dense(f"{p}.mlp.{n}", weight(f"{p}.mlp.{n}"))
        print(f"text layer {layer + 1}/{TEXT_LAYERS}, {time.time() - start:.0f} s, "
              f"worst q8p rel.err {store.worst[0]:.4f} ({store.worst[1]})", flush=True)
    norm(f"{LP}.norm", raw(f"{LP}.norm.weight"), (1, 4096), C.FORMAT_NHWC)
    size = store.close()
    print(f"wrote {out}, {size / 2**20:.0f} MB")

    # Token embeddings: keep the source's int8 rows and row scales as they are.
    base = f"{LP}.embed_tokens"
    q = source.f.get_tensor(base + ".weight")
    conf = source.quant_config(base)
    if q.dtype == torch.int8 and conf is not None:
        scales = source.f.get_tensor(base + ".weight_scale").float().reshape(-1)
        flags = 1 if conf.get("convrot") else 0
    else:  # bf16/fp16 source: quantize rows to int8 here
        w = q.float()
        scales = w.abs().amax(1).clamp(min=1e-12) / 127
        q = (w / scales[:, None]).round().clamp(-127, 127).to(torch.int8)
        flags = 0
    vocab, width = C.write_embedding_table(embedding_out, (q, scales), convrot=bool(flags))
    print(f"wrote {embedding_out}: {vocab} x {width} int8, convrot={bool(flags)}")


def vae(src, out):
    f = safe_open(src, framework="pt", device="cpu")
    store = C.StoreWriter(out)
    count = 0
    for key in f.keys():
        if not key.startswith("decoder."):
            continue
        t = f.get_tensor(key).float()
        module, _, kind = key.rpartition(".")
        if t.dim() == 4:  # convolution weight [O, I, kh, kw]
            store.plain(f"__decoder__[t-{module}-0-0]", t, tuple(t.shape))
        elif kind == "bias" and f.get_tensor(module + ".weight").dim() == 4:
            store.plain(f"__decoder__[t-{module}-0-1]", t, (t.numel(),))
        else:  # group norm gain / shift, applied as separate parameters
            name = f"{module}.{'gamma' if kind == 'weight' else 'beta'}"
            store.plain(f"__decoder__[t-{name}-0-0]", t, (1, t.numel(), 1, 1))
        count += 1
    for name in ("running_mean", "running_var"):
        store.plain(f"bn.{name}", f.get_tensor(f"bn.{name}").float(), (128,), float32=True)
    size = store.close()
    print(f"wrote {out}, {count} decoder tensors, {size / 2**20:.0f} MB")


def encoder(src, out):
    f = safe_open(src, framework="pt", device="cpu")
    store = C.StoreWriter(out)
    count = 0
    for key in f.keys():
        if not key.startswith("encoder."):
            continue
        t = f.get_tensor(key).float()
        module, _, kind = key.rpartition(".")
        if t.dim() == 4:  # convolution weight [O, I, kh, kw]
            store.plain(f"__encoder__[t-{module}-0-0]", t, tuple(t.shape))
        elif kind == "bias" and f.get_tensor(module + ".weight").dim() == 4:
            store.plain(f"__encoder__[t-{module}-0-1]", t, (t.numel(),))
        else:  # group norm gain / shift, applied as separate parameters
            name = f"{module}.{'gamma' if kind == 'weight' else 'beta'}"
            store.plain(f"__encoder__[t-{name}-0-0]", t, (1, t.numel(), 1, 1))
        count += 1
    for name in ("running_mean", "running_var"):
        store.plain(f"bn.{name}", f.get_tensor(f"bn.{name}").float(), (128,), float32=True)
    size = store.close()
    print(f"wrote {out}, {count} encoder tensors, {size / 2**20:.0f} MB")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "lora":
        # lora <out.ckpt> <lora.safetensors>...: the old form lora <src> <out> is still accepted
        args = sys.argv[2:]
        if len(args) == 2 and args[1].endswith(".ckpt"):
            args = [args[1], args[0]]
        lora(*args)
        sys.exit(0)
    commands = {"text": (text, 3), "vae": (vae, 2), "encoder": (encoder, 2)}
    if len(sys.argv) < 2 or sys.argv[1] not in commands or len(sys.argv) != commands[sys.argv[1]][1] + 2:
        sys.exit(__doc__)
    commands[sys.argv[1]][0](*sys.argv[2:])
