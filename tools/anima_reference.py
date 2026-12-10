"""PyTorch reference for Anima (CircleStone Labs' 2B anime text-to-image model), used to
check the app's port stage by stage.

The math is adapted from anima-studio's tools/reference.py (same author, MIT), which was
itself checked end to end against ComfyUI. Here it reads the official bf16 split files:

  text encoder  Qwen3-0.6B base (28 layers), final hidden states of the prompt tokens
  LLM adapter   6 blocks mapping Qwen3 states + T5 token ids to the DiT context [512, 1024]
  DiT           Cosmos-Predict2 2B style, 28 blocks of width 2048, adaLN-LoRA modulation
  VAE decoder   Qwen-Image (Wan 2.1) VAE for one frame: every causal 3-D conv reduces to its
                last temporal kernel slice

Usage:
  python anima_reference.py <Anima download dir> <qwen_image_vae.safetensors> <out.safetensors>

Writes inputs and outputs of each stage at a small size (512x512) for the app's check:
qwen_ids, te_hidden, t5_ids, ctx, dit_latent, dit_sigma, dit_block0, dit_velocity,
vae_latent, vae_image.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LATENT_MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
LATENT_STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916]
PROMPT = "masterpiece, best quality, score_7, safe, 1girl, solo, silver hair, blue eyes, school uniform, cherry blossoms, smile, looking at viewer"


class Weights:
    """Float32 tensors from one safetensors file, with an optional key prefix. For 5-D
    VAE conv weights, keeps the last temporal slice (one frame, zero causal padding)."""

    def __init__(self, path, prefix=""):
        self.f = safe_open(path, "pt", device="cpu")
        self.keys = set(self.f.keys())
        self.prefix = prefix

    def __call__(self, name):
        t = self.f.get_tensor(self.prefix + name).to(DEV).float()
        if t.dim() == 5:
            t = t[:, :, -1]
        return t

    def has(self, name):
        return self.prefix + name in self.keys


def paths(anima_dir):
    split = os.path.join(anima_dir, "split_files")
    return (
        os.path.join(split, "diffusion_models", "anima-turbo-v1.2.safetensors"),
        os.path.join(split, "text_encoders", "qwen_3_06b_base.safetensors"),
        os.path.join(anima_dir, "tokenizer", "tokenizer.json"),
        os.path.join(anima_dir, "t5_tokenizer", "tokenizer.json"),
    )


def rms_norm(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_cos_sin(positions, head_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=DEV).float() / head_dim))
    f = positions.float()[:, None] * inv[None]
    emb = torch.cat((f, f), -1)
    return emb.cos(), emb.sin()


def attention(q, k, v, causal=False):
    return F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal)[0]


def qwen3(W, ids):
    x = W("model.embed_tokens.weight")[torch.tensor(ids, device=DEV)]
    L = x.shape[0]
    cos, sin = rope_cos_sin(torch.arange(L, device=DEV), 128, 1e6)
    for i in range(28):
        p = f"model.layers.{i}."
        h = rms_norm(x, W(p + "input_layernorm.weight"))
        q = (h @ W(p + "self_attn.q_proj.weight").T).view(L, 16, 128).transpose(0, 1)
        k = (h @ W(p + "self_attn.k_proj.weight").T).view(L, 8, 128).transpose(0, 1)
        v = (h @ W(p + "self_attn.v_proj.weight").T).view(L, 8, 128).transpose(0, 1)
        q = rms_norm(q, W(p + "self_attn.q_norm.weight"))
        k = rms_norm(k, W(p + "self_attn.k_norm.weight"))
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        k = k.repeat_interleave(2, 0)
        v = v.repeat_interleave(2, 0)
        a = attention(q, k, v, causal=True).transpose(0, 1).reshape(L, 2048)
        x = x + a @ W(p + "self_attn.o_proj.weight").T
        h = rms_norm(x, W(p + "post_attention_layernorm.weight"))
        g = h @ W(p + "mlp.gate_proj.weight").T
        u = h @ W(p + "mlp.up_proj.weight").T
        x = x + (F.silu(g) * u) @ W(p + "mlp.down_proj.weight").T
    return rms_norm(x, W("model.norm.weight"))


def llm_adapter(W, src, t5_ids):
    p0 = "llm_adapter."
    x = W(p0 + "embed.weight")[torch.tensor(t5_ids, device=DEV)]
    Lt, Ls = x.shape[0], src.shape[0]
    cos_t, sin_t = rope_cos_sin(torch.arange(Lt, device=DEV), 64, 1e4)
    cos_s, sin_s = rope_cos_sin(torch.arange(Ls, device=DEV), 64, 1e4)

    def attn(p, xq, ctx, cq, sq, ck, sk):
        Lq, Lk = xq.shape[0], ctx.shape[0]
        q = rms_norm((xq @ W(p + "q_proj.weight").T).view(Lq, 16, 64), W(p + "q_norm.weight")).transpose(0, 1)
        k = rms_norm((ctx @ W(p + "k_proj.weight").T).view(Lk, 16, 64), W(p + "k_norm.weight")).transpose(0, 1)
        v = (ctx @ W(p + "v_proj.weight").T).view(Lk, 16, 64).transpose(0, 1)
        q = q * cq + rotate_half(q) * sq
        k = k * ck + rotate_half(k) * sk
        return attention(q, k, v).transpose(0, 1).reshape(Lq, 1024) @ W(p + "o_proj.weight").T

    for i in range(6):
        p = f"{p0}blocks.{i}."
        n = rms_norm(x, W(p + "norm_self_attn.weight"))
        x = x + attn(p + "self_attn.", n, n, cos_t, sin_t, cos_t, sin_t)
        x = x + attn(p + "cross_attn.", rms_norm(x, W(p + "norm_cross_attn.weight")), src, cos_t, sin_t, cos_s, sin_s)
        h = rms_norm(x, W(p + "norm_mlp.weight"))
        h = F.gelu(h @ W(p + "mlp.0.weight").T + W(p + "mlp.0.bias"))
        x = x + h @ W(p + "mlp.2.weight").T + W(p + "mlp.2.bias")
    out = rms_norm(x @ W(p0 + "out_proj.weight").T + W(p0 + "out_proj.bias"), W(p0 + "norm.weight"))
    if out.shape[0] < 512:
        out = F.pad(out, (0, 0, 0, 512 - out.shape[0]))
    return out


def dit_rope(H, W_):
    """VideoRopePosition3DEmb for T=1: 64 frequency slots per token (22 t, 21 h, 21 w)."""
    head_dim = 128
    dim_h = head_dim // 6 * 2
    dim_t = head_dim - 2 * dim_h
    sp = torch.arange(0, dim_h, 2, device=DEV)[: dim_h // 2].float() / dim_h
    tp = torch.arange(0, dim_t, 2, device=DEV)[: dim_t // 2].float() / dim_t
    h_theta = 10000.0 * 4.0 ** (dim_h / (dim_h - 2))
    hf = 1.0 / h_theta ** sp
    tf = 1.0 / 10000.0 ** tp
    hh, ww = torch.meshgrid(torch.arange(H, device=DEV).float(), torch.arange(W_, device=DEV).float(), indexing="ij")
    ang = torch.cat([torch.zeros(H * W_, tf.numel(), device=DEV) * tf, hh.reshape(-1, 1) * hf, ww.reshape(-1, 1) * hf], dim=1)
    return ang.cos(), ang.sin()


def layer_norm(x, eps=1e-6):
    return F.layer_norm(x, (x.shape[-1],), eps=eps)


def dit_forward(W, x, sigma, ctx, taps=None):
    """x: latent [16, h, w] (normalized). Returns velocity [16, h, w]."""
    C, h, w = x.shape
    H, Wp = h // 2, w // 2
    L = H * Wp
    xin = torch.cat([x, torch.zeros(1, h, w, device=DEV)], 0)  # padding-mask channel
    patches = xin.view(17, H, 2, Wp, 2).permute(1, 3, 0, 2, 4).reshape(L, 68)  # (c m n)
    x = patches @ W("x_embedder.proj.1.weight").T
    half = 1024
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=DEV).float() / half)
    temb = sigma * freqs
    temb = torch.cat([temb.cos(), temb.sin()])[None]
    adaln_lora = F.silu(temb @ W("t_embedder.1.linear_1.weight").T) @ W("t_embedder.1.linear_2.weight").T
    emb = rms_norm(temb, W("t_embedding_norm.weight"))
    cos, sin = dit_rope(H, Wp)
    cos = torch.cat([cos, cos], -1)
    sin = torch.cat([sin, sin], -1)

    def mod(p):
        m = F.silu(emb) @ W(p + ".1.weight").T @ W(p + ".2.weight").T + adaln_lora
        return m.chunk(3, -1)

    def attn(p, xq, c, rope):
        Lq, Lk = xq.shape[0], c.shape[0]
        q = rms_norm((xq @ W(p + "q_proj.weight").T).view(Lq, 16, 128), W(p + "q_norm.weight")).transpose(0, 1)
        k = rms_norm((c @ W(p + "k_proj.weight").T).view(Lk, 16, 128), W(p + "k_norm.weight")).transpose(0, 1)
        v = (c @ W(p + "v_proj.weight").T).view(Lk, 16, 128).transpose(0, 1)
        if rope:
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
        return attention(q, k, v).transpose(0, 1).reshape(Lq, 2048) @ W(p + "output_proj.weight").T

    for i in range(28):
        p = f"blocks.{i}."
        sh, sc, g = mod(p + "adaln_modulation_self_attn")
        n = layer_norm(x) * (1 + sc) + sh
        x = x + g * attn(p + "self_attn.", n, n, True)
        sh, sc, g = mod(p + "adaln_modulation_cross_attn")
        n = layer_norm(x) * (1 + sc) + sh
        x = x + g * attn(p + "cross_attn.", n, ctx, False)
        sh, sc, g = mod(p + "adaln_modulation_mlp")
        n = layer_norm(x) * (1 + sc) + sh
        x = x + g * (F.gelu(n @ W(p + "mlp.layer1.weight").T) @ W(p + "mlp.layer2.weight").T)
        if taps is not None and i == 0:
            taps["dit_block0"] = x
    m = F.silu(emb) @ W("final_layer.adaln_modulation.1.weight").T @ W("final_layer.adaln_modulation.2.weight").T + adaln_lora[:, :4096]
    sh, sc = m.chunk(2, -1)
    x = (layer_norm(x) * (1 + sc) + sh) @ W("final_layer.linear.weight").T  # [L, 64] = (p1 p2 c)
    return x.view(H, Wp, 2, 2, 16).permute(4, 0, 2, 1, 3).reshape(16, h, w)


def vae_decode(W, z):
    """z: [16, h, w] raw (de-normalized) latent -> image [3, 8h, 8w] in [-1, 1]."""

    def conv(x, p, pad=True):
        w = W(p + ".weight")
        b = W(p + ".bias")
        return F.conv2d(x[None], w, b, padding=(w.shape[-1] // 2) if pad else 0)[0]

    def norm(x, p):
        return F.normalize(x, dim=0) * math.sqrt(x.shape[0]) * W(p + ".gamma").reshape(-1, 1, 1)

    def res(x, p):
        hdn = conv(F.silu(norm(x, p + ".residual.0")), p + ".residual.2")
        hdn = conv(F.silu(norm(hdn, p + ".residual.3")), p + ".residual.6")
        sc = conv(x, p + ".shortcut") if W.has(p + ".shortcut.weight") else x
        return hdn + sc

    def attn_block(x, p):
        c, hh, ww = x.shape
        n = norm(x, p + ".norm")
        qkv = conv(n, p + ".to_qkv")
        q, k, v = qkv.view(3, c, hh * ww).transpose(1, 2)
        a = attention(q[None], k[None], v[None])[0].T.reshape(c, hh, ww)
        return conv(a, p + ".proj") + x

    x = conv(z, "conv2")
    x = conv(x, "decoder.conv1")
    x = res(x, "decoder.middle.0")
    x = attn_block(x, "decoder.middle.1")
    x = res(x, "decoder.middle.2")
    for i in range(15):
        p = f"decoder.upsamples.{i}"
        if W.has(p + ".resample.1.weight"):
            x = x.repeat_interleave(2, 1).repeat_interleave(2, 2)
            x = conv(x, p + ".resample.1")
        else:
            x = res(x, p)
    return conv(F.silu(norm(x, "decoder.head.0")), "decoder.head.2").clamp(-1, 1)


def sigmas_simple(steps, shift=3.0):
    import numpy as np
    table = [shift * t / (1 + (shift - 1) * t) for t in (np.arange(1, 1001) / 1000.0)]
    ss = 1000 / steps
    return [float(np.float32(table[-(1 + int(x * ss))])) for x in range(steps)] + [0.0]


def tokenize(qwen_tokenizer, t5_tokenizer, text):
    from tokenizers import Tokenizer
    q = Tokenizer.from_file(qwen_tokenizer).encode(text, add_special_tokens=False).ids or [151643]
    t = Tokenizer.from_file(t5_tokenizer).encode(text, add_special_tokens=True).ids
    return q, t


@torch.no_grad()
def main(anima_dir, vae_path, out):
    dit_path, te_path, qtok, ttok = paths(anima_dir)
    Wd = Weights(dit_path, "model.diffusion_model.")
    Wte = Weights(te_path)
    Wv = Weights(vae_path)
    qids, tids = tokenize(qtok, ttok, PROMPT)
    te_hidden = qwen3(Wte, qids)
    ctx = llm_adapter(Wd, te_hidden, tids)
    g = torch.Generator(device="cpu").manual_seed(42)
    latent = torch.randn(16, 64, 64, generator=g).to(DEV)  # 512x512
    sigma = sigmas_simple(8)[0]
    taps = {}
    velocity = dit_forward(Wd, latent * sigma, sigma, ctx, taps)
    mean = torch.tensor(LATENT_MEAN, device=DEV)[:, None, None]
    std = torch.tensor(LATENT_STD, device=DEV)[:, None, None]
    vae_latent = (latent * 0.5) * std + mean  # any plausible raw latent exercises every layer
    image = vae_decode(Wv, vae_latent)
    tensors = {
        "qwen_ids": torch.tensor(qids, dtype=torch.float32),  # float: the app reads float tensors
        "te_hidden": te_hidden,
        "t5_ids": torch.tensor(tids, dtype=torch.float32),
        "ctx": ctx,
        "dit_latent": latent * sigma,
        "dit_sigma": torch.tensor([sigma]),
        "dit_block0": taps["dit_block0"],
        "dit_velocity": velocity,
        "vae_latent": vae_latent,
        "vae_image": image,
    }
    save_file({k: v.detach().float().cpu().contiguous() if v.is_floating_point() else v.cpu().contiguous() for k, v in tensors.items()},
              out, metadata={"prompt": PROMPT})
    for k, v in tensors.items():
        print(f"{k:14s} {tuple(v.shape)}  " + (f"rms {v.float().pow(2).mean().sqrt():.4f}" if v.is_floating_point() else str(v.tolist()[:12])))
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
