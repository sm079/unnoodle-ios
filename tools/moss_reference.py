"""Reference outputs for checking the on-device MOSS-Image transformer.

Runs the MOSS-Image DiT forward pass in float32 on fixed, seeded inputs and
writes inputs plus intermediate and final activations to a safetensors file
that the app compares against.

Weights come from the official diffusers transformer folder (bf16, the ground truth
for comparing the app's quantized formats), or from a ComfyUI "int8_tensorwise +
convrot" checkpoint, dequantized exactly (int8 * row scale, then undoing the
256-wide regular Hadamard rotation). The forward pass
follows OpenMOSS's pipeline_moss_image.py (Apache-2.0) operation by operation.

Usage:
  python moss_reference.py <transformer folder or moss_int8_convrot.safetensors> <out.safetensors>
"""
import json
import math
import os
import struct
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DIM, FFN, HEADS, LAYERS, TEXT_DIM, FREQ_DIM, LATENT = 3072, 8192, 24, 42, 4096, 256, 128
GRID = 16          # 16x16 latent tokens = 256x256 pixels
TEXT_TOKENS = 32
TIMESTEP = 500.0
SEED = 1234
TRUNCATED_LAYERS = 2  # the app also runs only the first blocks in fp16 to check the port exactly


def hadamard(size, device):
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                      dtype=torch.float64, device=device)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return (h / math.sqrt(size)).float()


class Weights:
    def __init__(self, path, device):
        self.file = safe_open(path, framework="pt", device="cpu")
        self.device = device
        self.keys = set(self.file.keys())
        self.h = {}
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))

    def quant_config(self, name):
        key = name + ".comfy_quant"
        if key not in self.keys:
            return None
        return json.loads(bytes(self.file.get_tensor(key).tolist()).decode())

    def get(self, name):
        """Float32 weight on the compute device, dequantized if needed."""
        base = name[: -len(".weight")] if name.endswith(".weight") else None
        conf = self.quant_config(base) if base else None
        t = self.file.get_tensor(name)
        if conf is None:
            return t.to(self.device, torch.float32)
        assert conf["format"] == "int8_tensorwise", conf
        scale = self.file.get_tensor(base + ".weight_scale").to(self.device, torch.float32)
        w = t.to(self.device, torch.float32) * scale  # rows are scaled independently
        if conf.get("convrot"):
            g = int(conf.get("convrot_groupsize", 256))
            if g not in self.h:
                self.h[g] = hadamard(g, self.device)
            out_f, in_f = w.shape
            # Stored W_rot = W @ H^T; H is symmetric and orthonormal, so W = W_rot @ H.
            w = (w.reshape(out_f, in_f // g, g) @ self.h[g]).reshape(out_f, in_f)
        return w


def rms_norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rotate(x, rope):
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def attention(q, k, v, rope):
    shape = (*q.shape[:2], HEADS, q.shape[-1] // HEADS)
    q = rotate(q.reshape(shape), rope).transpose(1, 2)
    k = rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def head_norm(x, weight):
    return rms_norm(x.unflatten(-1, (HEADS, -1)), weight).flatten(2)


def linear(x, w, b=None):
    y = x @ w.T
    return y + b if b is not None else y


def rope_table(height, width, text_length, device):
    bands = 1 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16))
    bands = bands.to(device)
    h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device),
                          indexing="ij")
    image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1)
    image = image.flatten(0, 1).float()
    image[:, 2] -= (height - 1) / 2
    image[:, 3] -= (width - 1) / 2
    text = torch.zeros(text_length, 4, device=device)
    text[:, 1] = torch.arange(text_length, device=device)
    phase = torch.cat((image, text), 0).unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


@torch.no_grad()
class DiffusersWeights:
    """The official transformer folder, read through the converter's reader."""

    def __init__(self, folder, device):
        from convert_moss import DiffusersSource
        self.source = DiffusersSource(folder, device)

    def get(self, name):
        base, slot = name.rsplit(".", 1)
        return self.source.tensor(base, slot)


def main(src, out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    W = DiffusersWeights(src, device) if os.path.isdir(src) else Weights(src, device)
    gen = torch.Generator().manual_seed(SEED)
    latents = torch.randn(1, LATENT, GRID, GRID, generator=gen)
    context = torch.randn(1, TEXT_TOKENS, TEXT_DIM, generator=gen)
    taps = {"input_latents": latents.clone(), "input_context": context.clone(),
            "input_timestep": torch.tensor([TIMESTEP]),
            "modulation": None}
    latents, context = latents.to(device), context.to(device)

    half = FREQ_DIM // 2
    freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = torch.tensor([TIMESTEP], dtype=torch.float64)[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().to(device)
    t = linear(emb, W.get("time_embedding.0.weight"), W.get("time_embedding.0.bias"))
    t = linear(torch.nn.functional.silu(t), W.get("time_embedding.2.weight"),
               W.get("time_embedding.2.bias"))
    mod = linear(t, W.get("shared_block_modulation.weight"),
                 W.get("shared_block_modulation.bias")).view(1, 6, -1)
    taps["modulation"] = mod.reshape(1, -1).cpu()
    head = linear(t, W.get("video_head_modulation.weight"),
                  W.get("video_head_modulation.bias")).view(1, 2, -1)
    taps["time_embedding"] = t.cpu()

    pixels = GRID * GRID
    rope = rope_table(GRID, GRID, TEXT_TOKENS, device)
    video = linear(latents.flatten(2).transpose(1, 2), W.get("video_embedder.weight"),
                   W.get("video_embedder.bias"))
    text = linear(context, W.get("text_embedder.proj.weight"), W.get("text_embedder.proj.bias"))
    for i in range(2):
        p = f"text_embedder.blocks.{i}."
        q, k, v = linear(rms_norm(text, W.get(p + "norm1.weight")), W.get(p + "qkv.weight"),
                         W.get(p + "qkv.bias")).chunk(3, -1)
        q, k = head_norm(q, W.get(p + "q_norm.weight")), head_norm(k, W.get(p + "k_norm.weight"))
        text = text + linear(attention(q, k, v, rope[:, pixels:]), W.get(p + "proj.weight"),
                             W.get(p + "proj.bias"))
        y = rms_norm(text, W.get(p + "norm2.weight"))
        hidden = linear(y, W.get(p + "ffn_up.weight"), W.get(p + "ffn_up.bias"))
        gate = linear(y, W.get(p + "ffn_gate.weight"), W.get(p + "ffn_gate.bias"))
        text = text + linear(situ(hidden, gate), W.get(p + "ffn_down.weight"),
                             W.get(p + "ffn_down.bias"))
    taps["text_embedding"] = text[0].cpu()
    taps["video_embedding"] = video[0].cpu()

    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
    x = torch.cat((video, text), 1)
    for layer in range(LAYERS):
        p = f"layers.{layer}."
        y = rms_norm(x, W.get(p + "norm1.weight")) * (1 + scale_a[:, None]) + shift_a[:, None]
        q, k, v = linear(y, W.get(p + "proj.qkv.weight")).chunk(3, -1)
        q, k = head_norm(q, W.get(p + "q_norm.weight")), head_norm(k, W.get(p + "k_norm.weight"))
        x = x + linear(attention(q, k, v, rope), W.get(p + "proj.o.weight")) * gate_a[:, None]
        y = rms_norm(x, W.get(p + "norm2.weight")) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = linear(y, W.get(p + "proj.ffn_up_gate.weight")).chunk(2, -1)
        x = x + linear(situ(hidden, gate), W.get(p + "proj.ffn_down.weight")) * gate_f[:, None]
        # Every block's output (fp16 to keep the file small) lets the app feed each
        # quantized block the exact reference input and measure its own error.
        taps[f"hidden_layer_{layer}"] = x[0].cpu().half()
        if layer + 1 == TRUNCATED_LAYERS:
            taps[f"hidden_after_{TRUNCATED_LAYERS}_layers"] = x[0].cpu()
        if layer % 10 == 0:
            print(f"layer {layer + 1}/{LAYERS}", flush=True)
    taps["hidden_final"] = x[0].cpu()
    v = rms_norm(x[:, :pixels], W.get("final_norm_video.weight"))
    v = v * (1 + head[:, 1, None]) + head[:, 0, None]
    v = linear(v, W.get("final_linear_video.weight"))
    taps["output"] = v[0].cpu()  # [pixels, 128], token-major
    save_file({k: t.contiguous() if t.dtype == torch.float16 else t.contiguous().float()
               for k, t in taps.items()}, out,
              metadata={"grid": str(GRID), "text_tokens": str(TEXT_TOKENS),
                        "timestep": str(TIMESTEP), "truncated_layers": str(TRUNCATED_LAYERS)})
    for k, t in taps.items():
        if k.startswith("hidden_layer_"):
            continue
        print(f"{k:28s} {tuple(t.shape)}  rms {t.float().square().mean().sqrt():.4f}")
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
