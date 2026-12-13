"""Convert Anima (CircleStone Labs) into the app's s4nnc stores, on a PC.

  python convert_anima.py <Anima download dir> <qwen_image_vae.safetensors> <out dir> [i8x|q8p]

Writes, into <out dir>:
  anima_turbo_v1.2_<fmt>.ckpt (+ -tensordata)  DiT, graph "anima_dit": block projections in
      <fmt> (streamed), embedders, time and modulation projections and the final layer fp16
  anima_adapter_f16.ckpt                      LLM adapter, graph "anima_adapter", fp16
  anima_adapter_embed_i8.bin                  adapter token embeddings (T5 vocabulary)
  anima_qwen3_0.6b_q8p.ckpt (+ -tensordata)   text encoder, graph "anima_te" (always q8p)
  anima_qwen3_embed_i8.bin                    text encoder token embeddings
  anima_vae_decoder_f16.ckpt                  VAE decoder for one frame, graph "anima_vae"
  anima_qwen_tokenizer.json, anima_t5_tokenizer.json

Parameter ids are "__<graph>__[t-<source name>-0-<0 weight | 1 bias>]": the app names every
model after its source tensor. Rows of rotary q/k projections (and their norm gains) are
reordered so rotary pairs are adjacent (see unnoodle.store.interleave_head_rows). Tensors are
written in the order the models use them, because the app streams the external file front
to back.
"""
import os
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unnoodle.sources import Source  # noqa: E402
from unnoodle.store import (  # noqa: E402
    FORMAT_NCHW, FORMAT_NHWC, StoreWriter, interleave_head_rows, param_key, write_embedding_table)

DIT_FILE = "anima-turbo-v1.2"


def weight_writer(store, graph, fmt):
    def dense(name, t, quantize=False, bias=None):
        key = param_key(graph, name)
        if quantize:
            (store.i8x if fmt == "i8x" else store.q8p)(key, t, label=name)
        else:
            store.plain(key, t, tuple(t.shape))
        if bias is not None:
            store.plain(param_key(graph, name, 1), bias, (bias.numel(),))

    def gain(name, t, per_head=False):
        dims = (1, 1, 1, t.numel()) if per_head else (1, t.numel())
        store.plain(param_key(graph, name), t, dims, fmt=FORMAT_NHWC)

    return dense, gain


def convert_dit(src, out, fmt):
    store = StoreWriter(out)
    dense, gain = weight_writer(store, "anima_dit", fmt)
    w = lambda n: src.tensor("model.diffusion_model." + n, "weight")  # noqa: E731
    dense("x_embedder.proj.1", w("x_embedder.proj.1"))
    dense("t_embedder.1.linear_1", w("t_embedder.1.linear_1"))
    dense("t_embedder.1.linear_2", w("t_embedder.1.linear_2"))
    gain("t_embedding_norm", w("t_embedding_norm"))
    for i in range(28):
        p = f"blocks.{i}."
        for part, rope in (("self_attn", True), ("cross_attn", False)):
            m = f"{p}adaln_modulation_{part}"
            dense(m + ".1", w(m + ".1"))
            dense(m + ".2", w(m + ".2"))
            a = f"{p}{part}."
            for proj in ("q_proj", "k_proj", "v_proj"):
                t = w(a + proj)
                if rope and proj != "v_proj":
                    t = interleave_head_rows(t, 16, 128)
                dense(a + proj, t, quantize=True)
            for n in ("q_norm", "k_norm"):
                t = w(a + n)
                gain(a + n, interleave_head_rows(t, 1, 128) if rope else t, per_head=True)
            dense(a + "output_proj", w(a + "output_proj"), quantize=True)
        m = f"{p}adaln_modulation_mlp"
        dense(m + ".1", w(m + ".1"))
        dense(m + ".2", w(m + ".2"))
        dense(p + "mlp.layer1", w(p + "mlp.layer1"), quantize=True)
        dense(p + "mlp.layer2", w(p + "mlp.layer2"), quantize=True)
        if i % 7 == 6:
            print(f"  dit block {i + 1}/28, worst {fmt} rel.err {store.worst[0]:.4f} ({store.worst[1]})", flush=True)
    dense("final_layer.adaln_modulation.1", w("final_layer.adaln_modulation.1"))
    dense("final_layer.adaln_modulation.2", w("final_layer.adaln_modulation.2"))
    dense("final_layer.linear", w("final_layer.linear"))
    return store.close()


def convert_adapter(src, out):
    store = StoreWriter(out)
    dense, gain = weight_writer(store, "anima_adapter", "plain")
    p0 = "model.diffusion_model.llm_adapter."
    w = lambda n: src.tensor(p0 + n, "weight")  # noqa: E731
    b = lambda n: src.tensor(p0 + n, "bias")  # noqa: E731
    for i in range(6):
        p = f"blocks.{i}."
        for part in ("self_attn", "cross_attn"):
            gain(f"{p}norm_{part}", w(f"{p}norm_{part}"))
            a = f"{p}{part}."
            for proj in ("q_proj", "k_proj"):
                dense(a + proj, interleave_head_rows(w(a + proj), 16, 64))
            dense(a + "v_proj", w(a + "v_proj"))
            for n in ("q_norm", "k_norm"):
                gain(a + n, interleave_head_rows(w(a + n), 1, 64), per_head=True)
            dense(a + "o_proj", w(a + "o_proj"))
        gain(p + "norm_mlp", w(p + "norm_mlp"))
        dense(p + "mlp.0", w(p + "mlp.0"), bias=b(p + "mlp.0"))
        dense(p + "mlp.2", w(p + "mlp.2"), bias=b(p + "mlp.2"))
    dense("out_proj", w("out_proj"), bias=b("out_proj"))
    gain("norm", w("norm"))
    return store.close()


def convert_te(src, out, fmt):
    store = StoreWriter(out)
    dense, gain = weight_writer(store, "anima_te", fmt)
    w = lambda n: src.tensor(n, "weight")  # noqa: E731
    for i in range(28):
        p = f"model.layers.{i}."
        gain(p + "input_layernorm", w(p + "input_layernorm"))
        a = p + "self_attn."
        dense(a + "q_proj", interleave_head_rows(w(a + "q_proj"), 16, 128), quantize=True)
        dense(a + "k_proj", interleave_head_rows(w(a + "k_proj"), 8, 128), quantize=True)
        dense(a + "v_proj", w(a + "v_proj"), quantize=True)
        for n in ("q_norm", "k_norm"):
            gain(a + n, interleave_head_rows(w(a + n), 1, 128), per_head=True)
        dense(a + "o_proj", w(a + "o_proj"), quantize=True)
        gain(p + "post_attention_layernorm", w(p + "post_attention_layernorm"))
        for n in ("gate_proj", "up_proj", "down_proj"):
            dense(p + "mlp." + n, w(p + "mlp." + n), quantize=True)
    gain("model.norm", w("model.norm"))
    print(f"  text encoder: worst {fmt} rel.err {store.worst[0]:.4f} ({store.worst[1]})", flush=True)
    return store.close()


def convert_vae(src, out):
    """One frame: each causal 3-D conv keeps its last temporal slice; time_conv never runs."""
    store = StoreWriter(out)
    count = 0
    for key in sorted(src.f.keys()):
        if not (key.startswith("decoder.") or key.startswith("conv2.")) or ".time_conv." in key:
            continue
        module, _, kind = key.rpartition(".")
        t = src.f.get_tensor(key).float()
        if kind == "weight":
            if t.dim() == 5:
                t = t[:, :, -1]
            store.plain(param_key("anima_vae", module), t, tuple(t.shape))
        elif kind == "bias":
            store.plain(param_key("anima_vae", module, 1), t, (t.numel(),))
        else:  # gamma [C, 1, 1(, 1)]
            store.plain(param_key("anima_vae", module + ".gamma"), t.reshape(-1), (1, t.numel(), 1, 1),
                        fmt=FORMAT_NCHW)
        count += 1
    print(f"  vae decoder: {count} tensors")
    return store.close()


def main(anima_dir, vae_path, out_dir, fmt="i8x"):
    assert fmt in ("i8x", "q8p"), fmt
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = os.path.join(anima_dir, "split_files")
    dit = Source(os.path.join(split, "diffusion_models", DIT_FILE + ".safetensors"), device)
    te = Source(os.path.join(split, "text_encoders", "qwen_3_06b_base.safetensors"), device)
    vae = Source(vae_path, device)
    start = time.time()

    def done(name, size):
        print(f"wrote {name}, {size / 2**20:.0f} MB, {time.time() - start:.0f} s", flush=True)

    name = f"anima_turbo_v1.2_{fmt}.ckpt"
    done(name, convert_dit(dit, os.path.join(out_dir, name), fmt))
    done("anima_adapter_f16.ckpt", convert_adapter(dit, os.path.join(out_dir, "anima_adapter_f16.ckpt")))
    write_embedding_table(os.path.join(out_dir, "anima_adapter_embed_i8.bin"),
                          dit.tensor("model.diffusion_model.llm_adapter.embed", "weight"))
    # The text encoder stays q8p: int8 matmuls round activations, and Qwen3's outlier
    # channels then lose too much (13.8% error on the final states with i8x).
    name = "anima_qwen3_0.6b_q8p.ckpt"
    done(name, convert_te(te, os.path.join(out_dir, name), "q8p"))
    write_embedding_table(os.path.join(out_dir, "anima_qwen3_embed_i8.bin"), te.tensor("model.embed_tokens", "weight"))
    done("anima_vae_decoder_f16.ckpt", convert_vae(vae, os.path.join(out_dir, "anima_vae_decoder_f16.ckpt")))
    for sub, name in (("tokenizer", "anima_qwen_tokenizer.json"), ("t5_tokenizer", "anima_t5_tokenizer.json")):
        shutil.copyfile(os.path.join(anima_dir, sub, "tokenizer.json"), os.path.join(out_dir, name))
    print("done")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
