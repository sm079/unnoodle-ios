"""Reference outputs for the on-device text encoder, tokenizer and VAE decoder,
computed with ComfyUI's own MOSS-Image components (the same code ComfyUI users run).

Usage (with ComfyUI's Python):
  python pipeline_reference.py <ComfyUI dir> <qwen3.5 text encoder .safetensors>
                               <flux2 vae .safetensors> <out.safetensors>
"""
import os
import sys

import torch
from safetensors.torch import load_file, save_file

PROMPTS = [
    "A red teapot on a wooden table beside a window, soft morning light.",
    'A neon sign reading "OPEN 24H" over a rainy street, 深夜食堂',
]
GRID = 16  # latent tokens per side for the VAE check (256x256 pixels)


@torch.no_grad()
def main(comfy_dir, text_encoder, vae_path, out):
    sys.path.insert(0, comfy_dir)
    os.chdir(comfy_dir)
    import comfy.sd

    taps = {}
    clip = comfy.sd.load_clip(ckpt_paths=[text_encoder], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    for i, prompt in enumerate(PROMPTS):
        tokens = clip.tokenize(prompt)
        ids = [t[0] for t in next(iter(tokens.values()))[0]]
        cond = clip.encode_from_tokens(tokens)
        if isinstance(cond, tuple):
            cond = cond[0]
        taps[f"text_{i}_tokens"] = torch.tensor(ids, dtype=torch.int32)
        taps[f"text_{i}_hidden"] = cond[0].float().cpu()
        print(f"prompt {i}: {len(ids)} tokens, hidden {tuple(cond.shape)}, "
              f"rms {cond.float().square().mean().sqrt():.3f}", flush=True)
    del clip

    sd = load_file(vae_path)
    vae = comfy.sd.VAE(sd=sd)
    gen = torch.Generator().manual_seed(7)
    latents = torch.randn(1, 128, GRID, GRID, generator=gen)  # transformer latent space
    mean = sd["bn.running_mean"].float().view(1, -1, 1, 1)
    std = (sd["bn.running_var"].float() + 1e-4).sqrt().view(1, -1, 1, 1)
    z = latents * std + mean
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    model = vae.first_stage_model.float().to("cuda")
    image = model.decoder(z.to("cuda")).float().clamp(-1, 1).cpu()
    taps["vae_latents"] = latents
    taps["vae_image"] = image[0]
    print(f"vae image {tuple(image.shape)}, mean {image.mean():.3f}", flush=True)
    save_file({k: v.contiguous() for k, v in taps.items()}, out,
              metadata={"vae_grid": str(GRID), "prompts": str(len(PROMPTS))})
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
