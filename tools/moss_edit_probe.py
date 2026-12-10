"""Measures value ranges inside MOSS-Image's edit reference pass with ComfyUI's own code,
to find where fp16 (max 65,504) would overflow on device.

Run with ComfyUI's Python:
  python moss_edit_probe.py <ComfyUI dir> <reference image> <edit LoRA> <4-step LoRA>
"""
import os
import sys

import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def main(comfy_dir, image_path, edit_lora, fast_lora):
    sys.path.insert(0, comfy_dir)
    os.chdir(comfy_dir)
    import comfy.ldm.moss_image.model as M
    import comfy.model_management
    import comfy.sd
    import comfy.utils

    models = os.path.join(comfy_dir, "models")
    model = comfy.sd.load_diffusion_model(os.path.join(models, "unet", "moss_image_sft_int8_convrot.safetensors"))
    for path in (fast_lora, edit_lora):
        model, _ = comfy.sd.load_lora_for_models(model, None, comfy.utils.load_torch_file(path), 1.0, 0)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.path.join(models, "vae", "flux2-vae.safetensors")))

    image = Image.open(image_path).convert("RGB").resize((512, 512), Image.LANCZOS)
    pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255)[None]
    ref = vae.encode(pixels)
    print("reference latent", tuple(ref.shape), "max |x|", ref.abs().max().item())

    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model
    device = comfy.model_management.get_torch_device()

    worst = {}

    def note(key, t):
        worst[key] = max(worst.get(key, 0.0), t.float().abs().max().item())

    original_residual = M.residual

    def residual(x, y, mod, i, ref):
        note(f"gate {i} x out", y * mod[i])
        out = original_residual(x, y, mod, i, ref)
        note("residual", out)
        return out

    M.residual = residual
    per_block = []

    def hook(module, args, output):
        per_block.append(output.float().abs().max().item())

    handles = [layer.register_forward_hook(hook) for layer in dm.layers]
    kv = dm.preprocess_refs([ref.to(device, model.model.get_dtype())])
    for h in handles:
        h.remove()
    M.residual = original_residual
    print("ref kv", tuple(kv.shape), "max |kv|", kv.float().abs().max().item())
    print("per-block max |residual| (every 6th):", [round(v) for v in per_block[::6]], "last", round(per_block[-1]))
    print({k: round(v) for k, v in worst.items()})

    # The same blocks at a sampling timestep, for comparison.
    vec = dm.time_embedding(M.timestep_embedding(torch.tensor([717.0], device=device), 256).to(model.model.get_dtype()))
    mod_t = dm.shared_block_modulation(vec)
    vec0 = dm.time_embedding(M.timestep_embedding(torch.zeros(1, device=device), 256).to(model.model.get_dtype()))
    mod_0 = dm.shared_block_modulation(vec0)
    print("modulation max |m|: t=717", mod_t.abs().max().item(), " t=0", mod_0.abs().max().item())


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
