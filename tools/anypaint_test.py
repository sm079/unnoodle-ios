"""Runs MOSS AnyPaint on the PC with ComfyUI's own nodes (no server), to check the regional
edit recipe before porting it: MOSS-Image SFT + 8-step DMD2 LoRA + AnyPaint LoRA, the
AnyPaint node's canvas and registered reference, KSampler 8 steps, CFG 1, euler/simple.

Run with ComfyUI's Python:
  python anypaint_test.py <ComfyUI dir> <image> <x0,y0,x1,y1 region, 0-1> <prompt> <out.png> [steps]
"""
import os
import sys

import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def main(comfy_dir, image_path, region, prompt, out, steps="8"):
    sys.path.insert(0, comfy_dir)
    os.chdir(comfy_dir)
    import comfy.sd
    import comfy.utils
    import nodes
    sys.path.insert(0, os.path.join(comfy_dir, "custom_nodes"))
    anypaint = __import__("ComfyUI-MOSS-AnyPaint")

    models = os.path.join(comfy_dir, "models")
    model = comfy.sd.load_diffusion_model(os.path.join(models, "unet", "moss_image_sft_int8_convrot.safetensors"))
    speed = os.environ.get("SPEED_LORA", "moss/speed/8-steps-dmd2-lora.safetensors")
    for name in (speed, "moss/moss_anypaint_rank32.safetensors"):
        model, _ = comfy.sd.load_lora_for_models(
            model, None, comfy.utils.load_torch_file(os.path.join(models, "loras", name)), 1.0, 0)
    clip = comfy.sd.load_clip(
        ckpt_paths=[os.path.join(models, "text_encoders", "qwen3.5_9b_int8_convrot.safetensors")],
        clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(os.path.join(models, "vae", "flux2-vae.safetensors")))

    source = Image.open(image_path).convert("RGB")
    image = torch.from_numpy(np.asarray(source).astype(np.float32) / 255)[None]
    x0, y0, x1, y1 = (float(v) for v in region.split(","))
    mask = torch.zeros(source.height, source.width)
    mask[int(y0 * source.height):int(y1 * source.height), int(x0 * source.width):int(x1 * source.width)] = 1

    positive = nodes.CLIPTextEncode().encode(clip, prompt)[0]
    negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
    patched, positive, latent, _, _ = anypaint.MOSSAnyPaint().prepare(
        model, positive, vae, image, 0, 0, "stretch to canvas", 0, 0, 1024, 1024, mask[None])
    samples = nodes.common_ksampler(
        patched, 2026, int(steps), 1.0, "euler", "simple", positive, negative, latent, denoise=1.0)[0]
    decoded = vae.decode(samples["samples"])
    result = Image.fromarray((decoded[0].cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8))
    # Side by side: source with the region outlined, then the result.
    from PIL import ImageDraw
    marked = source.copy()
    ImageDraw.Draw(marked).rectangle(
        [x0 * source.width, y0 * source.height, x1 * source.width, y1 * source.height], outline=(255, 220, 0), width=3)
    pair = Image.new("RGB", (source.width + result.width, max(source.height, result.height)))
    pair.paste(marked, (0, 0))
    pair.paste(result, (source.width, 0))
    pair.save(out)
    print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        sys.exit(__doc__)
    main(*sys.argv[1:])
