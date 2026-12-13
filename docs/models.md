# Getting the models

The app downloads converted models itself, per workflow (from
[sm079/unnoodle-models](https://huggingface.co/sm079/unnoodle-models)). This page is for making
them yourself: download the official checkpoints, convert them on a PC with the scripts in
`tools/`, and copy the results to the phone (a workflow's **Folder** button takes them in).

## What you need

- A PC with Python 3.11, `torch`, `safetensors` and `numpy`. A CUDA GPU is used when
  present (converting the text encoder fits its 8-bit codebooks on the GPU; it works on
  the CPU too, just slower).
- Disk space for the downloads plus the converted files (sizes below).

## How it works

1. **Download** the source checkpoints listed for each model.
2. **Convert** them with the model's converter. This writes the weights in the app's
   format, into a staging folder.
3. **Repack** the staging folder into one file per component:

   ```bash
   python tools/repack_models.py <staging folder> <models folder>
   ```

4. **Copy** the models folder to the phone (see [On the phone](#on-the-phone)).

LoRA files are written straight into `loras/` and need no repacking.

Each model is described below in the same way. Models are added over time; each one has
its own section.

---

## MOSS-Image

Text to image, masked edit and instruction edit.

**Download**

| What | Where |
| --- | --- |
| Transformer (the `transformer/` folder) | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) |
| Text encoder `text_encoders/qwen3.5_9b_bf16.safetensors` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) |
| VAE `vae/flux2-vae.safetensors` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) |
| Tokenizer `tokenizer.json` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| 4-step LoRA `moss_image_sft_4step_v2.0.safetensors` | [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) |
| Masked-edit LoRA `moss_anypaint_rank32.safetensors` | [yijunwang2/moss-anypaint](https://huggingface.co/yijunwang2/moss-anypaint) |
| Instruction-edit LoRA `loras/moss_image_edit_lora_rank_64_bf16.safetensors` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) |

**Convert** (into a staging folder, here `staging/`)

```bash
python tools/convert_moss.py <MOSS-Image-SFT>/transformer staging/moss_image_sft_i8x.ckpt
python tools/convert_pipeline.py text qwen3.5_9b_bf16.safetensors \
    staging/qwen3.5_9b_q8p.ckpt staging/qwen3.5_9b_embed_i8.bin
cp tokenizer.json staging/qwen3.5_tokenizer.json
python tools/convert_pipeline.py vae     flux2-vae.safetensors staging/flux2_vae_decoder_f16.ckpt
python tools/convert_pipeline.py encoder flux2-vae.safetensors staging/flux2_vae_encoder_f16.ckpt
```

**LoRAs** (straight into the models folder)

```bash
python tools/convert_pipeline.py lora models/loras/moss_image_4step_lora_f16.ckpt moss_image_sft_4step_v2.0.safetensors
python tools/convert_pipeline.py lora models/loras/moss_anypaint_lora_f16.ckpt   moss_anypaint_rank32.safetensors
python tools/convert_pipeline.py lora models/loras/moss_image_edit_lora_f16.ckpt moss_image_edit_lora_rank_64_bf16.safetensors
```

**Result**

| File | Size |
| --- | --- |
| `unet/moss_image_sft_i8x.ckpt` | 5.4 GB |
| `te/qwen3.5_9b_q8p.ckpt` | 8.2 GB |
| `vae/flux2_vae_f16.ckpt` | 0.2 GB |
| `loras/moss_image_4step_lora_f16.ckpt` | 0.8 GB |
| `loras/moss_anypaint_lora_f16.ckpt` | 0.2 GB |
| `loras/moss_image_edit_lora_f16.ckpt` | 0.4 GB |

---

## Anima Turbo

Anime-style text to image.

**Download** into one folder (here `<Anima folder>`):

| What | Where |
| --- | --- |
| `split_files/diffusion_models/anima-turbo-v1.2.safetensors` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) |
| `split_files/text_encoders/qwen_3_06b_base.safetensors` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) |
| `split_files/vae/qwen_image_vae.safetensors` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) |
| `tokenizer/tokenizer.json`, `t5_tokenizer/tokenizer.json` | [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers) |

Keep the paths as they are in the repositories; the converter looks for them there.

**Convert**

```bash
python tools/convert_anima.py <Anima folder> <Anima folder>/split_files/vae/qwen_image_vae.safetensors staging/
```

**Result**

| File | Size |
| --- | --- |
| `unet/anima_turbo_v1.2_i8x.ckpt` | 2.4 GB |
| `te/anima_qwen3_0.6b_q8p.ckpt` | 0.6 GB |
| `vae/anima_vae_f16.ckpt` | 0.05 GB |

---

## On the phone

After repacking, the models folder looks like this:

```
models/
  unet/    diffusion models
  te/      text encoders
  vae/     VAEs
  loras/   LoRAs
```

Put it in a folder the Files app can see. In the app, open **Workflows**, tap a workflow and
press **Folder**, then pick that folder: the files the workflow needs are found by name
(subfolders included), copied in and checked.

## Licenses

Each model, LoRA and text encoder is under its own license (see the links above). Check
them before you use or share anything you make.
