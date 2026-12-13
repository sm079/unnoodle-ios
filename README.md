# unnoodle for iPhone

Text-to-image and photo editing that run entirely on an iPhone: no server, no account.
A 5-billion-parameter image model and a 9-billion-parameter text encoder run inside the
~3.3 GB of memory iOS gives an app, with their weights streamed from storage as they are
needed.

**Stack:** Swift, SwiftUI · s4nnc / ccv (Metal) · Python + PyTorch for model conversion
and reference checks · built on Windows (xtool in WSL), installed with SideStore

## What it does

| Workflow | Model | On an iPhone 17 |
| --- | --- | --- |
| Text to image | MOSS-Image (5B DiT, Qwen3.5-9B text encoder, FLUX.2 VAE) | 1024 × 1024 in ~75 s (4 steps) |
| Text to image, anime | Anima Turbo (2B DiT, Qwen3-0.6B + adapter) | 1024 × 1024 in ~43 s (8 steps) |
| Instruction edit | MOSS-Image + edit LoRA | one photo, a sentence |
| Masked repaint | MOSS-Image + AnyPaint LoRA | paint the area, describe the result |

- **LoRAs on the phone:** import kohya, PEFT or ComfyUI LoRA files; they are converted once
  on the device and can be stacked with their own strengths.
- **Workflows as files:** each workflow is a small JSON file (model, task, steps, LoRAs,
  output size); the composer shows only the inputs that workflow takes.
- **A queue and live previews:** runs queue up; the running one shows a cheap preview
  decoded straight from the latents at every step, and stops cleanly after the current step.
- **A gallery with tags:** results are tagged automatically (model, workflow, size, date)
  and by hand (projects, favourites); one search filters everything, and filters can be
  saved as views.

## How it fits in 3.3 GB

The phone has 7.5 GB, but an app sideloaded with SideStore gets about 3.3 GB (the
increased-memory entitlement is stripped). The models alone are several times that, so
nothing is ever fully loaded:

- **Streaming weights.** The DiT's block weights stay in the model file and are read for
  each step; a patch to ccv adds read-ahead, so the next block's weights arrive while the
  current one computes (wait per step 3.1 s → ~1 s). The 9B text encoder streams the same
  way, once per prompt.
- **int8 matmuls on the neural accelerators.** DiT weights are stored as int8 rows with
  fp16 row scales (fitted on the PC as ccv fits them); the GPU multiplies them with int8
  matmuls: 279 → 215 ms per transformer block at 1024², with the image unchanged by eye.
  Text encoders use 8-bit palettized weights instead (int8 activations cost Qwen3 too much
  accuracy).
- **Stages, not one graph.** Text encoder, DiT and VAE each load, run and release in turn.
- **Measured, not guessed.** Each choice was benchmarked on the phone first: e.g. 4-bit
  weights turned out slower than fp16 here, and int8 attention saved 10% but cost 3.5%
  accuracy, so neither shipped.

## How the models were ported

The models are written from their official PyTorch code, layer by layer, in s4nnc's Swift
API (no Core ML conversion). For each model:

1. **A PyTorch reference** (`tools/<model>_reference.py`) runs the model in fp32 from the
   original full-precision weights and saves the inputs and outputs of every stage.
2. **A converter** (`tools/convert_<model>.py`) quantizes those weights into the app's
   format: one file per component (diffusion model, text encoder, VAE), with the tokenizer
   and embedding table inside, laid out so the phone can stream it front to back.
3. **An on-device check** feeds each stage the reference's own inputs and compares the
   outputs (relative error per stage), then times the stages at real sizes; reports are
   saved as files.

## Layout

```
Sources/Unnoodle/
  MOSS/, Anima/        model definitions, pipelines, on-device checks
  Engine/              sampling, LoRA import, model archives, parity, live previews
  Image/, Text/        VAE encoder/decoder, tokenizers, Qwen3.5 text encoder
  UI/                  composer dock, gallery, viewer, mask editor, sheets
  Workflow/            workflow files and per-run choices
tools/                 converters, PyTorch references, shared conversion code (tools/unnoodle)
patches/ccv/           engine patches applied at build time (streaming read-ahead and timing)
```

## Building

Needs WSL with Swift and [xtool](https://github.com/xtool-org/xtool) set up for iOS
cross-compilation. From the repo root, inside WSL:

```bash
bash build.sh my-change      # → dist/unnoodle-<date>-<commit>-my-change.ipa
```

Model files are not in the repository; the converters in `tools/` produce them from the
official checkpoints.

## Credits

Built on [s4nnc](https://github.com/liuliu/s4nnc) and [ccv](https://github.com/liuliu/ccv)
by Liu Liu (BSD). Models: MOSS-Image by OpenMOSS, Anima by CircleStone Labs, FLUX.2's VAE
by Black Forest Labs, Qwen3.5 / Qwen3 by Qwen; each under its own license. Fonts: Geist
(SIL OFL). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
