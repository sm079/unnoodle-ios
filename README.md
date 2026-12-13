# unnoodle

Make and edit images on an iPhone, with the models running on the phone itself.

![unnoodle: type a prompt, watch the image form, zoom in, paint a mask, edit in place, keep it all in a gallery](docs/media/hero.png)

## What it does

- **Text to image.** Type a prompt and queue it; the image forms on screen step by step.
- **A queue.** Queue several runs and keep working while they go through.
- **Editing.** Paint over part of a photo and describe the change, or edit a photo with a
  sentence.
- **A gallery.** Results are tagged automatically; search, favourites and saved filters.
- **LoRAs.** Import LoRA files (kohya, PEFT or ComfyUI) on the phone and stack them.
- **Workflows as files.** Each workflow is a small JSON file (model, task, steps, LoRAs,
  output size), so adding a model or a variation is mostly adding a file.

## Getting it

Installed with [SideStore](https://sidestore.io) from an `.ipa` built from this repository
(see [Building](#building)). Model files are not included: [docs/models.md](docs/models.md)
explains where to download them and how to convert them.

## How it works

Models are written from their official PyTorch code, layer by layer, on
[s4nnc](https://github.com/liuliu/s4nnc) / ccv (Metal), with no Core ML conversion. The
weights stay on disk and are streamed in as each stage needs them, so large models fit in
the memory iOS gives an app. For each model:

1. **A PyTorch reference** (`tools/<model>_reference.py`) runs the model in fp32 and saves
   the inputs and outputs of every stage.
2. **A converter** (`tools/convert_<model>.py`) quantizes the weights into the app's
   format: one file per component (diffusion model, text encoder, VAE).
3. **An on-device check** compares each stage against the reference and times it.

## Layout

```
Sources/Unnoodle/
  <Model>/             one folder per model: definition, pipeline, on-device check
  Engine/              sampling, LoRA import, model archives, parity, live previews
  Image/, Text/        VAE encoder/decoder, tokenizers, text encoders
  UI/                  composer, gallery, viewer, mask editor, sheets
  Workflow/            workflow files and per-run choices
tools/                 converters, PyTorch references, shared conversion code
patches/ccv/           engine patches applied at build time
```

## Building

Needs WSL with Swift and [xtool](https://github.com/xtool-org/xtool) set up for iOS
cross-compilation. From the repo root, inside WSL:

```bash
bash build.sh my-change      # → dist/unnoodle-<date>-<commit>-my-change.ipa
```

## Status

Work in progress. It's a personal project and changes often; more models are on the way.

## Credits

Built on [s4nnc](https://github.com/liuliu/s4nnc) and [ccv](https://github.com/liuliu/ccv)
by Liu Liu (BSD). Model weights are not included and stay under their own licenses. Fonts:
Geist (SIL OFL). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
