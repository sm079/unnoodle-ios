"""Repackages converted model files into the single-file layout: one file per component
(diffusion model, text encoder, VAE), LoRAs as their own files. No requantizing: tensor
rows and external data are copied as they are.

  python repack_models.py <old models dir> <new dir>
"""
import os
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unnoodle.store import make_single_file  # noqa: E402

# output: (stores merged into one index, their external data or None, [(blob name, file)])
LAYOUT = {
    "moss_image_sft_i8x.ckpt": (["moss_image_sft_i8x.ckpt"], "moss_image_sft_i8x.ckpt-tensordata", []),
    "qwen3.5_9b_q8p.ckpt": (["qwen3.5_9b_q8p_v2.ckpt"], "qwen3.5_9b_q8p.ckpt-tensordata",
                            [("embedding", "qwen3.5_9b_embed_i8.bin"), ("tokenizer", "qwen3.5_tokenizer.json")]),
    "flux2_vae_f16.ckpt": (["flux2_vae_decoder_f16.ckpt", "flux2_vae_encoder_f16.ckpt"], None, []),
    "anima_turbo_v1.2_i8x.ckpt": (["anima_turbo_v1.2_i8x.ckpt", "anima_adapter_f16.ckpt"],
                                  "anima_turbo_v1.2_i8x.ckpt-tensordata",
                                  [("adapter_embedding", "anima_adapter_embed_i8.bin")]),
    "anima_qwen3_0.6b_q8p.ckpt": (["anima_qwen3_0.6b_q8p.ckpt"], "anima_qwen3_0.6b_q8p.ckpt-tensordata",
                                  [("embedding", "anima_qwen3_embed_i8.bin"), ("tokenizer", "anima_qwen_tokenizer.json"),
                                   ("t5_tokenizer", "anima_t5_tokenizer.json")]),
    "anima_vae_f16.ckpt": (["anima_vae_decoder_f16.ckpt"], None, []),
}


def merge_index(sources, out):
    """Copies every `tensors` row of the source stores into one new SQLite store."""
    db = sqlite3.connect(out)
    first = sqlite3.connect(sources[0])
    schema = first.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='tensors'").fetchone()[0]
    first.close()
    db.execute(schema)
    for path in sources:
        src = sqlite3.connect(path)
        rows = src.execute("SELECT * FROM tensors").fetchall()
        src.close()
        placeholders = ",".join("?" * len(rows[0]))
        db.executemany(f"INSERT OR REPLACE INTO tensors VALUES ({placeholders})", rows)
    db.commit()
    db.close()


def main(old, new):
    os.makedirs(new, exist_ok=True)
    for name, (stores, data, blobs) in LAYOUT.items():
        with tempfile.TemporaryDirectory() as tmp:
            index = os.path.join(tmp, "index.sqlite")
            merge_index([os.path.join(old, s) for s in stores], index)
            out = os.path.join(new, name)
            if data is None and not blobs:
                shutil.copyfile(index, out)
                size = os.path.getsize(out)
            else:
                size = make_single_file(
                    index, os.path.join(old, data) if data else None, out,
                    [(b, os.path.join(old, f)) for b, f in blobs])
        print(f"{name}: {size / 2**30:.2f} GiB from {', '.join(stores + ([data] if data else []) + [f for _, f in blobs])}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
