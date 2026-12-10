"""Read source checkpoints as float32 tensors: one safetensors file (ComfyUI int8 +
ConvRot dequantized exactly), or a sharded diffusers folder."""
import json
import os

import torch
from safetensors import safe_open

from .quant import hadamard


class DiffusersSource:
    """The official transformer folder: sharded safetensors, q/k/v as separate tensors."""

    def __init__(self, folder, device):
        index = json.load(open(os.path.join(folder, "diffusion_pytorch_model.safetensors.index.json")))
        self.files = {}
        self.where = {}
        for key, shard in index["weight_map"].items():
            if shard not in self.files:
                self.files[shard] = safe_open(os.path.join(folder, shard), framework="pt", device="cpu")
            self.where[key] = self.files[shard]
        self.device = device

    def get(self, name):
        return self.where[name].get_tensor(name).to(self.device, torch.float32)

    def tensor(self, base, slot):
        name = base + (".bias" if slot == "bias" else ".weight")
        if name not in self.where and base.endswith(".proj.qkv"):
            stem = base[: -len("qkv")]
            return torch.cat([self.get(stem + part + ".weight") for part in "qkv"])
        return self.get(name)



class Source:
    def __init__(self, path, device):
        self.f = safe_open(path, framework="pt", device="cpu")
        self.keys = set(self.f.keys())
        self.device = device
        self.h = {}

    def quant_config(self, base):
        key = base + ".comfy_quant"
        if key not in self.keys:
            return None
        return json.loads(bytes(self.f.get_tensor(key).tolist()).decode())

    def tensor(self, base, slot):
        name = base + (".bias" if slot == "bias" else ".weight")
        t = self.f.get_tensor(name)
        conf = self.quant_config(base) if slot == "weight" else None
        if conf is None:
            return t.to(self.device, torch.float32)
        assert conf["format"] == "int8_tensorwise", conf
        scale = self.f.get_tensor(base + ".weight_scale").to(self.device, torch.float32)
        w = t.to(self.device, torch.float32) * scale
        if conf.get("convrot"):
            g = int(conf.get("convrot_groupsize", 256))
            if g not in self.h:
                self.h[g] = hadamard(g, self.device)
            rows, cols = w.shape
            w = (w.reshape(rows, cols // g, g) @ self.h[g]).reshape(rows, cols)
        return w



def open_source(path, device):
    """A folder with a safetensors index is read as diffusers shards, anything else as one file."""
    return DiffusersSource(path, device) if os.path.isdir(path) else Source(path, device)
