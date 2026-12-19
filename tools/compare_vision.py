#!/usr/bin/env python3
"""Compares the image encoder with transformers' on the released weights.

usage: compare_vision.py --probe .../muse_glimmer_vision_probe --model INT4_DIR
                         IMAGE [--out DIR]

Runs transformers in FP32 on the CPU with weights this script decodes itself,
then the probe's CPU reference and GPU encoder, and prints the relative RMS
difference of the patches after each layer and of the final rows. Run it with
`python3 -I`.
"""

import argparse
import inspect
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers.models.muse_glimmer import configuration_muse_glimmer as configs
from transformers.models.muse_glimmer import image_processing_muse_glimmer as images
from transformers.models.muse_glimmer import modeling_muse_glimmer as modeling


def vision_weights(directory):
    """The vision tensors as FP32, rounded to bfloat16 as the weights are."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    raw = {}
    for name, shard in index["weight_map"].items():
        if "vision" in name:
            raw.setdefault(shard, []).append(name)
    tensors = {}
    for shard, names in raw.items():
        with safe_open(directory / shard, "pt") as file:
            for name in names:
                tensors[name] = file.get_tensor(name)
    out = {}
    for name, value in tensors.items():
        stem, _, kind = name.rpartition(".")
        if kind in ("weight_scale", "weight_min"):
            continue
        if kind == "weight_packed":
            codes = torch.stack((value & 15, value >> 4), -1).flatten(1)
        elif value.dtype == torch.int8:
            codes = value
        else:
            out[name] = value.float()
            continue
        scale = tensors[stem + ".weight_scale"].float()
        weights = codes.float().unflatten(1, (-1, 32)) * scale[..., None]
        if kind == "weight_packed":
            weights += tensors[stem + ".weight_min"].float()[..., None]
        out[stem + ".weight"] = weights.flatten(1).bfloat16().float()
    return out


def load(module, weights, prefix):
    own = {
        name[len(prefix) :]: value
        for name, value in weights.items()
        if name.startswith(prefix)
    }
    module.load_state_dict(own, strict=True)
    return module.eval()


def swap_position_axes():
    """Looks patch (h, w) up at (w, h), as the model was trained.

    transformers 5.17.0 does not; later versions and llama.cpp do.
    """
    if "[0, 2, 1]" in inspect.getsource(modeling.MuseGlimmerVisionPatchEmbedder):
        return
    lookup = modeling.get_vision_interpolation_indices_and_weights
    modeling.get_vision_interpolation_indices_and_weights = (
        lambda grid, *args, **kwargs: lookup(grid[:, [0, 2, 1]], *args, **kwargs)
    )


def resized(picture):
    """With Pillow; torchvision's Lanczos rounds a few values differently."""
    down, across = images.smart_resize(picture.height, picture.width, 28, 4096)
    return picture.resize((across, down), Image.Resampling.LANCZOS)


def transformers_rows(directory, picture, dtype=torch.float32):
    config = configs.MuseGlimmerConfig.from_pretrained(directory)
    weights = vision_weights(directory)
    tower = load(
        modeling.MuseGlimmerVisionModel(config.vision_config),
        weights,
        "model.vision_tower.",
    )
    adapter = load(
        modeling.MuseGlimmerVisionAdapter(config), weights, "model.vision_adapter."
    )
    projection = weights["model.vision_projection.weight"].to(dtype)
    tower.to(dtype)
    adapter.to(dtype)
    batch = images.MuseGlimmerImageProcessor()(picture, return_tensors="pt")
    grid = batch["image_grid_thw"]
    layers = []
    for layer in tower.layers:
        layer.register_forward_hook(lambda m, i, o: layers.append(o))
    tower.layers[0].register_forward_pre_hook(lambda m, i: layers.append(i[0]))
    with torch.no_grad():
        merged = tower(batch["pixel_values"], grid).last_hidden_state
        rows = (adapter(merged) @ projection.T).float()
        eps = config.text_config.rms_norm_eps
        rows = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
    # The tower holds its patches window after window.
    down, across = grid[0, 1:].tolist()
    order = [
        y * across + x
        for top in range(0, down, 32)
        for left in range(0, across, 32)
        for y in range(top, min(top + 32, down))
        for x in range(left, min(left + 32, across))
    ]
    raster = torch.argsort(torch.tensor(order))
    return (
        batch["pixel_values"].numpy(),
        [layer.reshape(len(order), -1)[raster].float().numpy() for layer in layers],
        rows.numpy(),
    )


def patches(path, across):
    """The probe's pixels as the processor lays them out."""
    pixels = np.fromfile(path, np.uint8).reshape(-1, across, 3)
    rows, columns = pixels.shape[0] // 14, across // 14
    tiles = pixels.reshape(rows, 14, columns, 14, 3).transpose(0, 2, 4, 1, 3)
    frame = tiles.reshape(rows * columns, -1) / 127.5 - 1.0
    return np.concatenate((frame, frame), 1).astype(np.float32)


def error(got, want):
    return float(np.sqrt(np.mean((got - want) ** 2) / np.mean(want**2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument(
        "--bfloat16",
        action="store_true",
        help="also compare transformers in bfloat16, the released precision",
    )
    parser.add_argument("image", type=pathlib.Path)
    args = parser.parse_args()
    out = args.out or pathlib.Path(tempfile.mkdtemp(prefix="compare_vision_"))
    out.mkdir(parents=True, exist_ok=True)

    picture = resized(Image.open(args.image).convert("RGB"))
    swap_position_axes()
    values, layers, rows = transformers_rows(args.model, picture)
    failed = False
    if args.bfloat16:
        _, mine, last = transformers_rows(args.model, picture, torch.bfloat16)
        print("transformers in bfloat16:")
        print("  layers", " ".join(f"{error(a, b):.1e}" for a, b in zip(mine, layers)))
        print(f"  rows {error(last, rows):.2e}")
    for mode in ("cpu", "gpu"):
        prefix = out / mode
        command = [args.probe, args.model, args.image, mode, prefix]
        printed = subprocess.run(command, check=True, capture_output=True, text=True)
        across = int(printed.stdout.split()[0])
        difference = np.abs(patches(f"{prefix}.rgb", across) - values).max()
        mine = np.fromfile(f"{prefix}.layers", np.float32)
        mine = mine.reshape(len(layers), *layers[0].shape)
        each = [error(a, b) for a, b in zip(mine, layers)]
        last = error(
            np.fromfile(f"{prefix}.rows", np.float32).reshape(rows.shape), rows
        )
        print(f"{mode}: {printed.stdout.strip()}")
        print(f"  largest pixel difference {difference * 127.5:.3f} of 255")
        print("  layers", " ".join(f"{e:.1e}" for e in each))
        print(f"  rows {last:.2e}")
        failed |= difference > 1e-5 or last > (1e-3 if mode == "cpu" else 6e-2)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
