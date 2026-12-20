#!/usr/bin/env python3
"""Compares the text model with transformers' on the released weights.

usage: compare_text.py --probe .../muse_glimmer_gpu_probe --model INT4_DIR
                       --out DIR TEXT... [--tokens N] [--first N]

Evaluates each text in FP32 with transformers' own layers, one layer at a time,
on weights this script decodes itself, with the rounding described in
qat_quantization_spec.json. Then runs the GPU engine on the same tokens and
compares the logits from position --first on: the mean KL divergence, the share
of equal top tokens, and the log-probability of the text. `--extra NAME=PREFIX`
adds logits that another program wrote to PREFIX<text>.logits as FP32 rows.
Run it with `python3 -I`.
"""

import argparse
import json
import pathlib
import subprocess

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.muse_glimmer import configuration_muse_glimmer as configs
from transformers.models.muse_glimmer import modeling_muse_glimmer as modeling

PREFIX = "model.language_model."


class Weights:
    def __init__(self, directory, device, exact):
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        self.shards = index["weight_map"]
        self.directory, self.device, self.exact = directory, device, exact

    def raw(self, name):
        with safe_open(self.directory / self.shards[name], "pt") as file:
            return file.get_tensor(name).to(self.device)

    def tensor(self, name):
        """One weight as packed_quant_config.json says to read it."""
        if name in self.shards:
            return self.raw(name).float()
        packed = self.raw(name + "_packed")
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(1).float()
        scale = self.raw(name + "_scale").float()[..., None]
        offset = self.raw(name + "_offset").float()[..., None]
        values = (codes.unflatten(1, (-1, 256)) + offset) * scale
        values = values.flatten(1)
        return values if self.exact else values.bfloat16().float()

    def load(self, module, prefix):
        names = {n.removesuffix("_packed") for n in self.shards if n.startswith(prefix)}
        names = {n for n in names if not n.endswith(("_scale", "_offset"))}
        module.load_state_dict(
            {n[len(prefix) :]: self.tensor(n) for n in names}, strict=True, assign=True
        )
        return module.eval()


def round_activations(x):
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    return (x / scale).round().clamp(-127, 127) * scale


def round_kv(x):
    groups = x.float().unflatten(-1, (-1, 32))
    low, high = groups.amin(-1, keepdim=True), groups.amax(-1, keepdim=True)
    span = torch.where(high - low > 0, high - low, high.abs())
    scale = (span / 15).clamp_min(2**-24).half().float()
    offset = (low / scale).half().float()
    # A nearly constant group far from zero overflows binary16; widen its scale.
    wide = (low.abs() * 2**-15).clamp_min(2**-24).half().float()
    scale = torch.where(offset.isfinite(), scale, wide)
    offset = (low / scale).half().float()
    codes = (groups / scale - offset).round().clamp(0, 15)
    return ((codes + offset) * scale).flatten(-2)


def add_trained_rounding(layer, config, is_global):
    """Hooks at the places the specification names."""
    for module in layer.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(
                lambda m, x: (round_activations(x[0]),)
            )
    if not is_global:
        return
    attention = layer.self_attn
    attention.v_proj.register_forward_hook(lambda m, i, o: round_kv(o))
    # The norm sees the queries and the keys, which have fewer heads.
    attention.qk_norm.register_forward_hook(
        lambda m, i, o: (
            round_kv(o)
            if o.shape[1] == config.num_key_value_heads
            else o
        )
    )


class LayerCache:
    """Keys and values of one layer, cut to what its window can still reach."""

    def __init__(self, window):
        self.window, self.k, self.v = window, None, None

    def update(self, k, v, *_):
        if self.k is not None:
            k, v = torch.cat((self.k, k), 2), torch.cat((self.v, v), 2)
        self.k, self.v = k, v
        if self.window:
            self.k = k[:, :, -self.window :]
            self.v = v[:, :, -self.window :]
        return k, v


def visible(start, rows, held, window, device):
    """Which of `held` keys before and among the rows each row may see."""
    query = torch.arange(start, start + rows, device=device)[:, None]
    key = torch.arange(start + rows - held, start + rows, device=device)[None]
    mask = key <= query
    return mask & (key > query - window) if window else mask


def check_masks(config, device):
    """`visible` against the masks transformers itself builds."""
    length = config.sliding_window + 300
    config._attn_implementation = "sdpa"
    arguments = {
        "config": config,
        "inputs_embeds": torch.zeros(1, length, 1, device=device),
        "attention_mask": torch.ones(1, length, dtype=torch.long, device=device),
        "past_key_values": None,
        "position_ids": torch.arange(length, device=device)[None],
    }
    for build, window in (
        (create_causal_mask, 0),
        (create_sliding_window_causal_mask, config.sliding_window),
    ):
        theirs = build(**arguments)
        mine = visible(0, length, length, window, device)
        if theirs is None:
            theirs = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        assert torch.equal(theirs.reshape(length, length), mine), build.__name__


@torch.no_grad()
def transformers_logits(args, tokens, path, trained=True, nudge=0.0):
    config = configs.MuseGlimmerConfig.from_pretrained(args.model).text_config
    device = torch.device(args.device)
    check_masks(config, device)
    # torch 2.14.1's fused attention returns garbage on gfx1151.
    config._attn_implementation = "eager"
    weights = Weights(args.model, device, args.exact_weights)
    ids = torch.tensor(tokens, device=device)[None]
    with torch.device("meta"):
        embed = modeling.MuseGlimmerTextNormedEmbedding(
            config.vocab_size, config.hidden_size, config.pad_token_id,
            config.rms_norm_eps)
    rows = weights.load(embed, PREFIX + "embed_tokens.")(ids)
    del embed
    if nudge:
        noise = torch.Generator(device).manual_seed(1)
        rows *= 1 + nudge * torch.randn(rows.shape, generator=noise, device=device)
    layers = open(path + ".layers", "wb") if args.layers else None
    rotary = modeling.MuseGlimmerTextRotaryEmbedding(config).to(device)
    position = torch.arange(len(tokens), device=device)[None]
    for index, kind in enumerate(config.layer_types):
        with torch.device("meta"):
            layer = modeling.MuseGlimmerTextDecoderLayer(config, index)
        weights.load(layer, f"{PREFIX}layers.{index}.")
        window = config.sliding_window if kind == "sliding_attention" else 0
        if trained:
            add_trained_rounding(layer, config, not window)
        cache = LayerCache(window)
        out = []
        for start in range(0, len(tokens), args.chunk):
            part = rows[:, start : start + args.chunk]
            count = part.shape[1]
            held = min(start, window) if window else start
            angles = None
            if config.layer_rope_theta[index]:
                angles = rotary(part, position[:, start : start + count])
            mask = visible(start, count, held + count, window, device)
            mask = torch.where(mask, 0.0, -torch.inf)[None, None]
            out.append(
                layer(part, attention_mask=mask, position_embeddings=angles,
                      past_key_values=cache)
            )
        rows = torch.cat(out, 1)
        del layer, cache, out
        if layers:
            layers.write(rows.cpu().numpy().tobytes())
        torch.cuda.empty_cache()
        if not torch.isfinite(rows).all():
            raise SystemExit(f"layer {index} gave a value that is not finite")
    if layers:
        layers.close()
    norm = weights.load(
        modeling.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        PREFIX + "norm.")
    head = weights.tensor("lm_head.weight")
    cap = config.final_logit_softcapping
    with open(path, "wb") as file:
        for part in rows[0, args.first :].split(512):
            part = norm(part)
            if trained:
                part = round_activations(part)
            logits = functional.linear(part, head).float()
            logits = torch.tanh(logits * config.output_multiplier / cap) * cap
            file.write(logits.cpu().numpy().tobytes())


def read(path, rows):
    return np.memmap(path, np.float32, "r").reshape(rows, -1)


@torch.no_grad()
def compare(args, tokens, want, got):
    """Per position: KL(want || got), equal top token, both log-probabilities."""
    rows = len(tokens) - args.first
    want, got = read(want, rows), read(got, rows)
    target = torch.tensor(tokens[args.first + 1 :], device=args.device)
    kl, same, loss = [], [], []
    for start in range(0, rows, 256):
        p, q = (
            torch.tensor(np.array(x[start : start + 256]), device=args.device)
            .double().log_softmax(-1) for x in (want, got))
        kl.append((p.exp() * (p - q)).sum(-1))
        same.append(p.argmax(-1) == q.argmax(-1))
        next_token = target[start : start + 256][:, None]
        loss.append(torch.cat(
            [-x[: len(next_token)].gather(1, next_token) for x in (p, q)], 1))
    return [torch.cat(x).cpu().numpy() for x in (kl, same, loss)]


def report(name, first, kl, same, loss):
    """One line for the positions within the sliding window, one for the rest."""
    edge = max(0, 2048 - first)
    for label, part in (("< 2048", slice(0, edge)), (">= 2048", slice(edge, None))):
        if not len(kl[part]):
            continue
        each = loss[part]
        change = each[:, 1] - each[:, 0]
        # Blocks of 64 positions, since neighbors are not independent.
        blocks = change[: len(change) // 64 * 64].reshape(-1, 64).mean(1)
        error = 1.96 * blocks.std(ddof=1) / len(blocks) ** 0.5
        print(f"  {name:12} {label:8} KL mean {kl[part].mean():.4f} "
              f"median {np.median(kl[part]):.4f} max {kl[part].max():.2f}  "
              f"top-1 {same[part].mean():.1%}  "
              f"PPL {np.exp(each[:, 1].mean()):.3f} against "
              f"{np.exp(each[:, 0].mean()):.3f}  "
              f"dNLL {change.mean():+.4f} +- {error:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe")
    parser.add_argument("--model", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--skip", type=int, default=0, help="characters to skip")
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--float", action="store_true",
                        help="also transformers without the trained rounding")
    parser.add_argument("--nudged", action="store_true",
                        help="also transformers with its embeddings changed by 1e-6")
    parser.add_argument("--exact-weights", action="store_true",
                        help="do not round the decoded weights to bfloat16")
    parser.add_argument("--layers", action="store_true",
                        help="also write the rows after each layer")
    parser.add_argument("--extra", action="append", default=[])
    parser.add_argument("text", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    for text in args.text:
        content = text.read_text(errors="ignore")[args.skip :]
        tokens = [200000] + tokenizer.encode(content, add_special_tokens=False).ids
        tokens = tokens[: args.tokens]
        stem = args.out / text.stem
        ids = pathlib.Path(f"{stem}.tokens")
        ids.write_text(" ".join(map(str, tokens)))
        want = f"{stem}.reference"
        if not pathlib.Path(want).exists():
            transformers_logits(args, tokens, want + ".part")
            pathlib.Path(want + ".part").rename(want)
        arms = {}
        if args.probe:
            arms = {"prefill": f"{stem}.prefill", "decode": f"{stem}.decode"}
            if not pathlib.Path(arms["decode"]).exists():
                subprocess.run([args.probe, args.model, ids, "logits",
                                str(args.first), *arms.values()], check=True)
        if args.float:
            arms["float"] = f"{stem}.float"
            if not pathlib.Path(arms["float"]).exists():
                transformers_logits(args, tokens, arms["float"], trained=False)
        if args.nudged:
            arms["nudged"] = f"{stem}.nudged"
            if not pathlib.Path(arms["nudged"]).exists():
                transformers_logits(args, tokens, arms["nudged"], nudge=1e-6)
        for extra in args.extra:
            name, _, prefix = extra.partition("=")
            arms[name] = f"{prefix}{text.stem}.logits"
        print(f"{text.stem}: {len(tokens)} tokens, from {args.first}", flush=True)
        for name, path in arms.items():
            report(name, args.first, *compare(args, tokens, want, path))


if __name__ == "__main__":
    main()
