#!/usr/bin/env python3
"""Writes tests/fixtures/vision.json from transformers and Pillow.

usage: make_vision_fixtures.py OUTPUT

grids: image sizes and the token grid transformers' processor gives them.
resizes: SHA-256 of Pillow's Lanczos resize of the picture that Pattern() in
tests/vision_test.cpp draws.
"""

import hashlib
import json
import math
import random
import sys

import numpy as np
from PIL import Image
from transformers.models.muse_glimmer.image_processing_muse_glimmer import (
    smart_resize,
)

TOKEN = 28
MAX_TOKENS = 4096


def pattern(width, height):
    y, x, c = np.mgrid[0:height, 0:width, 0:3]
    values = x * x * 7 + y * 13 + x * y * 3 + c * 101
    return Image.fromarray((values & 255).astype(np.uint8))


def tied(width, height):
    """Whether two grids are equally close to the image's shape.

    transformers takes the one that a Python set yields first and GridFor the
    larger, so such sizes are left to tests/fixtures/vision_smart_resize.txt.
    """
    down, across = height / TOKEN, width / TOKEN
    ratio = across / down
    if down * across > MAX_TOKENS:
        down = (MAX_TOKENS / ratio) ** 0.5
        across = down * ratio
    distances = [
        abs(h / w - height / width)
        for h, w in {
            (h, w)
            for h in (math.floor(down), math.ceil(down))
            for w in (math.floor(across), math.ceil(across))
        }
        if h >= 1 and w >= 1 and h * w <= MAX_TOKENS
    ]
    return distances.count(min(distances, default=None)) > 1


def grids():
    rng = random.Random(1)
    sizes = [(640, 480), (1920, 1080), (4000, 3000), (3024, 4032), (900, 10)]
    sizes += [(1, 1), (27, 5000), (28, 28), (20000, 100), (1792, 1792)]
    sizes += [
        (int(2 ** rng.uniform(0, 14)), int(2 ** rng.uniform(0, 14)))
        for _ in range(400)
    ]
    out = []
    for width, height in sizes:
        if tied(width, height):
            continue
        down, across = smart_resize(height, width, TOKEN, MAX_TOKENS)
        if down * across <= MAX_TOKENS * TOKEN * TOKEN:
            out.append([width, height, across // TOKEN, down // TOKEN])
    return out


def resizes():
    cases = [(100, 70, 84, 56), (37, 53, 56, 84), (640, 480, 644, 476)]
    cases += [(500, 333, 28, 196), (9, 4, 28, 28), (56, 400, 56, 84)]
    out = []
    for width, height, to_width, to_height in cases:
        resized = pattern(width, height).resize(
            (to_width, to_height), Image.Resampling.LANCZOS
        )
        digest = hashlib.sha256(resized.tobytes()).hexdigest()
        out.append([width, height, to_width, to_height, digest])
    return out


with open(sys.argv[1], "w") as file:
    file.write('{"grids": [\n')
    file.write(",\n".join(json.dumps(g) for g in grids()))
    file.write('\n],\n"resizes": [\n')
    file.write(",\n".join(json.dumps(r) for r in resizes()))
    file.write("\n]}\n")
