"""Matches a placed necklace to the light of the photo, with PCT-Net (models/pct_net.onnx, 19 MB, about 2 seconds on one core).

The model gives light and dark, and a quarter of its warmth. The rest of the colour, and the overall brightness, stay the necklace's own.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from prepare_necklace import Unsure

f32 = np.float32
MODEL = Path(__file__).resolve().parent / "models" / "pct_net.onnx"
LOCAL = 0.9             # how fully each part follows the light on the skin beside it; 0 switches this off
TINT = 0.5              # share of the shadow's own colour that is taken over: light in a shadow comes off the skin and is warmer
WARMTH = 0.25           # share of the model's colour change that is kept; at 1 yellow gold turns rosy and pearls turn pink
SMOOTH = 3.0            # the model answers in small tiles, which would show as squares on plain stones


@lru_cache(maxsize=1)
def model():
    if not MODEL.is_file():
        raise Unsure("the lighting model is missing: tryon/models/pct_net.onnx")
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1      # stay light on the computer
    return onnxruntime.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def recipe(photo, seen):
    """What the model would do to each colour at each point: 12 numbers per pixel, at 256 x 256."""
    rows, cols = (((np.arange(256) + 0.5) * n / 256).astype(int) for n in seen.shape)
    outline = seen.astype(f32)[rows][:, cols]
    small = cv2.resize(photo[..., ::-1].astype(f32) / 255, (256, 256), interpolation=cv2.INTER_AREA)
    maps = model().run(None, {"picture": np.dstack([small, outline]).transpose(2, 0, 1)[None].astype(f32)})[0][0]
    inside = cv2.dilate((outline > 0.05).astype(f32), np.ones((5, 5)))
    around = np.maximum(cv2.GaussianBlur(inside, (0, 0), SMOOTH), 1e-3)
    return [np.where(inside > 0, cv2.GaussianBlur(m.astype(f32) * inside, (0, 0), SMOOTH) / around, m).astype(f32) for m in maps]


def match(colour, crop, seen, solid):
    """colour: the piece's own colours (BGR 0-255), crop: the photo, seen: how much of the piece shows (0-1), solid: where it fully shows."""
    height, width = seen.shape
    gx, gy = np.meshgrid(np.linspace(0, 255, width, dtype=f32), np.linspace(0, 255, height, dtype=f32))
    r = [cv2.remap(m, gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for m in recipe(crop * (1 - seen[..., None]) + colour * seen[..., None], seen)]
    rgb = np.clip(colour[..., ::-1], 0, 255).astype(f32) / 255
    lit = np.dstack([sum(r[3 * i + j] * rgb[..., j] for j in range(3)) + r[9 + i] for i in range(3)]).clip(0, 1)
    own, lit = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), cv2.cvtColor(lit.astype(f32), cv2.COLOR_RGB2LAB)
    # bend the middle tones until the piece is as light as it really is; highlights and deep shadows stay
    light, target = np.clip(lit[..., 0] / 100, 0, 1), own[..., 0][solid].mean() / 100
    low, high = 0.2, 3.0
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if (light[solid] ** middle).mean() > target else (low, middle)
    mixed = np.dstack([light ** high * 100, own[..., 1:] * (1 - WARMTH) + lit[..., 1:] * WARMTH]).astype(f32)
    return np.clip(cv2.cvtColor(mixed, cv2.COLOR_LAB2BGR) * 255, 0, 255)


def on_skin(crop, skin, solid, ppc):
    """The light on each part of the piece, compared with its well lit parts, for blue, green and red. Read from the bare skin around it: skin has one colour, so darker skin there means less light."""
    linear = np.clip(crop / 255, 0, 1).astype(f32) ** f32(2.2)
    blur = lambda m, cm: cv2.GaussianBlur(m.astype(f32), (0, 0), cm * ppc)
    skin = (skin > 0.6).astype(f32)
    guess, trust = np.zeros_like(linear), np.zeros_like(skin)
    for cm in (0.35, 0.9, 2.5):              # the nearest skin counts first; where there is none, skin further away
        near = blur(skin, cm)
        here = np.clip(near / 0.25, 0, 1) * (1 - trust)
        guess += (here / np.maximum(near, 1e-4))[..., None] * blur(linear * skin[..., None], cm)
        trust += here
    known = solid & (trust > 0.5)
    if known.sum() < 0.5 * solid.sum():      # hardly any bare skin beside the piece: nothing to read
        return np.ones_like(linear)
    grey = lambda m: m @ f32([0.0722, 0.7152, 0.2126])
    guess = guess / np.maximum(trust, 1e-3)[..., None]
    lit = known & (grey(guess) >= np.percentile(grey(guess)[known], 75))
    usual = np.median(guess[lit], 0)
    ratio = np.maximum(guess, 1e-4) / np.maximum(usual, 1e-4)
    level = np.clip(grey(guess) / max(float(grey(usual)), 1e-4), 0.04, 1.1)[..., None]
    tint = np.clip(ratio / np.maximum((grey(guess) / max(float(grey(usual)), 1e-4))[..., None], 1e-4), 0.4, 2.0)
    light = level ** f32(LOCAL) * tint ** f32(TINT)
    sure = np.clip(trust, 0, 1)[..., None]
    return light * sure + 1 - sure


def shade(colour, crop, skin, solid, ppc):
    """The piece darkened where the skin beside it is in shadow."""
    return colour * on_skin(crop, skin, solid, ppc) ** f32(1 / 2.2)
