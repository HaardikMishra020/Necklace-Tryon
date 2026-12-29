"""Put the real necklace photo where an AI try-on drew its necklace, with the AI's shading.

Run:  .venv\\Scripts\\python ai_guided.py BARE AI PRODUCT OUTDIR
BARE is the photo given to the model, AI is what the model returned (same framing).
No tracing by hand: path, size, hidden ends and shadows are read from the AI image.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

bare_file, ai_file, product_file, out_dir = sys.argv[1:5]
OUT = Path(out_dir)
OUT.mkdir(parents=True, exist_ok=True)

# Reuse the cut-out and bending code; it reads its settings from a file on import.
(OUT / "base-settings.json").write_text(json.dumps({"size": 1.0, "end_fade": 0.0}))
sys.argv = ["place_necklace.py", str((OUT / "base-settings.json").resolve()), str(OUT.resolve())]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import place_necklace as pn  # noqa: E402

bare = cv2.imread(bare_file)
side = bare.shape[0]
ai = cv2.resize(cv2.imread(ai_file), (side, side), interpolation=cv2.INTER_CUBIC)
product = cv2.imread(product_file)


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def blur_inside(values, where, sigma):
    """Average of the values over the pixels in `where` only."""
    w = where.astype(np.float32)
    return cv2.GaussianBlur(values * w, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(w, (0, 0), sigma), 1e-4)


def disc(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


# 1. Where did the AI put a necklace? Gold-coloured AND different from the bare photo.
hsv = cv2.cvtColor(ai, cv2.COLOR_BGR2HSV)
changed = cv2.GaussianBlur(np.abs(ai.astype(np.float32) - bare).max(2), (0, 0), 2) > 30
found = ((hsv[..., 0] > 5) & (hsv[..., 0] < 35) & (hsv[..., 1] > 110) & changed).astype(np.uint8) * 255
found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, disc(7))
_, labels, stats, _ = cv2.connectedComponentsWithStats(found)
ai_mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255


def trim_hooks(points):
    """Drop end points that turn sharply away from the run of the curve (clasps, stray bits)."""
    def turns(p):
        a, b = p[1] - p[0], p[5] - p[1]
        return a @ b < np.cos(np.radians(30)) * np.linalg.norm(a) * np.linalg.norm(b)
    for _ in range(2):
        for _ in range(6):
            if turns(points):
                points = points[1:]
        points = points[::-1]
    return points


def inner_edge(mask, count=36):
    """The upper (inner) edge of a U-shaped necklace, left to right, and its typical depth."""
    ys, xs = np.nonzero(mask)
    cx = (xs.min() + xs.max()) / 2
    cy = ys.min() - 0.08 * (xs.max() - xs.min())
    angle = np.arctan2(ys - cy, xs - cx)
    radius = np.hypot(xs - cx, ys - cy)
    edges = np.linspace(angle.min(), angle.max(), count + 1)
    rows = []
    for a0, a1 in zip(edges, edges[1:]):
        r = radius[(angle >= a0) & (angle <= a1)]
        if len(r) > 20:
            rows.append(((a0 + a1) / 2, np.percentile(r, 1), np.percentile(r, 99)))
    a, inner, outer = map(np.array, zip(*rows))
    depth = np.median((outer - inner)[len(a) // 6: -len(a) // 6])
    inner = np.array([np.median(inner[max(0, i - 2): i + 3]) if 1 < i < len(inner) - 2 else inner[i]
                      for i in range(len(inner))])
    order = np.argsort(-a)                                  # left end first
    points = np.c_[cx + inner * np.cos(a), cy + inner * np.sin(a)][order]
    return trim_hooks(points), float(depth)


product_mask = pn.cut_out(product)
src, src_depth = inner_edge(product_mask)
dst, dst_depth = inner_edge(ai_mask)

# 2. Bend the real necklace so its inner edge follows the AI's, at the AI's depth.
pn.CFG.update(neck_box=[0, 0, side, side], neck_curve=dst.tolist(), neck_curve_size=side,
              necklace_curve=src.tolist(), necklace_curve_size=product.shape[1])
length = lambda p: pn.smooth_curve(p)[2][-1]
along = length(dst) / length(src)
# One scale for length and depth, so no piece is stretched; spare length goes behind the neck.
pn.CFG.update(pixel_scale=dst_depth / src_depth * 0.95, end_fade=0.012)
colour, alpha, _ = pn.bend(product, product_mask, pn.CFG["size"])

# Stay near the AI's footprint: this carries over where it tucks behind hair or neck.
gate = cv2.GaussianBlur(cv2.dilate(ai_mask, disc(22)), (0, 0), 3).astype(np.float32) / 255
alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6) * gate

# 3a. Take the AI's light and shade on the metal (broad changes only, not its details).
ours, theirs = alpha > 0.6, ai_mask > 0
ratio = blur_inside(gray(ai), theirs, 22) / np.maximum(blur_inside(gray(colour), ours, 22), 1)
colour = np.clip(colour.astype(np.float32) * np.clip(ratio, 0.65, 1.3)[..., None], 0, 255).astype(np.uint8)
lab = cv2.cvtColor(colour, cv2.COLOR_BGR2LAB).astype(np.float32)
ai_lab = cv2.cvtColor(ai, cv2.COLOR_BGR2LAB).astype(np.float32)
lab[ours, 1:] += 0.6 * (ai_lab[theirs, 1:].mean(0) - lab[ours, 1:].mean(0))
colour = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

# 3b. Take the AI's shadows on the skin and apply them to the untouched photo.
shade = cv2.GaussianBlur(gray(ai), (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(gray(bare), (0, 0), 1.5), 8)
distance = cv2.distanceTransform(255 - ai_mask, cv2.DIST_L2, 5)
shade /= np.median(shade[(distance > 90) & (distance < 200)])     # ignore overall tone shifts
shade = np.clip(shade, 0.6, 1.0)
# Under the AI's necklace the skin is unknown, so spread the surrounding shade into it.
hole = (distance <= 12).astype(np.uint8) * 255
filled = cv2.inpaint((shade * 255).astype(np.uint8), hole, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
shade = cv2.GaussianBlur(filled, (0, 0), 7)
shade = 1 - (1 - shade) * np.clip((70 - distance) / 40, 0, 1)
contact = cv2.GaussianBlur(np.roll(alpha, 4, axis=0), (0, 0), 3) * 0.3
result = bare.astype(np.float32) * (shade * (1 - contact))[..., None]
result = result * (1 - alpha[..., None]) + colour * alpha[..., None]
result = np.clip(result, 0, 255).astype(np.uint8)

cv2.imwrite(str(OUT / "result.png"), result)
cv2.imwrite(str(OUT / "ai-mask.png"), ai_mask)
debug = ai.copy()
cv2.polylines(debug, [dst.astype(np.int32)], False, (0, 255, 0), 3)
flat = product.copy()
cv2.polylines(flat, [src.astype(np.int32)], False, (0, 255, 0), 12)
cv2.imwrite(str(OUT / "path-on-ai.png"), debug)
cv2.imwrite(str(OUT / "path-on-product.png"), cv2.resize(flat, (1024, int(1024 * flat.shape[0] / flat.shape[1]))))
print(f"Saved {OUT / 'result.png'}  depth ratio {dst_depth / src_depth:.3f}, length ratio {along:.3f}, used {pn.CFG['pixel_scale']:.3f}")
