"""Place the real necklace photo on a portrait by bending it along a curve.

Run:  .venv\\Scripts\\python place_necklace.py      (settings come from settings.json)
No AI redraws the necklace: every piece comes from the product photo.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
# Optional arguments (used by the app): a settings file and a folder for the results.
CFG = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "settings.json").read_text())
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "output"
WORK = OUT if len(sys.argv) > 2 else HERE / "work"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def read(key):
    image = cv2.imread(str(HERE / CFG[key]))
    if image is None:
        raise SystemExit(f"Cannot read {CFG[key]}")
    return image


def cut_out(image):
    """Gold against a plain grey background: keep the largest saturated, warm region."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # "min_brightness" can be raised to drop dark warm backgrounds such as wood.
    warm = ((h < 40) | (h > 170)) if CFG.get("keep_red") else ((h > 5) & (h < 40))
    mask = ((s > 110) & (v > CFG.get("min_brightness", 40)) & warm).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise SystemExit("No gold necklace found. Use a gold piece on a plain grey background.")
    mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
    if CFG.get("keep_pieces"):  # fine chains can break apart: keep every piece this big
        mask = (stats[labels, cv2.CC_STAT_AREA] >= CFG["keep_pieces"]).astype(np.uint8) * 255
        mask[labels == 0] = 0
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, contour in enumerate(contours):  # fill small highlight holes, keep real gaps
        if tree[0][i][3] >= 0 and cv2.contourArea(contour) < CFG.get("fill_holes", 6000):
            cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask


def smooth_curve(points, step=2.0):
    """Catmull-Rom through the points, resampled evenly. Returns points, tangents, lengths."""
    p = np.array(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    dense = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        t = np.linspace(0, 1, 60, endpoint=False)[:, None]
        dense.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                            + (3 * b - a - 3 * c + d) * t**3))
    dense = np.vstack(dense + [p[-2][None]])
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(dense, axis=0).T))]
    s = np.arange(0, length[-1], step)
    pts = np.c_[np.interp(s, length, dense[:, 0]), np.interp(s, length, dense[:, 1])]
    tan = np.gradient(pts, axis=0)
    tan = cv2.GaussianBlur(tan, (1, 31), 0, sigmaY=8, borderType=cv2.BORDER_REPLICATE)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    return pts.astype(np.float32), tan.astype(np.float32), s.astype(np.float32)


def bend(necklace, mask, size):
    """Map every pixel near the neck curve back to the matching spot on the necklace."""
    portrait_box = CFG["neck_box"]
    side = portrait_box[2] - portrait_box[0]
    dst, dst_t, dst_s = smooth_curve(np.array(CFG["neck_curve"]) * side / CFG["neck_curve_size"])
    src, src_t, src_s = smooth_curve(np.array(CFG["necklace_curve"]) * necklace.shape[1] / CFG["necklace_curve_size"], 4.0)
    along = dst_s[-1] / src_s[-1]          # length ratio
    scale = along * CFG["size"]            # thickness ratio
    if CFG.get("pixel_scale"):
        # Keep true proportions: the lowest points meet, and spare length goes behind the neck.
        scale = CFG["pixel_scale"] * CFG["size"]

    # Shrink the necklace first so fine detail is averaged, not skipped.
    pre = min(1.0, scale * 1.6)
    necklace = cv2.resize(necklace, None, fx=pre, fy=pre, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (necklace.shape[1], necklace.shape[0]), interpolation=cv2.INTER_AREA)

    band = np.zeros((side, side), np.uint8)
    rows, cols = np.nonzero(mask)
    # The farthest necklace pixel from its curve sets how wide a band to fill.
    sample = np.c_[cols, rows][::97].astype(np.float32) / pre
    far = max(np.sqrt(((sample[i:i + 2000, None] - src[None]) ** 2).sum(-1).min(1)).max()
              for i in range(0, len(sample), 2000))
    cv2.polylines(band, [dst.astype(np.int32)], False, 255, int(2 * far * scale) + 40)
    ys, xs = np.nonzero(band)
    pix = np.c_[xs, ys].astype(np.float32)
    idx = np.empty(len(pix), np.int64)
    for i in range(0, len(pix), 4000):
        d2 = ((pix[i:i + 4000, None, :] - dst[None]) ** 2).sum(-1)
        idx[i:i + 4000] = d2.argmin(1)

    rel = pix - dst[idx]
    tan = dst_t[idx]
    s = dst_s[idx] + (rel * tan).sum(1)
    d = rel[:, 1] * tan[:, 0] - rel[:, 0] * tan[:, 1]

    at = s / along
    if CFG.get("pixel_scale"):
        at = src_s[src[:, 1].argmax()] + (s - dst_s[dst[:, 1].argmax()]) / scale
    base = np.c_[np.interp(at, src_s, src[:, 0]), np.interp(at, src_s, src[:, 1])]
    t = np.c_[np.interp(at, src_s, src_t[:, 0]), np.interp(at, src_s, src_t[:, 1])]
    base += t * (at - np.clip(at, 0, src_s[-1]))[:, None]   # clasps sit past the ends
    normal = np.c_[-t[:, 1], t[:, 0]]
    # Optionally make the sides narrower, as they are seen edge-on while wrapping the neck.
    ends = np.clip(1 - np.minimum(s / dst_s[-1], 1 - s / dst_s[-1]) / 0.35, 0, 1)
    width = 1 - CFG.get("side_narrow", 0) * ends
    where = (base + normal * (d / (scale * width))[:, None]) * pre

    map_x = np.full((side, side), -1, np.float32)
    map_y = map_x.copy()
    map_x[ys, xs], map_y[ys, xs] = where[:, 0], where[:, 1]
    colour = cv2.remap(necklace, map_x, map_y, cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    alpha = cv2.remap(mask, map_x, map_y, cv2.INTER_LINEAR, borderValue=0).astype(np.float32) / 255

    # Fade the ends so they tuck behind the neck.
    u = np.zeros((side, side), np.float32)
    u[ys, xs] = s / dst_s[-1]
    fade = CFG["end_fade"]
    if fade:
        alpha *= np.clip((np.minimum(u, 1 - u) + fade) / (2 * fade), 0, 1)
    # Optionally darken the sides as they turn away from the viewer, around the neck.
    turn = np.clip(1 - np.minimum(u, 1 - u) / 0.3, 0, 1)
    colour = (colour * (1 - CFG.get("end_shade", 0) * turn[..., None])).astype(np.uint8)
    return colour, alpha, along


def gold_pixels(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 1] > 140) & (hsv[:, :, 0] > 8) & (hsv[:, :, 0] < 30) & (hsv[:, :, 2] > 50)


def main():
    portrait, necklace = read("portrait"), read("necklace")
    x0, y0, x1, y1 = CFG["neck_box"]
    neck = portrait[y0:y1, x0:x1].copy()
    side = neck.shape[0]

    mask = cut_out(necklace)
    cv2.imwrite(str(WORK / "necklace-mask.png"), mask)
    cv2.imwrite(str(WORK / "cutout.png"), np.dstack([necklace, mask]))
    pendant = None
    if CFG.get("pendant"):
        # A pendant is solid: take it off the chain now and hang it upright later.
        unit = necklace.shape[1] / CFG["necklace_curve_size"]
        shape = CFG["pendant"]          # a box [x0, y0, x1, y1] or a list of outline points
        if len(shape) == 4 and not isinstance(shape[0], list):
            x0, y0, x1, y1 = shape
            shape = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        area = np.zeros_like(mask)
        cv2.fillPoly(area, [(np.array(shape) * unit).astype(np.int32)], 255)
        pendant = mask & area
        mask = mask & ~area
    colour, alpha, along = bend(necklace, mask, CFG["size"])
    if pendant is not None:
        src = smooth_curve(np.array(CFG["necklace_curve"]) * unit)[0]
        dst = smooth_curve(np.array(CFG["neck_curve"]) * side / CFG["neck_curve_size"])[0]
        scale = (CFG.get("pixel_scale") or along) * CFG["size"]
        low_src, low_dst = src[src[:, 1].argmax()], dst[dst[:, 1].argmax()]
        shrink = min(1.0, scale * 1.6)
        small = cv2.resize(necklace, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(pendant, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        k = scale / shrink
        move = np.float32([[k, 0, low_dst[0] - low_src[0] * scale], [0, k, low_dst[1] - low_src[1] * scale]])
        solid = cv2.warpAffine(small, move, (side, side), flags=cv2.INTER_LINEAR)
        a = cv2.warpAffine(small_mask, move, (side, side)).astype(np.float32) / 255
        colour = (colour * (1 - a[..., None]) + solid * a[..., None]).astype(np.uint8)
        alpha = a + alpha * (1 - a)

    # Match brightness and warmth to the gold in the guide image (R3).
    strength = CFG["match_guide_colour"]
    if strength and CFG.get("guide") and gold_pixels(read("guide")).any():
        guide = read("guide")
        target = cv2.cvtColor(guide, cv2.COLOR_BGR2LAB)[gold_pixels(guide)].astype(np.float32)
        lab = cv2.cvtColor(colour, cv2.COLOR_BGR2LAB).astype(np.float32)
        inside = alpha > 0.5
        lab[inside] += (target.mean(0) - lab[inside].mean(0)) * strength
        colour = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Follow the light already falling on the skin.
    luma = cv2.cvtColor(neck, cv2.COLOR_BGR2GRAY).astype(np.float32)
    soft = cv2.GaussianBlur(luma, (0, 0), 45)
    if not (alpha > 0.5).any():
        raise SystemExit("The necklace landed outside the picture. Check both curves.")
    light = np.clip(soft / soft[alpha > 0.5].mean(), 0.85, 1.12)
    colour = np.clip(colour.astype(np.float32) * light[..., None], 0, 255)

    # Optionally match the softness and grain of the portrait.
    if CFG.get("soften"):
        colour = cv2.GaussianBlur(colour, (0, 0), CFG["soften"])
    if CFG.get("grain"):
        noise = np.random.default_rng(0).normal(0, CFG["grain"], alpha.shape)
        colour = np.clip(colour + noise[..., None], 0, 255)

    # Hair (dark pixels high in the crop) stays in front of the necklace.
    hair = ((luma < CFG["hair_darkness"]) & (np.arange(side)[:, None] < CFG.get("hair_limit", side * 0.36))).astype(np.float32)
    hair = cv2.GaussianBlur(cv2.dilate(hair, np.ones((3, 3))), (0, 0), 1.5)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6) * (1 - hair)

    # Areas listed in settings (beyond the neck edge) are in front of the necklace.
    front = np.zeros((side, side), np.float32)
    for polygon in CFG.get("hidden_areas", []):
        cv2.fillPoly(front, [np.array(polygon, np.int32)], 1.0)
    hair = np.maximum(hair, cv2.GaussianBlur(front, (0, 0), 6))
    alpha *= 1 - cv2.GaussianBlur(front, (0, 0), 6)

    # A tight contact shadow plus a wider soft one, both falling slightly downwards.
    def shifted(dy, sigma):
        moved = cv2.warpAffine(alpha, np.float32([[1, 0, 0], [0, 1, dy]]), (side, side))
        return cv2.GaussianBlur(moved, (0, 0), sigma)

    shade = np.clip(shifted(4, 3) * 0.8 + shifted(14, 12) * 0.6, 0, 1) * CFG["shadow"] * (1 - hair)
    skin = neck.astype(np.float32) * (1 - shade[..., None] * np.float32([1.0, 0.95, 0.85]))
    result = skin * (1 - alpha[..., None]) + colour * alpha[..., None]
    result = np.clip(result, 0, 255).astype(np.uint8)

    full = portrait.copy()
    full[y0:y1, x0:x1] = result
    cv2.imwrite(str(OUT / "closeup.png"), result)
    cv2.imwrite(str(OUT / "full-portrait.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved to {OUT}  (necklace scale {along:.3f})")


if __name__ == "__main__":
    main()
