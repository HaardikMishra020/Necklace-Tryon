"""The finish the user chose: PCT-Net's light and dark, the piece's own colour with 25% of PCT-Net's warmth, never darker than the piece.

    rule.py            finishes every necklace that has kaggle/NAME/light.png; sheet rule.jpg: product photo | A | new finish
"""
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, "tryon")
from make_inputs import CASES, C, E, P
import prepare_necklace as pn
WARMTH, f32 = 0.25, np.float32
BOTH_WAYS = "both" in sys.argv          # also darken a piece that came out too light
lab = lambda x: cv2.cvtColor(x.astype(f32) / 255, cv2.COLOR_BGR2LAB)


def finish(placed, light, mask):
    """All three at the same size; mask 0-1. Returns the picture with the piece refinished and nothing else touched."""
    own, model, solid = lab(placed), lab(light), mask > 0.9
    L, target = np.clip(model[..., 0] / 100, 0, 1), own[..., 0][solid].mean() / 100
    if BOTH_WAYS or L[solid].mean() < target:    # bend the middle tones until the piece is as light as it really is; highlights stay
        low, high = 0.2, 3.0 if BOTH_WAYS else 1.0
        for _ in range(30):
            mid = (low + high) / 2
            low, high = (mid, high) if (L[solid] ** mid).mean() > target else (low, mid)
        L = L ** high
    mixed = np.dstack([L * 100, own[..., 1:] * (1 - WARMTH) + model[..., 1:] * WARMTH]).astype(f32)
    out = np.clip(cv2.cvtColor(mixed, cv2.COLOR_LAB2BGR) * 255, 0, 255)
    w = np.clip((mask[..., None] - 0.05) / 0.9, 0, 1)        # soft edge points are part skin, so they change only in part
    return out * w + placed * (1 - w)


def our_shadow(x, a, crop, mask):
    """Adds the shadow of version A to x. Only the skin part of a soft edge point is darkened, never the piece."""
    far = (mask < 0.02).astype(f32)[..., None]; soft = lambda x: cv2.GaussianBlur(x, (0, 0), 2.0)
    k = (a.astype(f32) + 1) / (crop.astype(f32) + 1)
    k = np.where(far > 0, k, soft(k * far) / np.maximum(soft(far[..., 0]), 1e-3)[..., None]).clip(0, 1)
    return x - crop.astype(f32) * (1 - mask[..., None]) * (1 - k)


if __name__ == "__main__":
    LIGHT, NEW = ([v for v in sys.argv[1:] if v != 'both'][:2] + ["kaggle/{}/light.png", "new"][len([v for v in sys.argv[1:] if v != 'both']):])[:2]      # e.g. laptop/{}.png new-laptop
    rows, wide = [], []
    for n, who in CASES.items():
        if not (E / LIGHT.format(n)).exists():
            print(n, "waits for Kaggle"); continue
        a, raw, light = (cv2.imread(str(E / p)) for p in (f"a/{n}/result.png", f"placed/{n}/result.png", LIGHT.format(n)))
        m = cv2.imread(str(E / f"placed/{n}/mask.png"), 0).astype(f32) / 255
        x = np.clip(our_shadow(finish(raw, light, m), a, cv2.imread(str(P / who / "crop.png")), m), 0, 255).astype(np.uint8)
        (E / NEW).mkdir(exist_ok=True); cv2.imwrite(str(E / NEW / f"{n}.png"), x)
        photo, _ = pn.read(C / "inputs" / f"{n}.jpg"); cut = cv2.resize(cv2.imread(str(C / "kaggle/hr" / f"{n}.png"), 0), photo.shape[1::-1])
        s = m > .9; want = lab(photo)[cut > 235].mean(0)
        off = lambda y: "light %+5.1f colour off %4.1f" % (lab(y)[s][:, 0].mean() - want[0], np.hypot(*(lab(y)[s].mean(0) - want)[1:]))
        print(f"{n:20s} A: {off(a)} | PCT: {off(light)} | new: {off(x)}")
        ys, xs = np.nonzero(m > .5); z = raw.shape[0]; q = int(z * .3); cy, cx = int(ys.max() - q * .8), int(np.median(xs[ys > ys.max() - 40]) - q / 2)
        ys, xs = np.nonzero(cut > 128); w = int(np.ptp(xs) * .43); y0 = int(np.clip(ys.max() + w * .12 - w, 0, photo.shape[0] - w))
        x0 = int(np.clip(np.median(xs[ys > ys.max() - np.ptp(ys) * .04]) - w / 2, 0, photo.shape[1] - w))
        rows.append(np.hstack([cv2.resize(t, (440, 440), interpolation=cv2.INTER_CUBIC) for t in (photo[y0:y0 + w, x0:x0 + w], a[cy:cy + q, cx:cx + q], x[cy:cy + q, cx:cx + q])]))
        wide.append(np.hstack([cv2.resize(t, (560, 560), interpolation=cv2.INTER_AREA) for t in (a, x)]))
    cv2.imwrite(str(E / f"rule-close-{NEW}.jpg"), np.vstack(rows)); cv2.imwrite(str(E / f"rule-full-{NEW}.jpg"), np.vstack(wide))
