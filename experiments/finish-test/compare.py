"""PCT-Net's light with our shadow, next to version A. Colours are compared with the piece's own colours (placement only)."""
import json
from pathlib import Path
import cv2
import numpy as np
E = Path("experiments/finish-test"); f32 = np.float32
CASES = {"collar": "47e14105cb6d", "pendant-wood": "1c1604eec17b", "pearls-white": "1c1604eec17b"}
lab = lambda x: cv2.cvtColor(x.astype(f32) / 255, cv2.COLOR_BGR2LAB)
fine = lambda x: x - cv2.GaussianBlur(x, (0, 0), 3)
full, near = [], []
for n, who in CASES.items():
    a, raw = (cv2.imread(str(E / k / n / "result.png")) for k in ("a", "placed")); L = cv2.imread(str(E / "kaggle" / n / "light.png"))
    m = cv2.imread(str(E / "placed" / n / "mask.png"), 0).astype(f32) / 255; crop = cv2.imread(str(Path("tryon-data/people") / who / "crop.png")).astype(f32)
    far = (m < 0.02).astype(f32)[..., None]; b3 = lambda x: cv2.GaussianBlur(x, (0, 0), 2.0)
    k = (a.astype(f32) + 1) / (crop + 1); w = np.maximum(b3(far[..., 0]), 1e-3)[..., None]
    k = np.where(far > 0, k, b3(k * far) / w).clip(0, 1)                 # our shadow, continued under the piece's soft edge
    b = np.clip(L * (k * (1 - m[..., None]) + m[..., None]), 0, 255).astype(np.uint8)
    (E / "b").mkdir(exist_ok=True); cv2.imwrite(str(E / "b" / f"{n}-light.png"), b)
    s = m > 0.9; R, A, B = lab(raw), lab(a), lab(b)
    hue = lambda x: float(np.degrees(np.arctan2(x[s][:, 2].mean(), x[s][:, 1].mean()))); ch = lambda x: float(np.hypot(x[s][:, 1].mean(), x[s][:, 2].mean()))
    for t, x in (("own", R), ("A", A), ("PCT", B)):
        d = np.sqrt(((x[s][:, 1:] - R[s][:, 1:]) ** 2).sum(1)).mean(); c = np.corrcoef(fine(x[..., 0])[s], fine(R[..., 0])[s])[0, 1]
        print(f"{n:13s}{t:4s} light {x[s][:,0].mean():5.1f} spread {x[s][:,0].std():4.1f} hue {hue(x):5.0f} strength {ch(x):4.1f} | colour moved {d:4.1f}, detail match {c:.3f}")
    ys, xs = np.nonzero(m > .5); z = raw.shape[0]; q = int(z * .3); cy, cx = int(ys.max() - q * .8), int(np.median(xs[ys > ys.max() - 40]) - q / 2)
    full.append(np.hstack([cv2.resize(x, (640, 640), interpolation=cv2.INTER_AREA) for x in (a, b)]))
    near.append(np.hstack([cv2.resize(x[cy:cy + q, cx:cx + q], (560, 560), interpolation=cv2.INTER_CUBIC) for x in (raw, a, b)]))
cv2.imwrite(str(E / "light-full.jpg"), np.vstack(full)); cv2.imwrite(str(E / "light-close.jpg"), np.vstack(near))
