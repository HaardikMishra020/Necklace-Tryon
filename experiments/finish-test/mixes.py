"""Product photo | no relighting | own colour | 25% tint | 50% tint | PCT-Net as it is. All with our shadow."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, "tryon")
import prepare_necklace as pn
E, C = Path("experiments/finish-test"), Path("experiments/cutout-test"); f32 = np.float32
lab = lambda x: cv2.cvtColor(x.astype(f32) / 255, cv2.COLOR_BGR2LAB)
bgr = lambda x: np.clip(cv2.cvtColor(x, cv2.COLOR_LAB2BGR) * 255, 0, 255)
rows = []
def tell(n, t, v):
    print(f"{n:13s}{t:16s} light {v[:,0].mean():5.1f}  red-green {v[:,1].mean():5.1f}  yellow-blue {v[:,2].mean():5.1f}")
for n in ("collar", "pendant-wood", "pearls-white"):
    photo, _ = pn.read(C / "inputs" / f"{n}.jpg"); cut = cv2.resize(cv2.imread(str(C / "kaggle/hr" / f"{n}.png"), 0), photo.shape[1::-1])
    tell(n, "product photo", lab(photo)[cut > 235])
    raw, L, b = (cv2.imread(str(E / p)) for p in (f"placed/{n}/result.png", f"kaggle/{n}/light.png", f"b/{n}-light.png"))
    m = cv2.imread(str(E / f"placed/{n}/mask.png"), 0).astype(f32) / 255; sh = ((b.astype(f32) + 1) / (L.astype(f32) + 1)).clip(0, 1)
    R, P = lab(raw), lab(L); out = []
    for t, k in (("no relighting", None), ("own colour", 0), ("25% tint", .25), ("50% tint", .5), ("PCT as is", 1)):
        x = raw.astype(f32) if k is None else np.where(m[..., None] > 0, bgr(np.dstack([P[..., 0], R[..., 1:] * (1 - k) + P[..., 1:] * k])), L)
        x = np.clip(x * sh, 0, 255).astype(np.uint8); out.append(x); tell(n, t, lab(x)[m > .9])
        cv2.imwrite(str(E / "b" / f"{n}-{t.replace(' ', '-').replace('%', '')}.png"), x)
    ys, xs = np.nonzero(m > .5); z = raw.shape[0]; q = int(z * .3); cy, cx = int(ys.max() - q * .8), int(np.median(xs[ys > ys.max() - 40]) - q / 2)
    ys, xs = np.nonzero(cut > 128); w = int(np.ptp(xs) * {"collar": .42, "pendant-wood": .4, "pearls-white": .45}[n]); x0 = int(np.median(xs[ys > ys.max() - np.ptp(ys) * .04]) - w / 2); y0 = int(np.clip(ys.max() + w * .12 - w, 0, photo.shape[0] - w))
    x0 = int(np.clip(x0, 0, photo.shape[1] - w))
    tiles = [photo[y0:y0 + w, x0:x0 + w]] + [x[cy:cy + q, cx:cx + q] for x in out]
    rows.append(np.hstack([cv2.resize(t, (330, 330), interpolation=cv2.INTER_AREA if t.shape[0] > 330 else cv2.INTER_CUBIC) for t in tiles]))
head = np.full((34, rows[0].shape[1], 3), 255, np.uint8)
for i, t in enumerate(("product photo", "no relighting", "own colour (right)", "25% tint", "50% tint", "PCT-Net (middle)")):
    cv2.putText(head, t, (i * 330 + 8, 24), 0, .7, (0, 0, 0), 1, cv2.LINE_AA)
cv2.imwrite(str(E / "mixes.jpg"), np.vstack([head] + rows))
