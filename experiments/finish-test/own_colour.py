"""PCT-Net's brightness with the piece's own colour. Sheet: A | PCT-Net as it is | PCT-Net brightness, own colour."""
from pathlib import Path
import cv2
import numpy as np
E = Path("experiments/finish-test"); f32 = np.float32; rows = []; wide = []
lab = lambda x: cv2.cvtColor(x.astype(f32) / 255, cv2.COLOR_BGR2LAB); fine = lambda x: x - cv2.GaussianBlur(x, (0, 0), 3)
for n in ("collar", "pendant-wood", "pearls-white"):
    a, raw, L, b = (cv2.imread(str(E / p)) for p in (f"a/{n}/result.png", f"placed/{n}/result.png", f"kaggle/{n}/light.png", f"b/{n}-light.png"))
    m = cv2.imread(str(E / f"placed/{n}/mask.png"), 0).astype(f32) / 255
    R, P = lab(raw), lab(L); mix = np.dstack([P[..., 0], R[..., 1:]])
    c = np.clip(cv2.cvtColor(mix, cv2.COLOR_LAB2BGR) * 255, 0, 255)
    c = np.where(m[..., None] > 0, c, L) * ((b.astype(f32) + 1) / (L.astype(f32) + 1)).clip(0, 1)      # same shadow as b
    c = np.clip(c, 0, 255).astype(np.uint8); cv2.imwrite(str(E / "b" / f"{n}-own-colour.png"), c)
    s = m > .9; C = lab(c); A = lab(a)
    print(n, "colour moved %.1f (A %.1f)" % tuple(np.sqrt(((x[s][:, 1:] - R[s][:, 1:]) ** 2).sum(1)).mean() for x in (C, A)), "detail %.3f (A %.3f)" % tuple(np.corrcoef(fine(x[..., 0])[s], fine(R[..., 0])[s])[0, 1] for x in (C, A)))
    ys, xs = np.nonzero(m > .5); z = raw.shape[0]; q = int(z * .3); cy, cx = int(ys.max() - q * .8), int(np.median(xs[ys > ys.max() - 40]) - q / 2)
    rows.append(np.hstack([cv2.resize(x[cy:cy + q, cx:cx + q], (560, 560), interpolation=cv2.INTER_CUBIC) for x in (a, b, c)]))
    wide.append(np.hstack([cv2.resize(x, (560, 560), interpolation=cv2.INTER_AREA) for x in (a, b, c)]))
cv2.imwrite(str(E / "own-colour-close.jpg"), np.vstack(rows)); cv2.imwrite(str(E / "own-colour-full.jpg"), np.vstack(wide))
