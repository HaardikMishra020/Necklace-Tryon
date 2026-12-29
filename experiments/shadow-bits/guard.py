"""How careful must the 'background is darker' rule be? Tries looser limits on the pieces it skips now."""
import sys; sys.argv = ["x"]; sys.path[:0] = ["tryon", "experiments/shadow-bits"]
import cv2, numpy as np
import prepare_necklace as pn, clean as c
from pathlib import Path
C = Path("experiments/cutout-test"); cv2.setNumThreads(1)
for n in ("collar", "collar-small-red", "collar-silver-white", "black-beads-cream", "black-beads-cream-on-wood", "silver-blue-pendant", "silver-blue-pendant-on-marble"):
    im, _ = pn.read(C / "inputs" / f"{n}.jpg"); a = cv2.resize(cv2.imread(str(C / "kaggle/hr" / f"{n}.png"), 0), im.shape[1::-1])
    L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]; gap = np.median(L[a > 128]) - np.median(L[a < 5]); c.DARKER = -999
    b, said = c.clean(im, a); f = C / "truth" / f"{n}.png"; T = cv2.imread(str(f), 0) > 128 if f.exists() else None
    print(f"{n:32s}piece lighter by {gap:6.1f} | with no rule: {said}", "" if T is None else f"real piece lost {100 * (T & (a > 128) & (b <= 128)).sum() / T.sum():.1f}%", flush=True)
    if n == "collar":
        show = lambda k: (im * (k[..., None] / 255.) + np.array([200, 60, 200]) * (1 - k[..., None] / 255.)).astype(np.uint8); r = show(a); r[(a > 128) & (b <= 128)] = (0, 0, 255)
        ys, xs = np.nonzero(a > 128); w = int(np.ptp(xs) * .4); x0 = int(np.median(xs[ys > ys.max() - 60]) - w / 2); y0 = min(ys.max() + 20, im.shape[0]) - w
        cv2.imwrite("experiments/shadow-bits/collar-loose.jpg", np.hstack([cv2.resize(k[y0:y0 + w, x0:x0 + w], (700, 700), interpolation=cv2.INTER_AREA) for k in (show(a), show(b), r)]))
