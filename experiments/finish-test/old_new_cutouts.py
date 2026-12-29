"""Old and new cut-outs worn, same lighting. The new ones come from the app's own necklace folder."""
import cv2
import numpy as np
from pathlib import Path
from make_inputs import CASES, E, P, pl
OLD, NEW = Path("tryon-data/necklaces-old-cutouts-2026-12-29"), Path("tryon-data/necklaces")
rows = []
for n, who in CASES.items():
    w = [pl.wear(P / who, f / n, E / t / n)["warnings"] for f, t in ((OLD, "cut-old"), (NEW, "cut-new"))]
    a, b, t = (cv2.imread(str(E / k / n / "result.png")) for k in ("cut-old", "cut-new", "app"))
    print(n, w, "same as tested earlier:", bool((b == t).all()), flush=True)
    m = cv2.imread(str(E / "cut-new" / n / "mask.png"), 0); ys, xs = np.nonzero(m > 128); q = int(m.shape[0] * .36)
    cy, cx = int(np.clip(ys.max() - q * .92, 0, m.shape[0] - q)), int(np.median(xs[ys > ys.max() - 40]) - q / 2)
    rows.append(np.hstack([cv2.resize(i[cy:cy + q, cx:cx + q], (520, 520), interpolation=cv2.INTER_CUBIC) for i in (a, b)]))
gap = np.full((1560, 20, 3), 255, np.uint8)
cv2.imwrite(str(E / "old-new-cutouts.jpg"), np.hstack([np.vstack(rows[:3]), gap, np.vstack(rows[3:])]))
