"""The app's own code against the approved pictures (new-both) and version A."""
import sys, time
import cv2
import numpy as np
from make_inputs import CASES, E, P, pl
rows = []
for n, who in CASES.items():
    t = time.time(); r = pl.wear(P / who, E / "prepared" / n, E / "app" / n); t = time.time() - t
    pl.wear(P / who, E / "prepared" / n, E / "app-own" / n, finish="own")
    x, ok, own, a = (cv2.imread(str(E / p)).astype(int) for p in (f"app/{n}/result.png", f"new-both/{n}.png", f"app-own/{n}/result.png", f"a/{n}/result.png"))
    m = cv2.imread(str(E / f"app/{n}/mask.png"), 0)
    d, o = np.abs(x - ok).max(2), np.abs(own - a).max(2)
    print(f"{n:20s} {t:.1f} s brightness {r['brightness']} | from approved: average {d[m > 230].mean():.2f}, over 20 on {(d > 20).sum()} px | outside {d[m == 0].max()} | old finish: {(o > 3).sum()} px differ from A", flush=True)
    if "pendant" in n:
        ys, xs = np.nonzero(m > 128); q = int(m.shape[0] * .3); cy, cx = int(ys.max() - q * .95), int(np.median(xs[ys > ys.max() - 40]) - q * .4)
        rows.append(np.hstack([cv2.resize(i[cy:cy + q, cx:cx + q].astype(np.uint8), (600, 600), interpolation=cv2.INTER_CUBIC) for i in (a, ok, x)]))
cv2.imwrite(str(E / "bead.png"), np.vstack(rows))
