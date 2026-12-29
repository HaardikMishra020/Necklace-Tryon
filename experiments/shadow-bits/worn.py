"""All six app necklaces through the clean-up; those that change are worn before and after. Nothing in the app is written."""
import sys
sys.path[:0] = ["tryon", "experiments/shadow-bits", "experiments/finish-test"]
import cv2, numpy as np
from pathlib import Path
import prepare_necklace as pn, place_necklace as pl
from clean import clean
H, S, APP = Path("experiments/shadow-bits"), Path("experiments/finish-test/prepared"), Path("tryon-data/necklaces"); cv2.setNumThreads(1); rows = []
for n in ("collar", "collar-silver-white", "pearls-white", "silver-blue-pendant", "black-beads-cream", "pendant-wood"):
    c = cv2.imread(str(S / n / "cutout.png"), -1); b, said = clean(c[..., :3], c[..., 3])
    print(n, "| changed:", bool((b != c[..., 3]).any()), "|", said, flush=True)
    if (b == c[..., 3]).all(): continue
    d = H / "prepared" / n; d.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(d / "cutout.png"), np.dstack([c[..., :3], b])); i = pn.analyse(d / "cutout.png", d); print(i["kind"], i["material"], i["pendant"], i["warnings"])
    for who in ("1c1604eec17b", "055485b4a35e"):
        P = Path("tryon-data/people") / who; o = [H / f"{k}-{n}-{who[:4]}" for k in ("before", "after")]
        w = [pl.wear(P, f, q)["warnings"] for f, q in ((APP / n, o[0]), (d, o[1]))]; im = [cv2.imread(str(q / "result.png")) for q in o]
        m = cv2.imread(str(o[0] / "mask.png"), 0); ys, xs = np.nonzero(m > 128); q = int(m.shape[0] * .27); y0 = min(ys.max() + 15, m.shape[0]) - q; x0 = int(np.median(xs[ys > ys.max() - 30]) - q / 2)
        rows.append(np.hstack([cv2.resize(k[y0:y0 + q, x0:x0 + q], (720, 720), interpolation=cv2.INTER_CUBIC) for k in im])); print(who[:4], w, flush=True)
cv2.imwrite(str(H / "pendant-worn.jpg"), np.vstack(rows))
