import sys, cv2, json, numpy as np
from pathlib import Path
sys.path.insert(0, "tryon"); import prepare_necklace as pn, place_necklace as pl
E = Path("experiments/cutout-test"); W = Path(sys.argv[1]) / "worn2"; W.mkdir(exist_ok=True); rows = []
PEOPLE = {"p1": "47e14105cb6d", "p2": "1c1604eec17b", "p3": "786e0e9b74c3", "p4": "e929bef58622"}
for n, who in (("silver-blue-pendant", "p4"), ("pearls-white", "p2"), ("pendant-wood", "p2"), ("collar", "p1"), ("black-beads-cream-on-wood", "p4")):
    im, _ = pn.read(E / "inputs" / f"{n}.jpg"); r = []; box = None
    for c in ("ours", "kaggle/lite", "kaggle/hr"):
        a = cv2.resize(cv2.imread(str(E / c / f"{n}.png"), 0), im.shape[1::-1]); k = f"{n}-{Path(c).name}"; src = W / f"{k}.png"; cv2.imwrite(str(src), np.dstack([im, a]))
        try:
            i = pn.analyse(src, W / k); rep = pl.wear(Path("tryon-data/people") / PEOPLE[who], W / k, W / (k + "-on")); print(k, i["kind"], i["pendant"], i["material"], rep["warnings"], flush=True)
        except SystemExit as e: print(k, "REFUSED", e, flush=True); r.append(np.zeros((480, 480, 3), np.uint8)); continue
        q = cv2.imread(str(W / (k + "-on") / "result.png")); m = cv2.imread(str(W / (k + "-on") / "mask.png"), 0); ys, xs = np.nonzero(m > 128)
        s = int(q.shape[1] * .42)
        if box is None: box = (int(np.clip(np.median(xs[ys > ys.max() - 30]) - s / 2, 0, q.shape[1] - s)), int(np.clip(ys.max() + 20 - s, 0, q.shape[0] - s)))
        r.append(cv2.resize(q[box[1]:box[1] + s, box[0]:box[0] + s], (480, 480), interpolation=cv2.INTER_CUBIC))
    r = np.hstack(r); cv2.putText(r, f"{n}: ours | lite | HR solid", (8, 24), 0, .65, (0, 0, 255), 2); rows.append(r)
cv2.imwrite(str(E / "worn-hr.jpg"), np.vstack(rows))
