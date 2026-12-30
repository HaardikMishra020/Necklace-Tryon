"""Before and after, with lightness along the chain. python try.py OLD NEW OUT person=necklace=cm ..."""
import sys, json, subprocess, cv2, numpy as np
from pathlib import Path
old, new, O = sys.argv[1:4]; rows = []
for job in sys.argv[4:]:
    p, n, cm = job.split("="); pair = []
    for code, tag in ((old, "old"), (new, "new")):
        o = Path(O) / tag; __import__('shutil').rmtree(o / 'area', ignore_errors=True); r = subprocess.run([sys.executable, "-B", "experiments/pendant-width/wear.py", code, str(o), p, n, cm], capture_output=True, text=True)
        d = o / f"{p}-{Path(n).name}-{float(cm):.0f}"
        if not (d / "full.jpg").exists(): sys.exit(r.stderr[-1500:])
        area = o / 'area' if (o / 'area/person.json').exists() else o / f'person-{p}'      # no larger area is made when it is not needed
        full, mask, res, q = (cv2.imread(str(d / "full.jpg")), cv2.imread(str(d / "mask.png"), 0) > 150, cv2.imread(str(d / "result.png")), json.loads((area / "person.json").read_text()))
        pair.append(cv2.imread(str(o / f"{p}-{Path(n).name}.jpg")))
        crop, skin = cv2.imread(str(area / "crop.png")), np.load(area / "layers.npz")["skin"] > 150
        L = lambda im: cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]
        ys, xs = np.nonzero(mask); mid = xs[ys > np.percentile(ys, 90)].mean(); u = q["px_per_cm"]; near = cv2.dilate(mask.astype(np.uint8), np.ones((int(.8 * u) | 1,) * 2)) > 0
        for side, s in (("left", np.arange(mask.shape[1]) < mid), ("right", np.arange(mask.shape[1]) >= mid)):
            top = ys[(xs < mid) == (side == "left")].min(); out = []
            for a in range(0, 8, 1):
                b = np.zeros_like(mask); b[int(top + a * u):int(top + (a + 1) * u)] = True; b &= s[None]
                x = b & near & skin & ~mask; y = b & mask
                out.append("%2.0f/%2.0f" % (np.median(L(crop)[x]) if x.sum() > 20 else np.nan, np.median(L(res)[y]) if y.sum() > 10 else np.nan))
            print(p, Path(n).name, tag, side, "skin/necklace lightness, each cm down from the end:", " ".join(out), flush=True)
    rows.append(np.hstack(pair)); cv2.imwrite(str(Path(O) / f"pair-{p}-{Path(n).name}.jpg"), rows[-1])
