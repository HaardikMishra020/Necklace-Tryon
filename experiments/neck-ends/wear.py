"""Before and after on all seven: finished pictures with the app's own placing and lighting, one at a time."""
import sys, json
sys.path.insert(0, "tryon"); sys.path.insert(0, "experiments/neck-ends")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl
from fix import H, KEYS
old_front = pl.in_front
def in_front(crop, layers, ppc):
    """Jewellery already worn is neither skin nor clothes: a hole that body surrounds on all sides, and that is not hair, counts as body."""
    body = ((layers["skin"] + layers["clothes"]) > 0.5).astype(np.uint8)
    count, spots, stats, _ = cv2.connectedComponentsWithStats(1 - body, connectivity=4); h, w = body.shape; skin = layers["skin"].copy()
    for i in range(1, count):
        x, y, a, b, area = stats[i]; spot = spots == i
        if x > 0 and y > 0 and x + a < w and y + b < h and area < 9 * ppc ** 2 and layers["hair"][spot].mean() < 0.5: skin[spot] = 1.0
    return old_front(crop, {**layers, "skin": skin}, ppc)
def view(folder, m):
    d = json.loads((folder / "person.json").read_text()); return cv2.resize(m[:d["crop_px"]], (560, 560), interpolation=cv2.INTER_AREA if d["crop_px"] > 560 else cv2.INTER_CUBIC)
neck, length = sys.argv[1], float(sys.argv[2])
for n in sys.argv[3:] or KEYS:
    pair = []
    for w in ("old", "new"):
        pl.in_front = old_front if w == "old" else in_front
        out = H / "worn" / f"{n}-{neck}-{w}"; r = pl.wear(H / w / n, f"tryon-data/necklaces/{neck}", out, length); print(n, w, {k: r[k] for k in ("width_cm", "drop_cm", "warnings")}, flush=True)
        pair.append(view(H / w / n, cv2.imread(str(out / "result.png"))))
    print(n, "pictures differ by at most", int(np.abs(pair[0].astype(int) - pair[1]).max())); cv2.imwrite(str(H / f"{n}-{neck}.jpg"), np.hstack(pair))
