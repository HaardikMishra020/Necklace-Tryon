"""Chain ends on the worn photos: the version before today's chain-end rule against the app now. Distances to the traced real ends."""
import json, sys
sys.path.insert(0, "tryon/old-versions/2026-12-29-before-neck-ends")
import numpy as np
from pathlib import Path
import read_person as rp
rp.MODELS = Path("tryon/models").resolve(); H = Path("experiments/worn")
REAL = {"w2": [(322, 215), (668, 190)], "w5": [(150, 45), (523, 100)], "w6": [(305, 145), (720, 215)], "w7": [(228, 80), (546, 200)], "w8": [(198, 290), (622, 205)]}
tot = {"old": [], "new": []}
for n, r in REAL.items():
    f = H / "read-old" / n; rp.detect(H / "photos" / f"{n}.jpg", f); base = json.loads((H / "read" / n / "person.json").read_text()); say = []
    for w, g in (("old", f), ("new", H / "read" / n)):
        d = json.loads((g / "person.json").read_text()); p = d["px_per_cm"]
        e = [float(np.linalg.norm((np.add(d[q], d["crop_at"]) - (0, .9 * p) - np.add(np.multiply(r[i], base["crop_px"] / 800), base["crop_at"])) / p)) for i, q in enumerate(("hide_left", "hide_right"))]
        tot[w] += e; say.append(f"{w} {e[0]:.1f}/{e[1]:.1f} {d['hide_how']} turn {d['body_turn_deg']}")
    print(n, " | ".join(say), flush=True)
print({w: f"average {np.mean(v):.1f} cm, most {max(v):.1f}" for w, v in tot.items()})
