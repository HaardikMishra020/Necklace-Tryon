"""Is the outline above each end the neck itself, or the edge of hair lying over it?"""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "tryon"); sys.dont_write_bytecode = True
tot = []
for d in sorted(Path("tryon-data/people").iterdir()):
    if not (d / "layers.npz").exists(): continue
    P = json.loads((d / "person.json").read_text()); L = np.load(d / "layers.npz"); hair, skin = (L[k].astype(np.float32) / 255 for k in ("hair", "skin")); ppc = P["px_per_cm"]; o = []
    for k, sign in (("hide_left", -1), ("hide_right", 1)):
        x, y = P[k]; n = []
        for r in range(max(int(y - 1.5 * ppc), 0), int(y)):
            row = skin[r] > .5; c = int((P["hide_left"][0] + P["hide_right"][0]) / 2)
            e = c
            while 0 < e < len(row) - 1 and (row[e] or skin[r, max(0, e - 6):e + 7].max() > .5): e += sign
            a, b = sorted((e, e + sign * int(.5 * ppc))); n.append(hair[r, max(a, 0):max(b, 1)].mean() > .5 if b > 0 and a < len(row) else np.nan)
        o.append("%s %s: hair beside the outline above it %3.0f%%" % (k[5:], P.get("hide_how", ["old"] * 2)[sign > 0], 100 * np.nanmean(n) if n else -1))
    print(d.name[:6], "|", " | ".join(o))
