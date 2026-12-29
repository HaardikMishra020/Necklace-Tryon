"""The chain she really wears (traced by eye, only to measure) against ours: now, without the body turn, and our hanging curve from the real chain's own ends."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl
from prepare_necklace import resample
H, P = Path("experiments/real-necklace"), Path("tryon-data/people/5e6d2507776f"); d = json.loads((P / "person.json").read_text()); im = cv2.imread(str(P / "crop.png")); k = 1000 / im.shape[0]; ppc = d["px_per_cm"] * k
real = np.array([(312, 450), (322, 510), (343, 590), (372, 650), (410, 710), (450, 765), (480, 778), (505, 750), (530, 690), (555, 640), (580, 590), (615, 530), (655, 458)], float)
info = json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text())
mid = lambda c: float(np.median(c[c[:, 1] > c[:, 1].max() - 1.0][:, 0]))
LENGTH = 45.0      # matches the user's result: pl.place puts the chain's bottom at 798 there, as in the picture
edges = {"hide_left": [268 / k, 275 / k], "hide_right": [690 / k, 275 / k]}      # the skin's edge at the same height, marked by eye
curves = {}
def side(c, y):
    n = c[:, 1].argmax(); return float(np.interp(y, c[:n + 1, 1], c[:n + 1, 0])), float(np.interp(-y, -c[n:, 1], c[n:, 0]))
for word, change in (("now", {}), ("no turn", {"body_turn_deg": 0.0}), ("neck edges, turn", edges), ("neck edges, no turn", {**edges, "body_turn_deg": 0.0})):
    c = pl.place(info, {**d, **change}, LENGTH)[1] * k; curves[word] = c
    print(f"{word:20s} pendant {(mid(c) - 480) / ppc:+.1f} cm sideways of the real one;", "chain left/right of the real one, cm:", *(f"y{y} {(side(c, y)[0] - side(real, y)[0]) / ppc:+.1f}/{(side(c, y)[1] - side(real, y)[1]) / ppc:+.1f}" for y in (470, 550, 650)))
length = np.linalg.norm(np.diff(real, axis=0), axis=1).sum(); own = np.asarray(pl.hang(real[0], real[-1], length, 0.8, None))
away = np.array([np.linalg.norm(own - q, axis=1).min() for q in resample(real, 200)]) / ppc
print(f"our hanging curve given the real ends and length: average {away.mean():.2f} cm, most {away.max():.2f} cm away")
v = cv2.resize(im, (1000, 1000), interpolation=cv2.INTER_CUBIC); w = v.copy()
def line(img, c, col): cv2.polylines(img, [np.asarray(c).astype(np.int32)], False, col, 4, cv2.LINE_AA)
line(v, curves["now"], (0, 0, 255)); line(w, curves["neck edges, no turn"], (255, 160, 0))
for img in (v, w): line(img, real, (0, 230, 0))
for q in ("hide_left", "hide_right"): cv2.circle(v, tuple(int(z * k) for z in d[q]), 10, (0, 255, 255), -1); cv2.circle(w, tuple(int(z * k) for z in edges[q]), 10, (0, 255, 255), -1)
cv2.imwrite(str(H / "paths.jpg"), np.hstack([v, w]))
