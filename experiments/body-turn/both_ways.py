"""Error against the marked throat hollows with no turn and with the app's turn (photo read both ways)."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl, read_person as rp
H, T = Path("experiments/body-turn"), Path("tryon-data/test-photos/people")
MARK = {"p2": 370, "p3": 828, "p4": 394, "p5": 834, "p6": 129}                   # crop x of the throat hollow, by eye; only for measuring
K = {"p1": "47e14105cb6d", "p2": "1c1604eec17b", "p3": "786e0e9b74c3", "p4": "e929bef58622", "p5": "055485b4a35e", "p6": "cd31c454e41f"}
info = json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text())
centre = lambda c: float(np.median(c[c[:, 1] > c[:, 1].max() - 1.0][:, 0]))
for n, key in K.items():
    d = json.loads((Path("tryon-data/people") / key / "person.json").read_text()); im = rp.load(H / "p6.png" if n == "p6" else T / f"{n}.jpg"); t, how = rp.body_turn(im); m, _ = rp.body_turn(im[:, ::-1].copy())
    x = [centre(pl.place(info, {**d, "body_turn_deg": v}, 38.0)[1]) for v in (0, t)]
    print(n, f"turn {t:+.1f} (mirrored {m:+.1f}; {how}) |", "no mark" if n not in MARK else "from throat hollow: before %+.1f cm, now %+.1f cm" % tuple((v - MARK[n]) / d["px_per_cm"] for v in x), flush=True)
