"""Ours against any other cut-outs. Usage: score.py [folder of other cut-outs ...]"""
import sys, time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, "tryon")
import prepare_necklace as pn
E = Path("experiments/cutout-test"); others = [Path(p) for p in sys.argv[1:]]
def grade(a, t):
    a, t = a / 255., t / 255.; A, T = a > .5, t > .5
    near = cv2.dilate(T.astype(np.uint8), pn.disc(6)) > 0
    return f"overlap {100 * (A & T).sum() / max((A | T).sum(), 1):5.1f}%  missing {100 * (~A & T).sum() / T.sum():5.1f}%  extra {100 * (A & ~T).sum() / T.sum():6.1f}%  (far away {100 * (A & ~near).sum() / T.sum():5.1f}%)"
for p in sorted((E / "inputs").glob("*")):
    im, given = pn.read(p); out = E / "ours" / f"{p.stem}.png"; t0 = time.time()
    if not out.exists():
        try: a = pn.cut_out(im)
        except pn.Unsure as why: a = np.zeros(im.shape[:2], np.uint8); print(p.stem, "OURS REFUSED:", why)
        cv2.imwrite(str(out), a)
    took = time.time() - t0; t = cv2.imread(str(E / "truth" / f"{p.stem}.png"), 0)
    for who in [E / "ours", *others]:
        a = cv2.imread(str(who / f"{p.stem}.png"), 0)
        if a is None: continue
        a = cv2.resize(a, im.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        print(f"{p.stem:34s} {who.name:10s}", grade(a, t) if t is not None else f"covers {(a > 127).mean():.1%} of the photo", f"{took:.1f}s" if who.name == "ours" else "", flush=True)
