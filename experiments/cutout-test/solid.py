"""How see-through the inside of each piece is, soft error against exact outlines, and simple combinations."""
import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "tryon"); import prepare_necklace as pn
cv2.setNumThreads(1); E = Path("experiments/cutout-test"); R = {}
names = [p for p in sorted((E / "inputs").glob("*")) if p.stem != "collar-cutout"]
for p in names:
    im, _ = pn.read(p); h, w = im.shape[:2]
    g = lambda c: cv2.resize(cv2.imread(str(E / c / f"{p.stem}.png"), 0), (w, h)).astype(np.float32) / 255
    o, l, r = g("ours"), g("kaggle/lite"), g("kaggle/hr-matting")
    core = cv2.erode((l > .9).astype(np.uint8), pn.disc(2)).astype(np.float32)
    mix = np.maximum(r, cv2.GaussianBlur(core, (0, 0), 1))                    # HR edge, solid inside where lite is sure
    firm = np.clip((r - .15) / .35, 0, 1)                                    # HR only, made firm
    V = {"ours": o, "lite": l, "matting": r, "HR": g("kaggle/hr")}
    (E / "combined").mkdir(exist_ok=True); cv2.imwrite(str(E / "combined" / f"{p.stem}.png"), (mix * 255).astype(np.uint8))
    votes = ((o > .5).astype(int) + (l > .5) + (r > .3)) >= 2
    f = E / "truth" / f"{p.stem}.png"; t = cv2.imread(str(f), 0).astype(np.float32) / 255 if f.exists() else None
    inside = cv2.erode(((t > .5) if t is not None else votes).astype(np.uint8), pn.disc(2)) > 0
    line = f"{p.stem:30s}"
    for k, a in V.items():
        see = (a[inside] < .9).mean() * 100; s = f"{k}: see-through {see:4.1f}%"
        if t is not None:
            A, T = a > .5, t > .5; s += f" overlap {100 * (A & T).sum() / (A | T).sum():5.1f}"; R.setdefault(k, []).append(100 * (A & T).sum() / (A | T).sum())
        R.setdefault(k + " see", []).append(see); line += " | " + s
    print(line)
print({k: round(float(np.mean(v)), 1) for k, v in R.items()})
