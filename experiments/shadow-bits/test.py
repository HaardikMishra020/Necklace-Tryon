"""All photos, plus made-up dark photos with exact outlines. Sheets: before | after | what went (red)."""
import sys, time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, "tryon"); sys.path.insert(0, str(Path(__file__).parent))
import prepare_necklace as pn
from clean import clean
cv2.setNumThreads(1); C, H = Path("experiments/cutout-test"), Path("experiments/shadow-bits"); (H / "cut").mkdir(exist_ok=True)
big, full = [], []
def show(im, a):
    return (im * (a[..., None] / 255.) + np.array([200, 60, 200]) * (1 - a[..., None] / 255.)).astype(np.uint8)
if "made-up" not in sys.argv:
    for p in sorted((C / "inputs").glob("*.jpg")):
        im, _ = pn.read(p); a = cv2.resize(cv2.imread(str(C / "kaggle/hr" / f"{p.stem}.png"), 0), im.shape[1::-1]); t0 = time.time(); b, said = clean(im, a)
        line = f"{p.stem:34s}{said}  ({time.time() - t0:.1f} s)"; f = C / "truth" / f"{p.stem}.png"
        if f.exists():
            T = cv2.imread(str(f), 0) > 128; line += "  overlap %.1f -> %.1f" % tuple(100 * ((x > 128) & T).sum() / ((x > 128) | T).sum() for x in (a, b))
        print(line, flush=True); cv2.imwrite(str(H / "cut" / f"{p.stem}.png"), b)
        if (a != b).any():
            red = show(im, a); red[(a > 128) & (b <= 128)] = (0, 0, 255); ys, xs = np.nonzero(a > 128); w = int(max(np.ptp(xs), np.ptp(ys)) * .3)
            cx, y0 = int(np.median(xs[ys > ys.max() - 40])), max(ys.max() + 20 - w, 0); x0 = int(np.clip(cx - w // 2, 0, im.shape[1] - w))
            big.append(np.hstack([cv2.resize(x[y0:y0 + w, x0:x0 + w], (640, 640), interpolation=cv2.INTER_AREA) for x in (show(im, a), show(im, b), red)]))
    if big: cv2.imwrite(str(H / "real.jpg"), np.vstack(big))
    sys.exit()
print("\nmade-up dark photos (shadow added to the exact outline, as BiRefNet_HR leaves it)")
rng = np.random.default_rng(1)
for n in ("pearls-white", "silver-blue-pendant", "black-beads-cream"):
    im, _ = pn.read(C / "inputs" / f"{n}.jpg"); t = cv2.imread(str(C / "truth" / f"{n}.png"), 0); h, w = t.shape
    for look, col in (("grey", (52, 50, 50)), ("brown wood", (38, 52, 74)), ("dark red", (40, 30, 90))):
        grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2); bg = np.array(col) * (1 + .12 * grain / grain.std())[..., None]
        r = max(h, w) * .004; sh = cv2.GaussianBlur(cv2.warpAffine(t, np.float32([[1, 0, r], [0, 1, 1.5 * r]]), (w, h)).astype(np.float32) / 255, (0, 0), r / 2)
        m = t[..., None] / 255.; dark = np.clip(im * m + bg * (1 - .75 * sh[..., None]) * (1 - m), 0, 255).astype(np.uint8)
        wrong = np.maximum(t, ((sh > .5) * 255).astype(np.uint8)); b, said = clean(dark, wrong); T, W = t > 128, wrong > 128
        print(f"{n:22s}{look:12s}{said:52s} shadow removed {100 * (W & ~T & (b <= 128)).sum() / (W & ~T).sum():5.1f}%  piece lost {100 * (T & (b <= 128)).sum() / T.sum():4.1f}%", flush=True)
