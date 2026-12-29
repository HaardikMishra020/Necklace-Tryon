import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "tryon"); import prepare_necklace as pn
E = Path("experiments/cutout-test"); rows = []
for n, x, y, w in (("collar", .5, .62, .2), ("collar", .8, .3, .2), ("pendant-wood", .5, .84, .3), ("pendant-wood", .24, .5, .2), ("pendant-wood", .5, .13, .25), ("collar-small-red", .5, .62, .25), ("pearls-white", .5, .84, .2), ("silver-blue-pendant", .5, .66, .25)):
    im, _ = pn.read(E / "inputs" / f"{n}.jpg"); h, W = im.shape[:2]; s = int(w * W); X = int(np.clip(x * W - s / 2, 0, W - s)); Y = int(np.clip(y * h - s / 2, 0, h - s)); r = [im[Y:Y + s, X:X + s]]
    for c in ("ours", "kaggle/lite", "kaggle/hr"):
        a = cv2.resize(cv2.imread(str(E / c / f"{n}.png"), 0), (W, h))[Y:Y + s, X:X + s, None] / 255.; r.append((r[0] * a + np.float32([200, 60, 200]) * (1 - a)).astype(np.uint8))
    r = np.hstack([cv2.resize(q, (300, 300), interpolation=cv2.INTER_CUBIC) for q in r]); cv2.putText(r, n + ": photo | ours | lite | HR solid", (6, 18), 0, .5, (0, 0, 255), 2); rows.append(r)
cv2.imwrite(str(E / "close-ups-hr.jpg"), np.hstack([np.vstack(rows[:4]), np.vstack(rows[4:])]))
