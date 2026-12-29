import sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "tryon"); import prepare_necklace as pn
E = Path("experiments/cutout-test"); cols = [E / "ours", *map(Path, sys.argv[2:])]; rows = []
for p in sorted((E / "inputs").glob("*")):
    im, _ = pn.read(p); r = [im]
    for c in cols:
        a = cv2.imread(str(c / f"{p.stem}.png"), 0); a = cv2.resize(a, im.shape[1::-1])[..., None] / 255.
        r.append((im * a + np.float32([200, 60, 200]) * (1 - a)).astype(np.uint8))
    r = [cv2.copyMakeBorder(q, 0, 300 - q.shape[0], 0, 300 - q.shape[1], cv2.BORDER_CONSTANT) for q in (cv2.resize(q, None, fx=300 / max(q.shape[:2]), fy=300 / max(q.shape[:2]), interpolation=cv2.INTER_AREA) for q in r)]
    r = np.hstack(r); cv2.putText(r, p.stem, (6, 18), 0, .5, (0, 0, 255), 2); rows.append(r)
if len(rows) % 2: rows.append(np.zeros_like(rows[0]))
h = len(rows) // 2; cv2.imwrite(sys.argv[1], np.hstack([np.vstack(rows[:h]), np.vstack(rows[h:])]))
