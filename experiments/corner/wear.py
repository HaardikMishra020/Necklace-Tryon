"""App now (left) against new ends (right): the same necklace, the app's own placing and lighting."""
import sys, json, time
sys.path.insert(0, "tryon"); sys.path.insert(0, "experiments/corner")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl, read_person as rp
from corner import people
H = Path("experiments/corner"); neck, length = sys.argv[1], float(sys.argv[2])
for n in sys.argv[3:]:
    f, g = people()[n]; photo = rp.load(f)[..., :3]; t = time.time(); full = []; new = json.loads((H / "read" / n / "person.json").read_text())
    for w, folder in (("app", Path(g)), ("new", H / "read" / n)):
        pl.PAST_CM = 0.9 if w == "app" else 0.3      # ends that sit at the corner need less of a push up
        d = json.loads((folder / "person.json").read_text()); r = pl.wear(folder, f"tryon-data/necklaces/{neck}", H / "worn" / f"{n}-{neck}-{w}", length); m = cv2.imread(str(H / "worn" / f"{n}-{neck}-{w}" / "result.png")); x, y = d["crop_at"]
        big = photo.copy(); big[y:y + m.shape[0], x:x + m.shape[1]] = m[:big.shape[0] - y, :big.shape[1] - x]; s = new["crop_px"]; X, Y = new["crop_at"]; full.append(cv2.resize(big[max(Y, 0):Y + s, max(X, 0):X + s], (520, 520), interpolation=cv2.INTER_AREA if s > 520 else cv2.INTER_CUBIC))
    v = np.hstack(full); cv2.putText(v, n, (8, 505), 0, 1.1, (255, 255, 255), 5); cv2.putText(v, n, (8, 505), 0, 1.1, (0, 0, 0), 2); cv2.imwrite(str(H / f"{n}-{neck}.jpg"), v); print(n, r["warnings"], f"{time.time() - t:.0f}s", flush=True)
