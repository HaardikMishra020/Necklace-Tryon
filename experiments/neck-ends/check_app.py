"""The app after the change, against the tested version: readings and finished pictures."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import pipeline, place_necklace, read_person
H, T = Path("experiments/neck-ends"), Path("tryon-data/test-photos/people")
for n in sys.argv[2:]:
    photo = H / "p7.png" if n == "p7" else Path("experiments/body-turn/p6.png") if n == "p6" else T / f"{n}.jpg"
    out = H / "app" / n; got = read_person.detect(photo, out); want = json.loads((H / "new" / n / "person.json").read_text())
    differ = {k: (got[k], want[k]) for k in want if got.get(k) != want[k]}; length = 45 if n == "p7" else 38
    place_necklace.wear(out, "tryon-data/necklaces/pendant-wood", out / "worn", length); a, b = cv2.imread(str(out / "worn/result.png")), cv2.imread(str(H / "worn" / f"{n}-pendant-wood-new/result.png"))
    print(n, "readings", differ or "same", "| pictures differ by at most", int(np.abs(a.astype(int) - b).max()) if a.shape == b.shape else (a.shape, b.shape), flush=True)
