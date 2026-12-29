"""Stiff collars: before (old ends) against now (new ends)."""
import json, sys
sys.path.insert(0, "tryon"); import cv2, numpy as np
from pathlib import Path
import place_necklace as pl
sys.path.insert(0, "experiments/corner"); from corner import people; import read_person as rp
S = Path(sys.argv[1]); neck = sys.argv[2]; T = []
for n in sys.argv[3:]:
    f, g = people()[n]; ph = rp.load(f); row = []
    for past, folder in ((.9, Path(g)), (.3, S / "same" / n)):
        pl.PAST_CM = past; d = json.loads((folder / "person.json").read_text()); pl.wear(folder, f"tryon-data/necklaces/{neck}", S / "collar", 38); m = cv2.imread(str(S / "collar/result.png")); b = ph.copy(); x, y = d["crop_at"]; b[y:y + m.shape[0], x:x + m.shape[1]] = m[:b.shape[0] - y, :b.shape[1] - x]
        if past == .9: X, Y, s = x, y, d["crop_px"]
        row.append(cv2.resize(b[Y:Y + s, X:X + s], (420, 420), interpolation=cv2.INTER_AREA)); 
    v = np.hstack(row); cv2.putText(v, n, (6, 410), 0, 1, (255, 255, 255), 5); cv2.putText(v, n, (6, 410), 0, 1, (0, 0, 0), 2); T.append(v); print(n, flush=True)
T += [np.full_like(T[0], 255)] * (len(T) % 2); cv2.imwrite(f"experiments/kaggle-link/{neck}.jpg", np.vstack([np.hstack(T[i:i + 2]) for i in range(0, len(T), 2)]))
