import sys, cv2, json, time, numpy as np
from pathlib import Path
cv2.setNumThreads(1); sys.path.insert(0, "tryon")
import place_necklace as pl, read_person as rp
T = Path(sys.argv[1]); N = T / "diamond-necklace-02"; P = Path("tryon-data/people/70c04ec9aad9")
full = cv2.imread(str(next(Path("tryon-data/results").glob("20261229-221615*")) / "full.jpg")); before = full.copy()
x, y = json.loads((P / "person.json").read_text())["crop_at"]; c = cv2.imread(str(P / "crop.png")); full[y:y + c.shape[0], x:x + c.shape[1]] = c[..., :3]
photo = T / "photo.png"; cv2.imwrite(str(photo), full)          # the uploaded photo, with the bad necklace taken out again
need = pl.room(P, N); area = rp.extend(photo, P, T / "area", need); r = pl.wear(area, N, T / "out")
print(r, time.process_time())
q = json.loads((Path(area) / "person.json").read_text())["crop_at"]; m = cv2.imread(str(T / "out/result.png")); x, y = q
full[y:y + m.shape[0], x:x + m.shape[1]] = m; cv2.imwrite(str(T / "full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
g = lambda i: cv2.resize(i[1000:2100, 250:1450], (1000, 917), interpolation=cv2.INTER_AREA)
cv2.imwrite("experiments/sideways/before-after.jpg", np.hstack([g(before), g(full)]))
