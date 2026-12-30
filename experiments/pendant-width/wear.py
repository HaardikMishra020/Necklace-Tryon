"""python wear.py CODE OUT person necklace_folder cm,cm,..."""
import sys, json, shutil, time, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True; cv2.setNumThreads(1)
import read_person as rp, place_necklace as pl, body3d, prepare_necklace as pn
O, p, N = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]); B = Path("tryon-data/tests/people") / p; ph = next(B.glob("photo.*")); a = O / f"person-{p}"
if not (a / "person.json").exists(): rp.detect(ph, a); shutil.copy(B / "body.npz", a); body3d.add(pn.load(ph), a)
T, info = [], json.loads((N / "necklace.json").read_text())
for cm in (float(v) for v in sys.argv[5].split(",")):
    t = time.time(); area = rp.extend(ph, a, O / "area", pl.room(a, N, cm)); out = O / f"{p}-{N.name}-{cm:.0f}"; r = pl.wear(area, N, out, cm)
    q = json.loads((Path(area) / "person.json").read_text()); u = q["px_per_cm"]
    full = pn.load(ph)[..., :3].copy(); m = cv2.imread(str(out / "result.png")); x, y = q["crop_at"]; full[y:y + m.shape[0], x:x + m.shape[1]] = m; cv2.imwrite(str(out / "full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(p, N.name, cm, "cm: pendant %.2f cm wide," % (r["scale"] * info.get("pendant_px", 0) / u), "%.0f s" % (time.time() - t), r["warnings"], flush=True)
    c = np.array(q["hide_left"]) / 2 + np.array(q["hide_right"]) / 2 + (x, y); h = 9.5 * u; M = np.float32([[350 / h, 0, -(c[0] - h) * 350 / h], [0, 350 / h, -(c[1] - 3.5 * u) * 350 / h]]); T.append(cv2.warpAffine(full, M, (700, 700), flags=cv2.INTER_AREA if h > 350 else cv2.INTER_CUBIC, borderValue=(255, 255, 255)))
cv2.imwrite(str(O / f"{p}-{N.name}.jpg"), np.hstack(T))
