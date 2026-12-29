"""Collar in the app now (left) against the collar laid on the 3D chest (right). python wear.py NECKLACE PEOPLE..."""
import json, shutil, sys, time
sys.path[:0] = ["tryon", "experiments/corner"]
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl, read_person as rp, prepare_necklace as pn
from corner import people
T = Path(sys.argv[1]); neck = sys.argv[2]; P = people(); rows = []
for n in sys.argv[3:]:
    t = time.time()
    if n == "user": f, src, body = None, Path("tryon-data/people/dfe4f10dc8c5"), dict(np.load("tryon-data/people/dfe4f10dc8c5/body.npz")); photo = cv2.imread("tryon-data/results/20261229-184826-dfe4f1-diamond-necklace/full.jpg")
    else: f, src = P[n][0], Path(f"experiments/corner/read/{n}"); photo = rp.load(f)[..., :3]; d = np.load(f"experiments/sam3d/results/{n}.npz"); body = {k: d["plain_" + k] for k in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "focal")} | {"size": d["size"]}
    two = []
    for w in ("app", "new"):
        g = T / f"{n}-{w}"; shutil.rmtree(g, ignore_errors=True); shutil.copytree(src, g); q = json.loads((g / "person.json").read_text()); q["photo_width"] = photo.shape[1] if w == "new" else None; (g / "person.json").write_text(json.dumps(q)); (g / "body.npz").unlink(missing_ok=True); np.savez(g / "body.npz", **body)
        x, y = q["crop_at"]; r = pl.wear(g, f"tryon-data/necklaces/{neck}", g / "out", finish="model"); m = cv2.imread(str(g / "out/result.png")); two.append(cv2.resize(m, (440, 440), interpolation=cv2.INTER_AREA))
    a = pl.on_chest(json.loads(Path(f"tryon-data/necklaces/{neck}/necklace.json").read_text()), q, g, f"tryon-data/necklaces/{neck}"); v = np.hstack(two); cv2.putText(v, n, (8, 425), 0, 1, (255, 255, 255), 5); cv2.putText(v, n, (8, 425), 0, 1, (0, 0, 0), 2); rows.append(v)
    print(n, (a["said"], "surface fit off by %.1f cm" % (a["chest"].miss * 100)) if a else "old placement kept", r["warnings"], "%.0f s" % (time.time() - t), flush=True)
cols = 2 if len(rows) > 1 else 1; rows += [np.full_like(rows[0], 255)] * (-len(rows) % cols); cv2.imwrite(f"experiments/collar3d/{neck}-{sys.argv[3]}.jpg", np.vstack([np.hstack(rows[i:i + cols]) for i in range(0, len(rows), cols)]))
