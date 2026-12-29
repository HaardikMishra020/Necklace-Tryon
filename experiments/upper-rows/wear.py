"""App now (left) against the test copy (right). python wear.py SCRATCH OUT.jpg PERSON:NECKLACE..."""
import sys, json, shutil, importlib.util, time
sys.path[:0] = ["tryon", "experiments/corner"]
import cv2, numpy as np
from pathlib import Path
cv2.setNumThreads(1)
import place_necklace as pl, read_person as rp, collar3d as old
from corner import people
spec = importlib.util.spec_from_file_location("collar3d_new", "experiments/upper-rows/collar3d.py"); new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
T = Path(sys.argv[1]); P = people(); rows = []
for job in sys.argv[3:]:
    n, neck = job.split(":"); t = time.time(); N = Path(f"tryon-data/necklaces/{neck}")
    if n == "red":
        src = T / "photo.png"; person = Path("tryon-data/people/70c04ec9aad9"); g = T / "red"; shutil.rmtree(g, ignore_errors=True); shutil.copytree(person, g)
    else:
        src = P[n][0]; d = np.load(f"experiments/sam3d/results/{n}.npz"); body = {k: d["plain_" + k] for k in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "focal")} | {"size": d["size"]}
        g = T / n; shutil.rmtree(g, ignore_errors=True); shutil.copytree(f"experiments/corner/read/{n}", g); q = json.loads((g / "person.json").read_text()); q["photo_width"] = rp.load(src).shape[1]; (g / "person.json").write_text(json.dumps(q)); (g / "body.npz").unlink(missing_ok=True); np.savez(g / "body.npz", **body)
    two = []
    for mod, w in ((old, "app"), (new, "new")):
        made = T / f"{n}-{w}-{neck}/result.png"
        if w == "app" and made.exists(): m = cv2.imread(str(made)); two.append(cv2.resize(m[:m.shape[1]], (560, 560), interpolation=cv2.INTER_AREA)); continue
        pl.collar3d = mod; area = rp.extend(src, g, T / f"{n}-{w}-area", pl.room(g, N)); r = pl.wear(area, N, T / f"{n}-{w}-{neck}"); m = cv2.imread(str(T / f"{n}-{w}-{neck}/result.png"))
        two.append(cv2.resize(m[:m.shape[1]], (560, 560), interpolation=cv2.INTER_AREA)); a = (cv2.imread(str(T / f"{n}-{w}-{neck}/mask.png"), 0) > 128).sum() / json.loads((g / "person.json").read_text())["px_per_cm"] ** 2
        print(job, w, "seen %.1f cm2" % a, r["on_3d_chest"], r["width_cm"], r["drop_cm"], r["warnings"], "%.0fs" % (time.time() - t), flush=True)
    rows.append(np.hstack(two)); cv2.putText(rows[-1], job, (8, 545), 0, .7, (255, 255, 255), 4); cv2.putText(rows[-1], job, (8, 545), 0, .7, (0, 0, 0), 1)
cv2.imwrite(sys.argv[2], np.vstack(rows))
