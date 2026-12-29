"""The app's own code against the tested experiments: person readings, and chain curves with the 3D chest middle."""
import json, sys
sys.path[:0] = ["tryon", "experiments/sam3d", "experiments/corner"]
import numpy as np
from pathlib import Path
import wear; sys.path.remove("experiments/sam3d")
import body3d, place_necklace as pl, read_person as rp
from corner import people
OUT = Path(sys.argv[1]); new_place = wear.app_place; info = json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text())
for n in sys.argv[2:]:
    f, _ = people()[n]; d = rp.detect(f, OUT / n); e = json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text())
    diff = {k: (d[k], e[k]) for k in ("crop_px", "crop_at", "hide_left", "hide_right", "body_turn_deg", "px_per_cm") if d[k] != e[k]}; say = ""
    if Path(f"experiments/sam3d/results/{n}.npz").exists() and n not in ("p1", "w10"):
        z = np.load(f"experiments/sam3d/results/{n}.npz"); np.savez(OUT / n / "body.npz", focal=z["plain_focal"], size=z["size"], **{k: z["plain_" + k] for k in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d")})
        photo = rp.load(f); body3d.add(photo, OUT / n); d = json.loads((OUT / n / "person.json").read_text()); L = 45 if n[0] == "w" else 38; mine = new_place(info, d, L)[1]
        l, lean = wear.middle(n, photo.shape[1], d["crop_at"]); theirs = wear.place_on(l, lean)(info, {k: v for k, v in d.items() if k not in ("chest_line", "lean_deg")}, L)[1]; say = f"curve differs {np.abs(mine - theirs).max() / d['px_per_cm']:.3f} cm at most"
    print(n, "reading same" if not diff else diff, d["hide_how"], say, flush=True)
