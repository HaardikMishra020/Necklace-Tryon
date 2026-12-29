"""Copies the test inputs once to tryon-data/tests, so later changes elsewhere cannot move them. Photos stay off GitHub."""
import json, shutil
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; BOX = ROOT / "tryon-data/tests"
PHOTOS = {**{f"p{i}": ROOT / f"tryon-data/test-photos/people/p{i}.jpg" for i in range(1, 6)}, "p6": ROOT / "experiments/body-turn/p6.png", "p7": ROOT / "experiments/neck-ends/p7.png"}
cases = json.loads((ROOT / "tests/cases.json").read_text())
for p in sorted({c["person"] for c in cases.values()}):
    to = BOX / "people" / p
    if to.exists():
        continue
    to.mkdir(parents=True)
    shutil.copy(PHOTOS[p], to / f"photo{PHOTOS[p].suffix}")
    d = np.load(ROOT / f"experiments/sam3d/results/{p}.npz")
    np.savez_compressed(to / "body.npz", size=d["size"], **{k: d["plain_" + k] for k in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "focal")})
for n in sorted({c["necklace"] for c in cases.values()}):
    if not (BOX / "necklaces" / n).exists():
        shutil.copytree(ROOT / "tryon-data/necklaces" / n, BOX / "necklaces" / n)
print(sum(f.stat().st_size for f in BOX.rglob("*") if f.is_file()) / 1e6, "MB frozen")
