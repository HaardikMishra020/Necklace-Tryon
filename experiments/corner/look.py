"""Wide view round each neck with hair (red), skin (green) and clothes (blue) outlines, chin (white), app ends (red dots), real ends (yellow)."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
from mediapipe.tasks.python import vision
import read_person as rp
H = Path("experiments/corner"); (H / "wide").mkdir(exist_ok=True)
SRC = {f"p{i}": (f"tryon-data/test-photos/people/p{i}.jpg", f"experiments/neck-ends/app/p{i}") for i in range(1, 6)} | {"p6": ("experiments/body-turn/p6.png", "experiments/neck-ends/app/p6"), "p7": ("experiments/neck-ends/p7.png", "experiments/neck-ends/app/p7")} | {f"w{i}": (f"experiments/worn/photos/w{i}.jpg", f"experiments/worn/read/w{i}") for i in (2, 5, 6, 7, 8, 10)}
REAL = {"w2": [(322, 215), (668, 190)], "w5": [(150, 45), (523, 100)], "w6": [(305, 145), (720, 215)], "w7": [(228, 80), (546, 200)], "w8": [(198, 290), (622, 205)]}
opt = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
tiles = []
with vision.ImageSegmenter.create_from_options(opt) as model:
    for n, (f, g) in SRC.items():
        d = json.loads((Path(g) / "person.json").read_text()); im = rp.load(f)[..., :3].copy(); face, yaw, eyes = rp.find_face(im); side = 3.46 * eyes; ppc = side / 22
        crop, x, y, s = rp.cut(im, face[152, 0], face[152, 1] - .25 * side, side); lay = rp.segment(model, crop); k = 600 / s
        real = [((np.multiply(q, d["crop_px"] / 800) + d["crop_at"] - (x, y))).tolist() for q in REAL.get(n, [])]; now = [(np.add(d[q], d["crop_at"]) - (x, y)).tolist() for q in ("hide_left", "hide_right")]; chin = (face[152, :2] - (x, y)).tolist()
        np.savez_compressed(H / "wide" / f"{n}.npz", **{a: (np.clip(b, 0, 1) * 255).astype(np.uint8) for a, b in lay.items()}); cv2.imwrite(str(H / "wide" / f"{n}.png"), crop)
        (H / "wide" / f"{n}.json").write_text(json.dumps({"ppc": ppc, "chin": chin, "real": real, "now": now, "yaw": yaw, "at": [x, y]}))
        v = cv2.resize(crop, (600, 600), interpolation=cv2.INTER_AREA)
        for a, c in (("hair", (0, 0, 255)), ("clothes", (255, 90, 0)), ("skin", (0, 230, 0))): cv2.drawContours(v, cv2.findContours((cv2.resize(lay[a], (600, 600)) > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, c, 2)
        for pts, c in (([chin], (255, 255, 255)), (now, (0, 0, 255)), (real, (0, 255, 255))):
            for q in pts: cv2.circle(v, tuple(int(z * k) for z in q), 9, c, -1); cv2.circle(v, tuple(int(z * k) for z in q), 9, (0, 0, 0), 1)
        cv2.putText(v, n, (10, 585), 0, 1.3, (255, 255, 255), 5); cv2.putText(v, n, (10, 585), 0, 1.3, (0, 0, 0), 2); tiles.append(v)
blank = [np.full_like(tiles[0], 255)]
cv2.imwrite(str(H / "look-w.jpg"), np.vstack([np.hstack(tiles[7:10]), np.hstack(tiles[10:13])])); cv2.imwrite(str(H / "look-p.jpg"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:7] + blank)]))
