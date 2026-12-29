"""Packs the 17 test photos for Kaggle, at most 2000 px, with a box round each person (from the hair/skin/clothes model already in the app)."""
import json, sys, zipfile
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
from mediapipe.tasks.python import vision
import read_person as rp
H = Path("experiments/sam3d"); O = H / "photos"; O.mkdir(exist_ok=True); boxes, tiles = {}, []
src = {f"p{i}": f"tryon-data/test-photos/people/p{i}.jpg" for i in range(1, 6)} | {"p6": "experiments/body-turn/p6.png", "p7": "experiments/neck-ends/p7.jpg"} | {f"w{i}": f"experiments/worn/photos/w{i}.jpg" for i in range(1, 11)}
opt = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
with vision.ImageSegmenter.create_from_options(opt) as model:
    for n, f in src.items():
        im = rp.load(f)[..., :3]; k = min(1, 2000 / max(im.shape[:2])); im = np.ascontiguousarray(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)) if k < 1 else im
        cv2.imwrite(str(O / f"{n}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95]); lay = rp.segment(model, im); m = ((lay["hair"] + lay["skin"] + lay["clothes"]) > 0.5).astype(np.uint8)
        c, lab, st, _ = cv2.connectedComponentsWithStats(m); x, y, w, h, _ = st[1 + st[1:, 4].argmax()]; boxes[n] = {"box": [int(x), int(y), int(x + w), int(y + h)], "scale": k}
        v = im.copy(); cv2.rectangle(v, (x, y), (x + w, y + h), (0, 0, 255), max(3, im.shape[0] // 150)); s = 260 / v.shape[0]; v = cv2.resize(v, None, fx=s, fy=s)[:, :260]; tiles.append(cv2.copyMakeBorder(v, 0, 0, 0, 264 - v.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)))
(H / "photos" / "boxes.json").write_text(json.dumps(boxes, indent=1))
tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 6); cv2.imwrite(str(H / "boxes.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
with zipfile.ZipFile(H / "body-photos.zip", "w") as z:
    for f in sorted(O.iterdir()): z.write(f, f.name)
print(len(src), "photos", round((H / "body-photos.zip").stat().st_size / 1e6, 1), "MB")
