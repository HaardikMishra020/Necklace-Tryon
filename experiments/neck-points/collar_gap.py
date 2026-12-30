"""How far the model's point (where a loose chain rests) lies from the neck corner of the 3D body and from today's rules, per end, in cm: out from the neck and down."""
import hashlib, json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True; sys.path.insert(0, "tryon-test")
import cv2, numpy as np; cv2.setNumThreads(1)
import neck_model, prepare_necklace as pn, read_person as rp
from mediapipe.tasks.python import vision
T = Path("tryon-data"); jobs = [(d.name, next(d.glob("photo.*")), d / "body.npz") for d in sorted((T / "tests/people").iterdir())]
jobs += [(f"new{i}", p, T / "test-photos/new-people-3d" / (hashlib.sha256(p.read_bytes()).hexdigest()[:12] + ".npz")) for i, p in enumerate(sorted(q for q in (T / "test-photos/new-people").iterdir() if q.is_file()))]
rows = []
opt = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
with vision.ImageSegmenter.create_from_options(opt) as seg:
    for name, file, body in jobs:
        im = pn.load(file); im = np.ascontiguousarray(im[..., :3]); face, yaw, eyes = rp.find_face(im); side = 3.46 * eyes; ppc = side / rp.CROP_CM
        m, sure = neck_model.points(im, face); b = np.load(body); w, h = b["size"]
        q = b["pred_vertices"][[3343, 1596]] + b["pred_cam_t"]; c = (q[:, :2] / q[:, 2:] * b["focal"] + (w / 2, h / 2)) * im.shape[1] / w
        try: r, how, _ = rp.rules(seg, im, face, side, ppc); r = np.array(r)
        except SystemExit: r, how = np.full((2, 2), np.nan), ["none"] * 2
        for k in (0, 1):
            d = [((m[k] - z[k]) * ((-1, 1)[k], 1) / ppc).round(1).tolist() for z in (c, r)]
            rows.append([*d[0], *d[1]]); print(name, "LR"[k], "sure %.2f" % sure[k], "| from 3D corner: out %5.1f down %5.1f | from rules: out %5.1f down %5.1f" % (*d[0], *d[1]), how[k], flush=True)
a = np.array(rows, float); print("middle value", np.nanmedian(a, 0), "spread (middle half)", (np.nanpercentile(a, 75, 0) - np.nanpercentile(a, 25, 0)).round(1))
