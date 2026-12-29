"""The whole reading with the new chain ends, and the finished chain against real necklaces (w) and marked throat hollows (p). App now against new."""
import json, shutil, sys
sys.path.insert(0, "tryon"); sys.path.insert(0, "experiments/corner")
import cv2, numpy as np
from pathlib import Path
from mediapipe.tasks.python import vision
import place_necklace as pl, read_person as rp
from corner import ends, people, view
H = Path("experiments/corner")

def detect(photo, out):
    """read_person.detect with the ends found first, in the wide view; the working area is then centred on them."""
    face, yaw, eyes = rp.find_face(photo); side = 3.46 * eyes; ppc = side / rp.CROP_CM
    opt = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(opt) as model:
        _, at, lay = view(model, photo, face[152], ppc); pts, how = ends(lay, face[152, :2] - at, ppc); pts = np.add(pts, at)
        crop, x, y, size = rp.cut(photo, pts[:, 0].mean(), pts[:, 1].mean() - .275 * side, side); layers = rp.segment(model, crop)
    left, right = pts - (x, y); turn, turn_how = rp.body_turn(photo)
    d = {"reading": 3, "crop_px": size, "crop_at": [x, y], "px_per_cm": round(ppc, 2), "hide_left": [round(v) for v in left], "hide_right": [round(v) for v in right], "hide_how": how, "neck_width_px": round(right[0] - left[0]),
         "narrow_row": round(min(left[1], right[1])), "head_yaw_deg": round(yaw, 1), "body_turn_deg": turn, "body_turn_how": turn_how, "light_from": [round(v, 1) for v in rp.light(photo, face)], "notes": ["photo too small around the neck; crop is tighter than 22 cm"] if size < .99 * side else []}
    out.mkdir(parents=True, exist_ok=True); (out / "person.json").write_text(json.dumps(d, indent=1)); cv2.imwrite(str(out / "crop.png"), crop)
    np.savez_compressed(out / "layers.npz", **{k: (np.clip(v, 0, 1) * 255).astype(np.uint8) for k, v in layers.items()}); return d

if __name__ == "__main__":
    src = Path("experiments/worn/measure.py").read_text(encoding="utf-8"); REAL = {}; exec(src[src.index("REAL = "):src.index("def fitted")], globals()); CM = 800 / 22; exec(src[src.index("def fitted"):src.index("tiles = []")], globals())
    from prepare_necklace import resample
    MARK = {"p2": 370, "p3": 828, "p4": 394, "p5": 834, "p6": 129, "p7": 480 * .888}; KEYS = dict(p1="47e14105cb6d", p2="1c1604eec17b", p3="786e0e9b74c3", p4="e929bef58622", p5="055485b4a35e", p6="cd31c454e41f", p7="5e6d2507776f")
    OLD_X = {"p2": 430, "p3": 1778, "p4": 606, "p5": 268, "p6": 287, "p7": 1431}
    info = json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text()); mid = lambda c: float(np.median(c[c[:, 1] > c[:, 1].max() - 1.0][:, 0])); allgap = {"app": [], "new": []}
    for n, (f, g) in people().items():
        new = detect(rp.load(f)[..., :3].copy(), H / "read" / n); old = json.loads((Path(g) / "person.json").read_text()); say = []
        for w, d in (("app", old), ("new", new)):
            p = d["px_per_cm"]
            if n in MARK:
                x = [(d["crop_at"][0] + mid(pl.place(info, {**d, "body_turn_deg": t}, 38.0)[1]) - OLD_X[n] - MARK[n]) / p for t in (d["body_turn_deg"], 0)]; say.append(f"{w}: pendant {x[0]:+.1f} cm from mark (no turn {x[1]:+.1f})")
            elif n in REAL:
                k = 800 / old["crop_px"]; shift = np.subtract(d["crop_at"], old["crop_at"]); real = np.array(REAL[n], float); low = real[real[:, 1].argmax()]; L, R = ((np.array(d[q]) + shift) * k for q in ("hide_left", "hide_right"))
                e = np.array([.3 * CM, pl.PAST_CM * CM]); turn = 5.5 * CM * np.sin(np.radians(d["body_turn_deg"])); share = 0.0 if n == "w2" else .8; c = shifted(fitted(L - e, R + (e[0], -e[1]), low[1], share), turn); c = c[(c[:, 1] > min(L[1], R[1]) - 1)]
                need = low[0] - fitted(L - e, R + (e[0], -e[1]), low[1], share)[:, 0][fitted(L - e, R + (e[0], -e[1]), low[1], share)[:, 1].argmax()]
                gp = np.mean([np.linalg.norm(resample(real, 150) - q, axis=1).min() for q in resample(c, 400)]) / CM; allgap[w].append(gp); say.append(f"{w}: lowest {(c[c[:, 1].argmax(), 0] - low[0]) / CM:+.1f} cm sideways (move needed {need / CM:+.1f}, made {turn / CM:+.1f}), chain {gp:.2f} cm away")
        print(n, new["hide_how"], "|", " || ".join(say), flush=True)
    print({w: round(float(np.mean(v)), 2) for w, v in allgap.items()}, "cm away on average, w photos")
