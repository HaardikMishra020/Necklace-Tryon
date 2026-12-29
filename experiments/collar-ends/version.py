"""One photo and necklace through one saved version of the app. python version.py CODE_FOLDER PHOTO NECKLACE OUT [body.npz of the 3D body]"""
import sys, json, shutil, inspect, cv2
from pathlib import Path
code, photo, neck, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]); sys.path.insert(0, str(code)); sys.dont_write_bytecode = True
import read_person as rp, place_necklace as pl, prepare_necklace as pn
shutil.rmtree(out, ignore_errors=True); rp.detect(photo, out / "person"); p = out / "person"
if len(sys.argv) > 5 and (code / "body3d.py").exists():
    import body3d; shutil.copy(sys.argv[5], p / "body.npz"); body3d.add(pn.load(photo), p)
area = p
if hasattr(pl, "room"): area = rp.extend(photo, p, out / "area", pl.room(p, neck) if "necklace_folder" in inspect.signature(pl.room).parameters else pl.room(p, neck))
r = pl.wear(area, neck, out / "result"); q = json.loads((Path(area) / "person.json").read_text()); x, y = q["crop_at"]
print(code.name, "chain ends in the photo:", [q["hide_left"][0] + x, q["hide_left"][1] + y], [q["hide_right"][0] + x, q["hide_right"][1] + y], "px/cm", q["px_per_cm"], "3D" if r.get("on_3d_chest") else "flat", r["width_cm"], r["drop_cm"], flush=True)
full = pn.load(photo)[..., :3].copy(); m = cv2.imread(str(out / "result/result.png")); full[y:y + m.shape[0], x:x + m.shape[1]] = m; cv2.imwrite(str(out / "full.jpg"), full)
