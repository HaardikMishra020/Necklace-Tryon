# Runs inside kaggle_gpu_cell.py instead of loading the model: answers with the real SAM 3D Body results already downloaded, found by comparing photos
import cv2, glob
_known = {}
for _f in glob.glob(os.environ["TRYON_SAM"] + "/photos/*.jpg"):
    _i = cv2.imread(_f); _known[os.path.basename(_f)[:-4]] = (_i.shape, cv2.resize(_i, (32, 32), interpolation=cv2.INTER_AREA).astype(float))
def _body(files, ask):
    im = cv2.imread(files[0]); t = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(float)
    n = min(_known, key=lambda k: abs(_known[k][1] - t).mean()); off = abs(_known[n][1] - t).mean()
    if off > 3 or _known[n][0] != im.shape: raise ValueError(f"stand-in does not know this photo ({n}, {off:.1f}, {im.shape})")
    print("stand-in: this is", n, "box", ask["box"], flush=True); time.sleep(1)
    d = np.load(os.environ["TRYON_SAM"] + f"/results/{n}.npz"); return {**{k: d["plain_" + k] for k in KEEP}, "focal": d["plain_focal"], "size": d["size"]}
TASKS["body"] = _body
about["gpu"] = "Stand-in"
from PIL import Image as _I
_cuts = {os.path.basename(f)[:-4]: cv2.resize(cv2.imread(f), (32, 32), interpolation=cv2.INTER_AREA).astype(float) for f in glob.glob("experiments/cutout-test/inputs/*.jpg")}
def _cutout(files, ask):
    t = cv2.resize(cv2.imread(files[0]), (32, 32), interpolation=cv2.INTER_AREA).astype(float); n = min(_cuts, key=lambda k: abs(_cuts[k] - t).mean()); off = abs(_cuts[n] - t).mean()
    if off > 3: raise ValueError(f"stand-in does not know this necklace ({n}, {off:.1f})")
    print("stand-in: this is", n, flush=True); return {"mask": np.asarray(_I.open(f"experiments/cutout-test/kaggle/hr/{n}.png").convert("L").resize((2048, 2048), _I.BILINEAR))}
TASKS["cutout"] = _cutout
about["tasks"] = [t for t in ("cutout", "body") if t not in os.environ.get("TRYON_LACKS", "").split(",")]
