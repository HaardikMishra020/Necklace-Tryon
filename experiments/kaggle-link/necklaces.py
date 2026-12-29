"""Adding necklaces through the stand-in Kaggle, against the six already in the app. Uses its own necklace folder."""
import os, subprocess, sys, time, json
os.environ["TRYON_KAGGLE_TEST"] = "1"; sys.path.insert(0, "tryon")
from pathlib import Path
import cv2, numpy as np, kaggle_link as kl, pipeline as pp
S = Path(sys.argv[1]); kl.SAVED = S / "link2.json"; kl._link = None; REAL = pp.NECKLACES; pp.NECKLACES = S / "necklaces"; pp.NECKLACES.mkdir(exist_ok=True); A = "http://127.0.0.1:8898/k/123/secret/proxy"; root = S / "kroot2"; root.mkdir(exist_ok=True)
P = Path("tryon-data/test-photos/necklaces"); py = [sys.executable, "-B"]
def add(photo, name):
    try: r = pp.prepare(photo, name); return {k: r[k] for k in ("kind", "material", "pendant", "cut_out", "warnings", "seconds")}
    except pp.CannotUse as e: return "refused: " + str(e)
def cell(**more):
    c = subprocess.Popen([*py, "tryon/kaggle_gpu_cell.py"], stdout=subprocess.DEVNULL, env={**os.environ, "TRYON_BRIDGE": str(root / "tryon-bridge"), "TRYON_STAND_IN": "experiments/kaggle-link/stand_in.py", "TRYON_SAM": "experiments/sam3d", **more}); time.sleep(5); return c
print("not connected |", add(P / "collar.jpg", "x"), "| own transparency:", add(P / "collar-cutout.png", "clear"))
srv = subprocess.Popen([*py, "experiments/kaggle-link/fake_server.py", str(root), "8898"]); time.sleep(1); c = cell(TRYON_LACKS="cutout")
try:
    kl.connect(A); print("cell without the step |", add(P / "collar.jpg", "x")); c.kill(); c.wait(); c = cell(); print("status", kl.status())
    for n in ("collar", "collar-silver-white", "pearls-white", "black-beads-cream", "pendant-wood", "silver-blue-pendant"):
        r = add(P / f"{n}.jpg", n); print(n, r)
        if isinstance(r, str): continue
        a, b = (cv2.imread(str(d / n / "product.png"), -1)[..., 3] > 128 for d in (pp.NECKLACES, REAL)); i, j = (json.loads((d / n / "necklace.json").read_text()) for d in (pp.NECKLACES, REAL))
        print("   same outline as in the app: %.2f%%" % (100 * (a & b).sum() / (a | b).sum()) if a.shape == b.shape else f"   other size {a.shape} {b.shape}", "| line apart, px: %.1f" % np.abs(np.array(i["line"]) - j["line"]).max(), "| same kind/material/loop:", all(i[k] == j[k] for k in ("kind", "material", "closed_loop")), i.get("shadow_clean_up"), "/", j.get("shadow_clean_up"))
    print("unknown photo |", add("tryon-data/test-photos/necklaces/collar-small-red.jpg", "x")); print("photo of a person |", add("tryon-data/test-photos/people/p1.jpg", "x"))
    print("left on Kaggle:", os.listdir(root / "tryon-bridge/in"), os.listdir(root / "tryon-bridge/out"), "| on the shelf:", pp.prepared(), "| leftovers:", [p.name for p in pp.NECKLACES.glob(".new*")])
finally: c.kill(); srv.kill(); kl.disconnect()
