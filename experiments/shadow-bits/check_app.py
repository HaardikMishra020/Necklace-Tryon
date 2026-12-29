"""The app's own preparation: pendant gets cleaned, the other five stay exactly the same. Also tests the Kaggle cell's saving with stand-ins."""
import sys, json, ast, types
from pathlib import Path
sys.path[:0] = ["tryon"]
import cv2, numpy as np
import pipeline, prepare_necklace as pn
from PIL import Image
S, APP, H = Path("experiments/finish-test/prepared"), Path("tryon-data/necklaces"), Path("experiments/shadow-bits")
import clean_cutout
for n in ("collar", "collar-silver-white", "pearls-white", "silver-blue-pendant", "black-beads-cream"):
    im, a = pn.read(S / n / "cutout.png"); b, said = clean_cutout.clean(im, a); print(n, "unchanged:", bool((a == b).all()), "|", said)
im, a = pn.read(S / "pendant-wood/cutout.png")
for word, col in (("black", 0), ("white", 255)):
    e = im.copy(); e[a < 128] = col; print("background erased to", word, "->", clean_cutout.clean(e, a)[1])
src = Path("tryon/kaggle_cutout_cell.py").read_text(encoding="utf-8"); tree = ast.parse(src)
g = {"Image": Image}; exec(compile(ast.Module([f for f in tree.body if getattr(f, "name", "") == "transparent"], []), "cell", "exec"), g)
photo = Image.open("experiments/cutout-test/inputs/pendant-wood.jpg").convert("RGB"); mask = Image.open("experiments/cutout-test/kaggle/hr/pendant-wood.png").convert("L").resize((2048, 2048))
t = g["transparent"](photo, mask); t.save(H / "as-from-kaggle.png"); x = cv2.imread(str(H / "as-from-kaggle.png"), -1); print("cell output", x.shape, "background colours kept:", bool(x[..., :3][x[..., 3] == 0].std() > 1))
print({k: v for k, v in pn.analyse(H / "as-from-kaggle.png", H / "from-kaggle").items() if k in ("kind", "material", "warnings", "shadow_clean_up")})
if "write" in sys.argv: print(pipeline.prepare(S / "pendant-wood/cutout.png", "pendant-wood"), json.loads((APP / "pendant-wood/necklace.json").read_text())["shadow_clean_up"])
print("same as the tested pendant:", bool((cv2.imread(str(APP / "pendant-wood/product.png"), -1) == cv2.imread(str(H / "prepared/pendant-wood/product.png"), -1)).all()))
