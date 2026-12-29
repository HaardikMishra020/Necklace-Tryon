import sys, cv2, json, shutil, numpy as np, time
from pathlib import Path
cv2.setNumThreads(1); sys.path.insert(0, "tryon")
import prepare_necklace as pn
T = Path(sys.argv[1]); T.mkdir(exist_ok=True)
for n in ("pearls-white", "pendant-wood"):
    d = f"tryon-data/necklaces/{n}/"; p = cv2.imread(d + "product.png", -1); old = json.load(open(d + "necklace.json")); i = pn.understand(p[..., :3].copy(), p[..., 3].copy())
    print(n, "line off by", np.abs(np.array(i["line"]) - old["line"]).max(), i["kind"] == old["kind"], i["closed_loop"] == old["closed_loop"], i["pendant"] == old["pendant"], flush=True)
src = T / "collar02.png"; cv2.imwrite(str(src), np.rot90(cv2.imread("tryon-data/necklaces/diamond-necklace-02/product.png", -1), 1))
keep, pn.EVEN = pn.EVEN, 2
try: pn.analyse(src, T / "refuse"); print("NOT refused")
except pn.Unsure as e: print("without mirroring, refused:", e, flush=True)
pn.EVEN = keep; i = pn.analyse(src, T / "diamond-necklace-02")
print("prepared", i["kind"], i["material"], i.get("turned"), i["warnings"], i["shadow_clean_up"])
