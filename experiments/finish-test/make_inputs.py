"""Version A (our finish) and the placement-only pictures, for all six necklaces with BiRefNet_HR cut-outs."""
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, "tryon")
import place_necklace as pl
import prepare_necklace as pn
E, C, P = Path("experiments/finish-test"), Path("experiments/cutout-test"), Path("tryon-data/people")
CASES = {"collar": "47e14105cb6d", "pendant-wood": "1c1604eec17b", "pearls-white": "1c1604eec17b",
         "collar-silver-white": "786e0e9b74c3", "silver-blue-pendant": "e929bef58622", "black-beads-cream": "e929bef58622"}
if __name__ == "__main__":
    rows = []
    for name, who in CASES.items():
        image, _ = pn.read(C / "inputs" / f"{name}.jpg")
        cut = cv2.resize(cv2.imread(str(C / "kaggle/hr" / f"{name}.png"), 0), image.shape[1::-1])
        piece = E / "prepared" / name; piece.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(piece / "cutout.png"), np.dstack([image, cut]))
        info = pn.analyse(piece / "cutout.png", piece)
        a, b = pl.wear(P / who, piece, E / "a" / name, finish="own"), pl.wear(P / who, piece, E / "placed" / name, finish=None)
        print(name, info["kind"], info["material"], a["warnings"], flush=True)
        pair = [cv2.imread(str(E / k / name / "result.png")) for k in ("a", "placed")]
        rows.append(np.hstack([cv2.resize(x, (420, 420 * x.shape[0] // x.shape[1]), interpolation=cv2.INTER_AREA) for x in pair]))
    cv2.imwrite(str(E / "a-and-placed.jpg"), np.vstack([np.hstack(rows[:3]), np.hstack(rows[3:])]))
