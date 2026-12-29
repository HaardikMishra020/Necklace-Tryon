"""One sheet per person and necklace: 1a, the two 1b and two option 3 results, and the old fixed-box result."""
import glob
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "composite" / "output" / "option-test"
S = 600


def crop_of(person, pasted):
    """The crop area of a pasted full photo."""
    full = cv2.imread(str(ROOT / "next-try" / "stage1" / f"{person}-full.jpg"))
    crop = cv2.imread(str(ROOT / "next-try" / "stage1" / f"{person}-crop.jpg"))
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(full, crop, cv2.TM_CCOEFF_NORMED))
    return cv2.imread(str(pasted))[y:y + crop.shape[0], x:x + crop.shape[1]]


def tile(image, text):
    v = cv2.resize(image, (S, S), interpolation=cv2.INTER_AREA) if image is not None else np.full((S, S, 3), 235, np.uint8)
    cv2.putText(v, text, (10, 28), 0, 0.75, (0, 0, 0), 4)
    cv2.putText(v, text, (10, 28), 0, 0.75, (255, 255, 255), 2)
    return v


def main():
    groups = sorted({"_".join(Path(f).stem.split("_")[:4]) for f in glob.glob(str(OUT / "klein" / "pasted" / "*.png"))
                     if not f.endswith("-mask.png")})
    for group in groups:
        test, person, kind, worn = group.split("_")
        base = sorted(glob.glob(str(ROOT / "composite" / "output" / "stage1" / f"*{person}*{kind}*1*.*")))
        base = [f for f in base if "mask" not in f]
        tiles = [tile(cv2.imread(str(OUT / f"{group}_1a.png")), f"{person} 1a (no AI)")]
        for option in ("1b", "3"):
            for seed in (1, 2):
                f = OUT / "klein" / "pasted" / f"{group}_{option}_seed{seed}.png"
                tiles.append(tile(crop_of(person, f) if f.exists() else None, f"{option} seed {seed}"))
        tiles.append(tile(crop_of(person, base[0]) if base else None, "old fixed box"))
        gap = np.full((S, 6, 3), 255, np.uint8)
        rows = [np.hstack([x for t in tiles[i:i + 3] for x in (t, gap)][:-1]) for i in (0, 3)]
        order = [np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]]), np.hstack([tiles[5], gap, tiles[3], gap, tiles[4]])]
        cv2.imwrite(str(OUT / "klein" / f"compare-{person}-{kind}-{worn}.jpg"),
                    np.vstack([order[0], np.full((6, order[0].shape[1], 3), 255, np.uint8), order[1]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(group, "baseline:", Path(base[0]).name if base else "none")


if __name__ == "__main__":
    main()
