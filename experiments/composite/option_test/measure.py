"""Measure each pasted Klein result the same way as 1a, and make a close-up sheet for checking by eye."""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
from compare import OUT, ROOT, crop_of  # noqa: E402

sys.path.insert(0, str(ROOT / "composite"))
from paste_back import necklace_mask  # noqa: E402


def measure(image, crop):
    core = necklace_mask(image, crop)[0]
    rows, cols = np.nonzero(core)
    cm = crop.shape[0] / 22.0
    return {"width": (cols.max() - cols.min()) / cm, "lowest": rows.max() / cm}, (cols, rows)


def main():
    files = sorted(f for f in glob.glob(str(OUT / "klein" / "pasted" / "*.png")) if not f.endswith("-mask.png"))
    table, closeups = {}, {}
    for f in files:
        test, person, kind, worn, option, seed = Path(f).stem.split("_")
        crop = cv2.imread(str(ROOT / "next-try" / "stage1" / f"{person}-crop.jpg"))
        group = f"{person}_{kind}"
        image = crop_of(person, f)
        made = cv2.imread(str(OUT / f"{test}_{person}_{kind}_{worn}_1a.png"))
        table.setdefault(group, {"1a": measure(made, crop)[0]})
        table[group][f"{option} {seed}"] = measure(image, crop)[0]
        table[group][f"{option} {seed}"]["changed_from_1a"] = float(cv2.absdiff(image, made)[measure(made, crop)[1][::-1]].mean())
        if seed == "seed1":
            cols, rows = measure(image, crop)[1]
            side = crop.shape[0]
            # the front of the necklace: a square around its lowest part
            size = int(side * 0.27)
            low = rows.max()
            cx = int(np.median(cols[rows > low - side * 0.05]))
            cut = lambda im: cv2.resize(im[max(low - size + 15, 0):low + 15, cx - size // 2:cx + size // 2],
                                        (500, 500), interpolation=cv2.INTER_CUBIC)
            tile = cut(image)
            cv2.putText(tile, f"{group} {option}", (10, 30), 0, 0.8, (255, 255, 255), 3)
            cv2.putText(tile, f"{group} {option}", (10, 30), 0, 0.8, (0, 0, 0), 1)
            closeups.setdefault(group, {})[option] = tile
    for group, rows_ in table.items():
        print(group)
        for name, m in rows_.items():
            print("   %-9s width %5.1f  lowest %5.1f %s" % (name, m["width"], m["lowest"],
                  "  pixels differ from 1a by %.0f" % m["changed_from_1a"] if "changed_from_1a" in m else ""))
    (OUT / "klein" / "measure.json").write_text(json.dumps(table, indent=1))
    gap = np.full((500, 8, 3), 255, np.uint8)
    lines = [np.hstack([v["1b"], gap, v["3"]]) for v in closeups.values()]
    cv2.imwrite(str(OUT / "klein" / "closeups.jpg"),
                np.vstack([x for line in lines for x in (line, np.full((8, line.shape[1], 3), 255, np.uint8))]))


if __name__ == "__main__":
    main()
