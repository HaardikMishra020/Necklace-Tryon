"""Prepare cut-off pendants with a typed width; show the continued chain. python make.py CODE OUT name=source=cm ..."""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True; cv2.setNumThreads(1)
import prepare_necklace as pn, longer
O = Path(sys.argv[2]); T = []
for a in sys.argv[3:]:
    n, src, cm = a.split("="); info = pn.analyse(src, O / n, float(cm)); print(n, {k: info[k] for k in ("pendant", "pendant_px", "pendant_cm", "band_px", "warnings", "kind")})
    p = cv2.imread(str(O / n / "product.png"), -1); h = cv2.imread(str(O / n / "height.png"), -1).astype(np.float32) / 64
    got = longer.lengthen(p, h, np.array(info["line"], float), info["pendant"], info["band_px"], 0.8 * p.shape[0]); b, _, line, sh, _ = got
    m = b[..., 3:] / 255; v = (b[..., :3] * m + 225 * (1 - m)).astype(np.uint8).copy(); fine = pn.resample(line, 300)
    for q in sh: cv2.circle(v, tuple(int(c) for c in fine[int(q * 299)]), 4, (0, 0, 255), -1)
    T.append(cv2.resize(v, (int(v.shape[1] * 1000 / v.shape[0]), 1000), interpolation=cv2.INTER_AREA))
cv2.imwrite(str(O / "longer.jpg"), np.hstack(T))
