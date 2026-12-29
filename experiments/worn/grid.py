"""Working area of each read person at 800 px with a 100 px grid, the app's chain ends in red."""
import cv2, json, numpy as np
from pathlib import Path
H = Path("experiments/worn"); T = []
for n in ("w2", "w5", "w6", "w7", "w8", "w10"):
    d = json.loads((H / "read" / n / "person.json").read_text()); c = cv2.imread(str(H / "read" / n / "crop.png")); k = 800 / d["crop_px"]
    v = cv2.resize(c, (800, 800), interpolation=cv2.INTER_CUBIC)
    for g in range(100, 800, 100):
        for a, b, p in (((g, 0), (g, 800), (g + 2, 12)), ((0, g), (800, g), (2, g - 3))): cv2.line(v, a, b, (255, 255, 0), 1); cv2.putText(v, str(g), p, 0, .45, (0, 255, 255), 1, cv2.LINE_AA)
    for q in ("hide_left", "hide_right"): cv2.circle(v, tuple(int(z * k) for z in d[q]), 7, (0, 0, 255), -1)
    cv2.putText(v, n, (700, 790), 0, 1, (0, 0, 255), 3); T.append(v)
cv2.imwrite(str(H / "grid1.jpg"), np.hstack(T[:2])); cv2.imwrite(str(H / "grid2.jpg"), np.hstack(T[2:4])); cv2.imwrite(str(H / "grid3.jpg"), np.hstack(T[4:]))
