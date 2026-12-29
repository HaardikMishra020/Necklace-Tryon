"""Where the code hangs a pendant now (red) against the chest's centre line guessed from the body pose (green). For checking by eye."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl
from prepare_necklace import load
K = {"p1": "47e14105cb6d", "p2": "1c1604eec17b", "p3": "786e0e9b74c3", "p4": "e929bef58622", "p5": "055485b4a35e", "new": "cd31c454e41f"}
pose = json.loads(Path("experiments/body-turn/pose.json").read_text()); info = json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text()); tiles = []
FRONT = 7.0                                   # cm from the shoulder axis forward to the throat hollow
for n, key in K.items():
    d = json.loads((Path("tryon-data/people") / key / "person.json").read_text()); im = cv2.imread(f"tryon-data/people/{key}/crop.png"); ppc, at = d["px_per_cm"], np.array(d["crop_at"])
    q = pose[n]; P, W = np.array(q["points"]), np.array(q["world"]); mid = (P[11, :2] + P[12, :2]) / 2 - at; a = np.radians(q["yaw"])
    notch_x = mid[0] + np.sin(a) * FRONT * ppc                                       # turned bodies show the hollow to one side
    L, R = np.array(d["hide_left"], float), np.array(d["hide_right"], float); _, curve, scale = pl.place(info, d, 38.0); low = curve[curve[:, 1].argmax()]
    k = 700 / im.shape[0]; v = cv2.resize(im, None, fx=k, fy=k); z = lambda p: tuple(int(c * k) for c in p)
    cv2.polylines(v, [(curve * k).astype(np.int32)], False, (0, 0, 255), 2); cv2.line(v, z((low[0], 0)), z((low[0], im.shape[0])), (0, 0, 255), 1)
    cv2.line(v, z((notch_x, 0)), z((notch_x, im.shape[0])), (0, 220, 0), 2)
    for p in (L, R): cv2.circle(v, z(p), 6, (0, 255, 255), -1)
    for g in range(0, 700, 100): cv2.putText(v, str(g), (g, 12), 0, .4, (255, 0, 0), 1); cv2.putText(v, str(g), (0, g + 12), 0, .4, (255, 0, 0), 1)
    cv2.putText(v, f"{n} {d['hide_how']}", (30, 690), 0, .5, (255, 0, 0), 1); tiles.append(v)
    print(n, f"pendant now x={low[0] * k:.0f}  neck middle {((L + R) / 2)[0] * k:.0f}  shoulder middle {mid[0] * k:.0f}  pose centre {notch_x * k:.0f}  (700 px = 22 cm)", d["hide_how"])
cv2.imwrite("experiments/body-turn/overlay.jpg", np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
