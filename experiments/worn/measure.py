"""The app's chain against the real one on every worn photo that could be read. Real chains traced by eye at 800 px; only to measure."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl
from prepare_necklace import resample
H = Path("experiments/worn"); CM = 800 / 22
REAL = {"w2": [(322,215),(315,260),(316,300),(325,345),(345,385),(380,425),(430,460),(480,472),(530,465),(575,440),(615,400),(645,345),(670,300),(687,250),(680,210),(668,190)],
 "w5": [(150,45),(190,102),(240,155),(300,205),(345,255),(385,315),(430,355),(470,385),(500,365),(525,330),(540,245),(540,170),(523,100)],
 "w6": [(305,145),(290,220),(275,300),(271,400),(272,500),(273,600),(285,665),(312,660),(400,585),(500,490),(600,375),(670,280),(720,215)],
 "w7": [(228,80),(250,140),(300,205),(360,265),(415,315),(427,320),(440,312),(500,265),(540,215),(546,200)],
 "w8": [(198,290),(210,325),(250,390),(300,470),(340,560),(375,650),(390,655),(420,635),(450,590),(500,505),(560,410),(610,340),(637,280),(640,255),(622,205)]}
def fitted(a, b, low, share):
    """Our hanging chain between two points, with the length that brings its lowest point to the same height."""
    lo, hi = np.hypot(*(b - a)) * 1.03, 3000.0
    for _ in range(18):
        m = (lo + hi) / 2; c = np.asarray(pl.hang(a, b, m, share, None)); lo, hi = (m, hi) if c[:, 1].max() < low else (lo, m)
    return c
def shifted(c, move):
    c = c.copy(); top = (c[0, 1] + c[-1, 1]) / 2; c[:, 0] += move * np.clip((c[:, 1] - top) / (c[:, 1].max() - top), 0, 1); return c
def gap(c, real): return np.mean([np.linalg.norm(resample(c, 400) - q, axis=1).min() for q in resample(real, 150)]) / CM
tiles = []
for n, pts in REAL.items():
    d = json.loads((H / "read" / n / "person.json").read_text()); k = 800 / d["crop_px"]; real = np.array(pts, float); low = real[real[:, 1].argmax()]; share = 0.0 if n == "w2" else 0.8
    L, R = np.array(d["hide_left"]) * k, np.array(d["hide_right"]) * k; up = np.array([0, pl.PAST_CM * CM]); turn = 5.5 * CM * np.sin(np.radians(d["body_turn_deg"]))
    ours = shifted(fitted(L - up, R - up, low[1], share), turn); ends = fitted(real[0], real[-1], low[1], share); need = low[0] - ends[ends[:, 1].argmax(), 0]
    side = lambda c: (c[c[:, 1].argmax(), 0] - low[0]) / CM
    e = [(L - up - real[0]) / CM, (R - up - real[-1]) / CM]
    print(f"{n}: our ends from the real ones, cm (right+, down+): left {e[0][0]:+.1f},{e[0][1]:+.1f}  right {e[1][0]:+.1f},{e[1][1]:+.1f} | lowest point {side(ours):+.1f} cm sideways, chain {gap(ours, real):.1f} cm away on average | with the real ends: no turn {side(ends):+.1f} cm, app's turn {side(shifted(ends, turn)):+.1f} | sideways move really needed {need / CM:+.1f} cm; body read {d['body_turn_how']}, head {d['head_yaw_deg']} | shape with ends and move right: {gap(shifted(ends, need), real):.2f} cm")
    v = cv2.resize(cv2.imread(str(H / "read" / n / "crop.png")), (800, 800), interpolation=cv2.INTER_CUBIC)
    for c, col in ((ours, (0, 0, 255)), (shifted(ends, need), (255, 160, 0)), (real, (0, 230, 0))): cv2.polylines(v, [c.astype(np.int32)], False, col, 4, cv2.LINE_AA)
    cv2.putText(v, n, (15, 780), 0, 1.4, (255, 255, 255), 6); cv2.putText(v, n, (15, 780), 0, 1.4, (0, 0, 0), 2); tiles.append(cv2.resize(v, (560, 560), interpolation=cv2.INTER_AREA))
cv2.imwrite(str(H / "paths.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:] + [np.full_like(tiles[0], 255)])]))
