"""Both fixes, tried outside the app: chain ends on the skin's edge (not on shirt or hair), and no body turn when its two readings disagree.

    tryon/.venv/Scripts/python experiments/neck-ends/fix.py        reads all seven people with the app's code and with the fixes, and measures"""
import inspect, json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl, read_person as rp
H, T, R = Path("experiments/neck-ends"), Path("tryon-data/test-photos/people"), Path("tryon-data/people")
KEYS = {"p1": "47e14105cb6d", "p2": "1c1604eec17b", "p3": "786e0e9b74c3", "p4": "e929bef58622", "p5": "055485b4a35e", "p6": "cd31c454e41f", "p7": "5e6d2507776f"}
MARK = {"p2": 370, "p3": 828, "p4": 394, "p5": 834, "p6": 129, "p7": 480 * .888}      # crop x of the throat hollow (p7: of her real pendant), by eye; only to measure
UNSTEADY = 20.0

def skin_only(layers, ppc):
    """The skin with straps, chains and thin locks filled in, but only where skin shows on both sides of them."""
    skin = layers["skin"] > 0.5
    out = skin.copy()
    for y in range(skin.shape[0]):
        edge = np.flatnonzero(np.diff(np.r_[0, skin[y], 0]))
        for a, b in zip(edge[1::2], edge[2::2]):
            if b - a < 1.6 * ppc: out[y, a:b] = True
    return out.astype(np.float32)

old_points = rp.neck_points
def neck_points(layers, chin, ppc):
    """The app's own search; only where clothes reach up to the neck, the end moves to the skin's edge there."""
    skin = skin_only(layers, ppc)
    points, how, narrow = old_points(layers, chin, ppc)
    # rim of the neck, row by row from the chin down, and whether clothes start right beside it
    side, reach, rims = skin.shape[0], int(.5 * ppc), []
    x = float(chin[0])
    for y in range(int(np.clip(chin[1] + 0.2 * ppc, 0, side - 2)), int(min(side, chin[1] + 7 * ppc)), 2):
        edge = np.flatnonzero(np.diff(np.r_[0, skin[y], 0])); runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a > 3 * ppc]
        if not runs: continue
        a, b = min(runs, key=lambda r: 0 if r[0] <= x < r[1] else min(abs(r[0] - x), abs(r[1] - x))); x = (a + b) / 2
        beside = [layers["clothes"][y, max(a - reach, 0):a], layers["clothes"][y, b:b + reach]]
        rims.append((y, a, b, *(z.size > 0 and z.mean() > 0.6 for z in beside)))
    rims = np.array(rims, float)
    # a neckline that reaches up the neck rests where the neck meets the shoulder; the chain goes under it there
    first = [np.flatnonzero(rims[:, k] > 0) for k in (3, 4)]
    first = [c[0] if len(c) and rims[c[0], 0] < points[n][1] + ppc else None for n, c in enumerate(first)]
    rows = [c for c in first if c is not None]
    for n in (0, 1):
        if first[n] is not None or rows and how[n] != "seen":      # hair may hide where the clothes start on one side: then level with the other
            points[n], how[n] = [float(rims[min(rows), n + 1]), float(rims[min(rows), 0])], "where the clothes meet the neck"
    return points, how, narrow

def photo(n):
    if n == "p6": return Path("experiments/body-turn/p6.png")
    if n != "p7": return T / f"{n}.jpg"
    f = H / "p7.png"
    if not f.exists():
        full = cv2.imread("tryon-data/results/20261229-171154-5e6d25-pendant-wood/full.jpg"); d = json.loads((R / KEYS[n] / "person.json").read_text()); c = cv2.imread(str(R / KEYS[n] / "crop.png")); x, y = d["crop_at"]
        full[y:y + c.shape[0], x:x + c.shape[1]] = c; cv2.imwrite(str(f), full, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return f

if __name__ == "__main__":
    info = json.loads(Path("tryon-data/necklaces/pendant-wood/necklace.json").read_text())
    centre = lambda c: float(np.median(c[c[:, 1] > c[:, 1].max() - 1.0][:, 0]))
    for n in sys.argv[1:] or KEYS:
        rows = {}
        for word in ("old", "new"):
            if word == "old" and (H / "old" / n / "person.json").exists():        # the app's own reading does not change
                d = rows[word] = json.loads((H / "old" / n / "person.json").read_text()); continue
            rp.neck_points, rp.UNSTEADY = (old_points, 25.0) if word == "old" else (neck_points, UNSTEADY)
            d = rows[word] = rp.detect(photo(n), H / word / n); ppc, x0 = d["px_per_cm"], d["crop_at"][0]
            say = "no mark"
            if n in MARK:
                m = MARK[n] + json.loads((R / KEYS[n] / "person.json").read_text())["crop_at"][0]
                say = "pendant %+.1f cm from the mark (without any turn %+.1f)" % tuple((x0 + centre(pl.place(info, {**d, "body_turn_deg": t}, 38.0)[1]) - m) / ppc for t in (d["body_turn_deg"], 0))
            wide = (np.subtract(d["hide_right"], d["hide_left"]) / ppc)[0]
            print(f"{n} {word}: ends {wide:.1f} cm apart, neck {d['neck_width_px'] / ppc:.1f} cm, {d['hide_how']}, turn {d['body_turn_deg']:+.1f} ({d['body_turn_how']}); {say}", flush=True)
        a, b = (cv2.imread(str(H / w / n / "crop.png")) for w in ("old", "new")); shift = np.subtract(rows["new"]["crop_at"], rows["old"]["crop_at"]); v = b.copy(); s = b.shape[0] / 700
        for w, col, off in (("old", (0, 0, 255), -shift), ("new", (0, 220, 0), 0 * shift)):
            for q in ("hide_left", "hide_right"): cv2.circle(v, tuple(int(z) for z in np.add(rows[w][q], off)), int(10 * s), col, -1)
        cv2.imwrite(str(H / f"{n}-ends.jpg"), cv2.resize(v, (700, 700), interpolation=cv2.INTER_AREA))
    tiles = [cv2.imread(str(H / f"{n}-ends.jpg")) for n in KEYS]
    if all(t is not None for t in tiles): cv2.imwrite(str(H / "ends.jpg"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:] + [np.full_like(tiles[0], 255)])])[::2, ::2])
