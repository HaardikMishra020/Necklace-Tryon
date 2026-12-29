"""App now (left) against new chain ends + the lowest point on the 3D body's chest middle (right). Outside the app."""
import json, sys, time
sys.path.insert(0, "tryon"); sys.path.insert(0, "experiments/corner")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl, read_person as rp
from prepare_necklace import arc
from corner import people
MID = np.load("experiments/sam3d/middle_points.npy"); LEAN = 45.0        # leaning more than this, the pendant hangs free
def middle(n, width, at):
    """The chest's middle line in the working area's pixels, top to bottom, and how far the torso leans."""
    d = np.load(f"experiments/sam3d/results/{n}.npz"); w, h = d["size"]; p = d["plain_pred_vertices"][MID] + d["plain_pred_cam_t"]; k = d["plain_pred_keypoints_3d"]
    p = (p[:, :2] / p[:, 2:] * d["plain_focal"] + (w / 2, h / 2)) * width / w - at; up = (k[67] + k[68] - k[9] - k[10]); return p[np.argsort(p[:, 1])], float(np.degrees(np.arccos(np.clip(-up[1] / np.linalg.norm(up), -1, 1))))
def target(line, lean, y, ppc):
    if lean > LEAN: return float(line[:3, 0].mean())                       # straight down from the throat hollow
    near = np.abs(line[:, 1] - y) < 1.2 * ppc; return float(line[near, 0].mean() if near.any() else np.interp(y, line[:, 1], line[:, 0]))
app_place, app_hang = pl.place, pl.hang
def place_on(line3d, lean):
    def place(info, person, length_cm):
        ppc, want, use = person["px_per_cm"], (length_cm - pl.BEHIND_CM + 2 * pl.PAST_CM) * person["px_per_cm"], 1.0
        for _ in range(12):                                              # the pull to the side must not stretch the chain
            pl.hang = lambda a, b, length, share, bar: app_hang(a, b, length * use, share, bar)
            try: line, c, scale = app_place(info, {**person, "body_turn_deg": 0.0}, length_cm)
            finally: pl.hang = app_hang
            low = c[:, 1].max(); lowest = float(np.median(c[c[:, 1] > low - 1][:, 0])); aside = target(line3d, lean, low, ppc) - lowest; top = (c[0, 1] + c[-1, 1]) / 2
            c = c.copy(); c[:, 0] += aside * np.clip((c[:, 1] - top) / max(low - top, 1), 0, 1); long = arc(c)[-1] / want
            if abs(long - 1) < .002: break
            use /= long
        place.said = f"moved {aside / ppc:+.1f} cm, chain length {long * 100:.1f}% of real"; return line, c, scale
    return place
if __name__ == "__main__":
    O = Path("experiments/sam3d"); neck = sys.argv[1]
    for n in sys.argv[2:]:
        t = time.time(); f, g = people()[n]; photo = rp.load(f)[..., :3]; length = 45 if n[0] == "w" else 38; full = []; new = json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); say = ""
        for w, folder in (("app", Path(g)), ("new", Path(f"experiments/corner/read/{n}"))):
            d = json.loads((folder / "person.json").read_text()); x, y = d["crop_at"]; pl.PAST_CM, pl.place = 0.9, app_place
            if w == "new": pl.PAST_CM = 0.3; l, lean = middle(n, photo.shape[1], (x, y)); pl.place = place_on(l, lean)
            r = pl.wear(folder, f"tryon-data/necklaces/{neck}", O / "worn" / f"{n}-{neck}-{w}", length); m = cv2.imread(str(O / "worn" / f"{n}-{neck}-{w}" / "result.png"))
            big = photo.copy(); big[y:y + m.shape[0], x:x + m.shape[1]] = m[:big.shape[0] - y, :big.shape[1] - x]; s = int(new["crop_px"] * 1.12); X, Y = new["crop_at"]; c = big[max(Y, 0):Y + s, max(X, 0):X + s]; k = 520 / s; c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)[:520, :520]
            full.append(cv2.copyMakeBorder(c, 0, 520 - c.shape[0], 0, 520 - c.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)))
            if w == "new": say = f"{pl.place.said}, leans {lean:.0f}"
        v = np.hstack(full); cv2.putText(v, n, (8, 505), 0, 1.1, (255, 255, 255), 5); cv2.putText(v, n, (8, 505), 0, 1.1, (0, 0, 0), 2); cv2.imwrite(str(O / f"{n}-{neck}.jpg"), v); print(n, say, r["warnings"], f"{time.time() - t:.0f}s", flush=True)
