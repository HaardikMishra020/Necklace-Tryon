"""New chain-end search, outside the app: the corner between neck and shoulder, each side on its own."""
import sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
import read_person as rp

WIDE_CM, ABOVE_CM = 33.0, 8.0       # the view the ends are looked for in, and how much of it lies above the chin

def view(model, photo, chin, ppc):
    """A wide view round the neck: hair, skin and clothes as in the app, and body = everything that is neither background nor hair (worn jewellery too)."""
    crop, x, y, side = rp.cut(photo, chin[0], chin[1] - ABOVE_CM * ppc, WIDE_CM * ppc); found = model.segment(rp.picture(crop))
    m = [cv2.resize(np.array(found.confidence_masks[i].numpy_view().squeeze(), np.float32), crop.shape[1::-1], interpolation=cv2.INTER_LINEAR) for i in range(6)]
    return crop, (x, y), {"hair": m[1], "skin": m[2] + m[3], "clothes": m[4], "body": 1 - m[0] - m[1]}

def solid_body(layers, ppc):
    """The body with gaps and thin locks of hair filled in."""
    body = (layers["body"] > 0.5).astype(np.uint8); hair = layers["hair"] > 0.5
    count, gaps, st, _ = cv2.connectedComponentsWithStats(1 - body, connectivity=4); h, w = body.shape
    for i in range(1, count):
        x, y, a, b, area = st[i]
        if x > 0 and y > 0 and x + a < w and y + b < h and (hair[gaps == i].mean() < 0.5 or area < ppc ** 2): body[gaps == i] = 1
    # a thin lock that ends on the skin does not end the neck; thick hair and a ponytail do
    r = max(2, int(0.75 * ppc)); disc = lambda a: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a + 1, 2 * a + 1))
    thin = (hair & (cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, disc(r)) == 0)).astype(np.uint8); count, lock, st, _ = cv2.connectedComponentsWithStats(thin)
    for i in range(1, count):
        x, y, a, b, area = st[i]
        if b < 1.5 * ppc: continue
        tip = np.zeros_like(thin); tip[y + b - int(0.5 * ppc):y + b] = lock[y + b - int(0.5 * ppc):y + b] == i; ring = cv2.dilate(tip, disc(max(2, int(0.25 * ppc)))) > tip
        if body[ring].mean() > 0.7: body[lock == i] = 1
    return body > 0

def rows_of(body, chin, ppc):
    """The neck's left and right edge, row by row, from a little above the chin downwards."""
    h = body.shape[0]; got = {}
    def run(y, x):
        edge = np.flatnonzero(np.diff(np.r_[0, body[y].astype(np.int8), 0])); runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a > 2.5 * ppc]
        return min(runs, key=lambda r: 0 if r[0] <= x < r[1] else min(abs(r[0] - x), abs(r[1] - x))) if runs else None
    first = int(np.clip(chin[1] + 0.3 * ppc, 0, h - 1))
    for step, stop in ((1, min(h, int(chin[1] + 8 * ppc))), (-1, max(0, int(chin[1] - 2.5 * ppc)))):
        x = float(chin[0])
        for y in range(first, stop, step):
            r = run(y, x)
            if r is None: continue
            got[y] = r; x = (max(r[0], x - 6 * ppc) + min(r[1], x + 6 * ppc)) / 2
    ys = np.array(sorted(got)); return ys, np.array([got[y] for y in ys], float)

ARMS_CM, TURN, FLAT, LEVEL_CM = (1.5, 2.5), 22.0, 33.0, 0.8      # outline looked at on both sides of a point (longer for soft shoulders); least turn there; how far from upright the shoulder must run; a corner may lie this far above the chin

def corner(ys, xs, sign, chin_y, ppc):
    """Where the outline first turns clearly outwards onto the shoulder. Works on a leaning neck too, because only the turn counts."""
    p = np.c_[cv2.medianBlur((xs * sign).astype(np.float32)[None], 5)[0], ys] / ppc; far = np.flatnonzero(p[:, 0] > p[:, 0].min() + 14); p = p[:far[0]] if len(far) else p
    if len(p) < 9: return None
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; at = np.arange(0, s[-1], 0.1); q = np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]
    lean = lambda d: np.degrees(np.arctan2(d[:, 0], d[:, 1]))           # 0 straight down, 90 straight outwards
    for arm in ARMS_CM:
        n = int(arm * 10)
        if len(q) < 2 * n + 1: return None
        before, after = lean(q[n:-n] - q[:-2 * n]), lean(q[2 * n:] - q[n:-n]); turn = np.where((after >= FLAT) & (q[n:-n, 1] >= chin_y / ppc - LEVEL_CM), after - before, -1.0)
        if turn.max() < TURN: continue
        good = turn >= max(TURN, 0.6 * turn.max()); a = int(np.argmax(good)); b = a + int(np.argmin(np.r_[good[a:], False])); i = a + int(np.argmax(turn[a:b]))      # the first such stretch, at its sharpest point
        return q[n + i, 0] * ppc * sign, q[n + i, 1] * ppc, float(turn[i])
    return None

def ends(layers, chin, ppc):
    body = solid_body(layers, ppc); ys, lr = rows_of(body, chin, ppc)
    if len(ys) < 20: sys.exit("the neck could not be found; use a photo that shows the neck and shoulders")
    found, how = [], []
    for k, sign in ((0, -1), (1, 1)):
        c = corner(ys, lr[:, k], sign, chin[1], ppc); word = "corner"
        if c is None: word = "no corner"
        found.append(c); how.append(word)
    if found == [None, None]:
        sys.exit("the neck could not be found; use a photo that shows the neck and shoulders")
    for k, sign in ((0, -1), (1, 1)):
        if found[k] is None:                    # level with the side that shows, on the neck's edge there
            y = found[1 - k][1]; found[k] = (lr[np.argmin(np.abs(ys - y)), k] + sign * .3 * ppc, y, 0); how[k] += ", level with the other side"
    return [[float(c[0]), float(c[1])] for c in found], how

REAL = {"w2": [(322, 215), (668, 190)], "w5": [(150, 45), (523, 100)], "w6": [(305, 145), (720, 215)], "w7": [(228, 80), (546, 200)], "w8": [(198, 290), (622, 205)]}
def people():
    P = {f"p{i}": (f"tryon-data/test-photos/people/p{i}.jpg", f"experiments/neck-ends/app/p{i}") for i in range(1, 6)}
    P |= {"p6": ("experiments/body-turn/p6.png", "experiments/neck-ends/app/p6"), "p7": ("experiments/neck-ends/p7.png", "experiments/neck-ends/app/p7")}
    return P | {f"w{i}": (f"experiments/worn/photos/w{i}.jpg", f"experiments/worn/read/w{i}") for i in (2, 5, 6, 7, 8, 10)}

if __name__ == "__main__":
    import json
    from pathlib import Path
    from mediapipe.tasks.python import vision
    H, T, tot = Path("experiments/corner"), [], [[], []]
    opt = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(opt) as model:
        for n, (f, g) in people().items():
            im = rp.load(f)[..., :3].copy(); face, yaw, eyes = rp.find_face(im); ppc = 3.46 * eyes / 22; d = json.loads((Path(g) / "person.json").read_text())
            crop, at, lay = view(model, im, face[152], ppc); pts, how = ends(lay, face[152, :2] - at, ppc); now = [np.add(d[q], d["crop_at"]) - at for q in ("hide_left", "hide_right")]
            real = [np.multiply(q, d["crop_px"] / 800) + d["crop_at"] - at for q in REAL.get(n, [])]; far = lambda a, b: [round(float(np.linalg.norm(np.subtract(p, q)) / ppc), 1) for p, q in zip(a, b)]
            if real: tot[0] += far(pts, real); tot[1] += far(now, real)
            print(n, how, "| from the real ends:", far(pts, real), "app now:", far(now, real), "| moved", far(pts, now), flush=True)
            (H / "ends").mkdir(exist_ok=True); (H / "ends" / f"{n}.json").write_text(json.dumps({"points": [list(map(float, np.add(p, at))) for p in pts], "how": how}))
            k = 480 / crop.shape[0]; v = cv2.resize(crop, (480, 480), interpolation=cv2.INTER_AREA)
            cv2.drawContours(v, cv2.findContours(cv2.resize(solid_body(lay, ppc).astype(np.uint8), (480, 480), interpolation=0), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 200, 0), 1)
            for q, c in ((now, (0, 0, 255)), (real, (0, 255, 255)), (pts, (255, 120, 0))):
                for a in q: cv2.circle(v, tuple(int(z * k) for z in a), 6, c, -1); cv2.circle(v, tuple(int(z * k) for z in a), 6, (0, 0, 0), 1)
            cv2.putText(v, n, (8, 470), 0, 1.1, (255, 255, 255), 5); cv2.putText(v, n, (8, 470), 0, 1.1, (0, 0, 0), 2); T.append(v)
    print(f"average from the real ends: {np.mean(tot[0]):.2f} cm (most {max(tot[0])}), app now {np.mean(tot[1]):.2f} (most {max(tot[1])})")
    T += [np.full_like(T[0], 255)] * 2; cv2.imwrite(str(H / "corners.jpg"), np.vstack([np.hstack(T[i:i + 5]) for i in (0, 5, 10)]))
