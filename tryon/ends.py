"""Where a necklace's two ends go, for any piece on any person (R242).

A worn necklace never stops on bare skin: it goes on until the edge of the body, or hair, hides its whole width. So this
  - takes every place found for a neck end (the trained model, the rules) and leaves out those that do not fit the 3D body,
  - moves each end the little that is needed so that its whole width can hide,
  - says how much further the piece must be continued, and
  - checks the finished picture.
"""
import cv2
import numpy as np

from prepare_necklace import Unsure, arc, normals, resample, smooth

LONGEST = 2.5            # cm: a piece is continued at most this far
AROUND = (-1.0, 2.6)     # cm: how far an end may be moved, inwards and outwards
MOVE = 0.6               # what moving an end by 1 cm costs, against 1 cm of piece that must be added
OUT_CM, DOWN_CM = 3.0, 5.0      # further out from, or above or below, the 3D body's neck corner than this is a wrong reading: good ends were at most 1.9 and 4.4 off
GONE_CM = 0.6            # hidden for this long, a piece has gone behind the neck and does not come out again
TURNS = 50               # degrees: turning this much near its end, a piece goes over the ridge of the shoulder
STRIPS = 9               # the piece's width is looked at in this many strips
UNSURE, OPEN = 0.7, 0.35        # the trained model's own doubt; an end with more than this share of its width open is reported


def real_ends(info, alpha):
    """Where the piece itself begins and ends along its traced line (0 to 1), and how far it reaches to both sides of the line there, in photo pixels."""
    k = min(1.0, 900 / max(alpha.shape))
    small = cv2.resize(alpha, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    line = smooth(np.array(info["line"], float) * k, 14, 600)
    ys, xs = np.nonzero(small > 150)
    p = np.c_[xs, ys].astype(float)
    near = np.concatenate([((q[:, None] - line[None, ::4]) ** 2).sum(-1).argmin(1) * 4 for q in np.array_split(p, len(p) // 20000 + 1)])
    off = ((p - line[near]) * normals(line, np.array(info["centre"]) * k)[near]).sum(1)
    share = near / 599
    count = np.bincount(np.minimum((share * 100).astype(int), 99), minlength=100)
    found = []
    for way in (1, -1):
        c = count[::way]
        usual = np.median(c[4:25])
        first = int(np.argmax(c > 0.6 * usual))                      # a last thread or a faded tip is not the piece's end
        inside = (share if way == 1 else 1 - share)
        part = off[(inside >= first / 100) & (inside < first / 100 + 0.08)]
        found.append({"share": first / 100, "reach": (np.percentile(part, [4, 96]) / k).tolist() if len(part) else [-1.0, 1.0]})
    return found


def hides(hair, body):
    """1 where a necklace cannot be seen: under hair, or beside the body."""
    hidden = ((hair > 0.5) | (body < 0.5)).astype(np.uint8)
    return cv2.copyMakeBorder(hidden, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)       # past the picture nothing is seen either


def tip(curve, end, side):
    """The piece's end on the picture and the way it points there."""
    way = curve if side == 0 else curve[::-1]
    at = np.linspace(0, 1, len(way))          # shares of the piece itself, not of the picture: seen at a slant, its far part looks shorter
    spot = lambda u: np.array([np.interp(u, at, way[:, 0]), np.interp(u, at, way[:, 1])])
    e, d = spot(end["share"]), spot(end["share"]) - spot(end["share"] + 0.07)
    return e, d / max(np.linalg.norm(d), 1e-6)


def to_hide(hidden, spots, d, across, ppc):
    """For ends at `spots`, how far (cm) each strip of the width must go on before it is hidden; LONGEST where it never is."""
    steps = np.arange(0, LONGEST + 1e-6, 0.1)
    p = spots[:, None, None] + across[None, :, None] + (d * ppc) * steps[None, None, :, None]
    x, y = (np.clip(np.round(p[..., i]).astype(int) + 1, 0, hidden.shape[1 - i] - 1) for i in (0, 1))
    seen = hidden[y, x] > 0
    for n in (1, 2, 3):                      # a thin strand hides nothing: it takes 0.4 cm
        seen[..., :-n] &= hidden[y, x][..., n:] > 0
    return np.where(seen.any(-1), steps[seen.argmax(-1)], LONGEST + 1.0)


def width_of(end, d, middle, e, scale):
    """The strips across the piece's end, as steps from its line."""
    n = np.array([-d[1], d[0]])
    n *= np.sign(n @ (e - middle)) or 1
    return np.linspace(*end["reach"], STRIPS)[:, None] * scale * n


def over(curve, end, side):
    """The piece's end as it is seen: where it turns over the ridge of the shoulder it goes away from the viewer, so what follows is not in view."""
    way = curve if side == 0 else curve[::-1]
    at = np.linspace(0, 1, len(way))          # shares of the piece itself, not of the picture: seen at a slant, its far part looks shorter
    u = np.linspace(0.30, end["share"], 40)
    p = np.c_[np.interp(u, at, way[:, 0]), np.interp(u, at, way[:, 1])]
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    before = d[:14].mean(0) / max(np.linalg.norm(d[:14].mean(0)), 1e-6)
    turned = (d @ before < np.cos(np.radians(TURNS))) | ((d[:, 1] > 0) & (before[1] < 0))
    turned[:14] = False
    return {**end, "share": float(u[turned.argmax()])} if turned.any() else end


def gone(hidden, curve, end, side, scale, ppc):
    """For each strip of the width: where, counted from the piece's end (as a share), it has been hidden for GONE_CM on the way out. From there it
    is behind the neck and does not come out again. 0 where that never happens."""
    way = curve if side == 0 else curve[::-1]
    at, total = np.linspace(0, 1, len(way)), arc(way)[-1]
    u = np.arange(0.36, end["share"], -0.1 * ppc / total)
    p = np.c_[np.interp(u, at, way[:, 0]), np.interp(u, at, way[:, 1])]
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    n = np.c_[-d[:, 1], d[:, 0]]
    n *= np.where((n * (p - np.array([curve[:, 0].mean(), curve[:, 1].min()]))).sum(1) < 0, -1, 1)[:, None]
    q = p[:, None] + np.linspace(*end["reach"], STRIPS)[None, :, None] * scale * n[:, None]
    x, y = (np.clip(np.round(q[..., i]).astype(int) + 1, 0, hidden.shape[1 - i] - 1) for i in (0, 1))
    under, run, found = hidden[y, x] > 0, np.zeros(STRIPS, int), np.zeros(STRIPS)
    for i, row in enumerate(under):
        run = np.where(row, run + 1, 0)
        found = np.where((found == 0) & (run >= GONE_CM * 10), u[i], found)
    return found


def fit(hidden, curve, end, side, scale, ppc):
    """The move (pixels) with which the piece's end hides best, and what that costs."""
    end = over(curve, end, side)
    if gone(hidden, curve, end, side, scale, ppc).all():
        return np.zeros(2), 0.0
    e, d = tip(curve, end, side)
    across = width_of(end, d, curve.mean(0) * (1, 0) + (0, curve[:, 1].min()), e, scale)
    out = np.arange(AROUND[0], AROUND[1], 0.2) * (-1, 1)[side]
    down = np.arange(-1.4, 1.5, 0.2)
    moves = np.stack(np.meshgrid(out, down), -1).reshape(-1, 2)
    moves = np.vstack([[0, 0], moves])
    need = to_hide(hidden, e + moves * ppc, d, across, ppc)
    cost = np.minimum(need, LONGEST).mean(1) + 3 * (need > LONGEST).mean(1) + MOVE * np.linalg.norm(moves, axis=1)
    best = int(cost.argmin())
    return moves[best] * ppc, float(cost[best])


def misplaced(point, corner, side, ppc):
    """Whether a neck end cannot be right for this body: too far from the 3D body's neck corner."""
    if corner is None:
        return False
    out, down = (np.array(point, float) - corner) * ((-1, 1)[side], 1) / ppc
    return out > OUT_CM or abs(down) > DOWN_CM


def choose(person, lay_out, hidden, thin):
    """Tries every place found for the two ends. lay_out(left, right, moves) gives the piece's curve, its scale, which ends the 3D body alone decides, and the piece's ends.

    Returns the person with the chosen ends, the moves, and what is doubtful."""
    ppc, corners = person["px_per_cm"], person.get("corners") or [None, None]
    ways = {k: v for k, v in person.get("found", {}).items() if v}
    if not ways:
        ways = {"rules": {"left": person["hide_left"], "right": person["hide_right"], "how": person["hide_how"], "sure": [1, 1]}}
    best = None
    for a, left in ways.items():
        for b, right in ways.items():
            points = [left["left"], right["right"]]
            if min(points[1][0] - points[0][0], 1e9) < 3 * ppc:
                continue
            now = {**person, "hide_left": points[0], "hide_right": points[1], "hide_how": [left["how"][0], right["how"][1]]}
            try:
                curve, scale, fixed, ends = lay_out(now, [np.zeros(2), np.zeros(2)])
            except Unsure:                   # a piece that cannot reach these points: they are not the ends
                continue
            moves, total, wrong = [], 0.0, []
            for k, way in enumerate((left, right)):
                move, cost = (np.zeros(2), 0.0) if fixed[k] else fit(hidden, curve, ends[k], k, scale, ppc)
                wrong.append(misplaced(points[k], corners[k], k, ppc))
                total += cost + 6 * wrong[k] + (2.0 if way["sure"][k] < UNSURE else 0)
                moves.append(move)
            total += 1.2 * (a != "model") * thin + 1.2 * (b != "model") * thin             # chains: the model was closer to real ones (R233)
            total += 0.4 * (a != b)                                                         # two ends of one method fit together better
            if corners[0] is not None and corners[1] is not None:                          # both ends should lie alike on the body
                off = [(np.array(p, float) + m - c) * (s, 1) / ppc for p, m, c, s in zip(points, moves, corners, (-1, 1))]
                total += 0.3 * max(np.linalg.norm(off[0] - off[1]) - 1.5, 0)
            if best is None or total < best[0]:
                best = total, now, moves, wrong, [a, b]
    if best is None:
        return person, [np.zeros(2), np.zeros(2)], [False, False], ["none", "none"]
    return best[1], best[2], best[3], best[4]


def tails(hidden, curve, ends, scale, ppc, fixed):
    """How far, and which way, the piece goes on at each end until all of it is hidden. None where the 3D body decides."""
    got = []
    for k in (0, 1):
        if fixed[k]:
            got.append(None)
            continue
        end = over(curve, ends[k], k)
        cut = gone(hidden, curve, end, k, scale, ppc)
        e, d = tip(curve, end, k)
        across = width_of(end, d, curve.mean(0) * (1, 0) + (0, curve[:, 1].min()), e, scale)
        need = to_hide(hidden, e[None], d, across, ppc)[0]
        good = need <= LONGEST               # nowhere to hide, such as beside a raised hand: not continued
        need = np.where(good, need, np.median(need[good]) if good.mean() > 0.6 else 0) * ppc
        bare = cut == 0
        if bare.mean() <= 0.4:               # nearly all of it has gone under the hair: a last thin edge does not go on alone
            cut = np.where(bare, cut[~bare].min(), cut)
        need[cut > 0] = -ppc                 # those strips are hidden before the end
        got.append({"end": e, "way": d, "across": across, "share": end["share"], "reach": end["reach"], "need": need, "cut": cut, "bare": bare, "more": float(need.max() + 0.3 * ppc) if good.mean() > 0.6 else 0.0})
    return got


def within(tail, p, ppc):
    """Which points of the added part belong there: once a strip of the width is hidden, it does not come out again on the other side."""
    rel, n = p - tail["end"], tail["across"][-1] - tail["across"][0]
    wide = np.linalg.norm(n)
    n = n / max(wide, 1e-6)
    at, spots = rel @ n, tail["across"] @ n
    return rel @ tail["way"] < np.interp(at, spots, tail["need"]) + 0.3 * ppc


def left_open(seen, hidden, tail, ppc):
    """In the finished picture: the share of the end's width that stops with bare skin right behind it."""
    steps = np.arange(-1.2, LONGEST + 1.0, 0.05)
    p = tail["end"] + tail["across"][:, None] + (tail["way"] * ppc) * steps[None, :, None]
    x, y = (np.clip(np.round(p[..., i]).astype(int), 0, seen.shape[1 - i] - 1) for i in (0, 1))
    drawn, bare = seen[y, x] > 0.4, hidden[y + 1, x + 1] == 0
    bad = 0
    for on, free, look in zip(drawn, bare, tail["bare"]):
        if not on.any() or not look:
            continue
        last = len(on) - 1 - int(on[::-1].argmax())
        bad += free[last + 1:last + 7].mean() > 0.7 if last + 7 < len(on) else 0
    return bad / STRIPS
