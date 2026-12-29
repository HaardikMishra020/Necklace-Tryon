"""Where a chain disappears behind the neck: on each side, the corner where the neck's outline turns into the shoulder.

Each side is found on its own, because shoulders slope and tilt. Tested in experiments/corner (R184-R187).
"""
import cv2
import numpy as np

ARMS_CM = 1.5, 2.5      # outline looked at on both sides of a point; the longer one is for soft shoulders
TURN, FLAT = 22.0, 33.0      # least turn at a corner, and how far from upright the shoulder must run, in degrees
LEVEL_CM = 0.8          # a corner may lie this far above the chin


def disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def solid_body(layers, ppc):
    """The body with gaps and thin locks of hair filled in."""
    body, hair = (layers["body"] > 0.5).astype(np.uint8), layers["hair"] > 0.5
    h, w = body.shape
    count, gaps, stats, _ = cv2.connectedComponentsWithStats(1 - body, connectivity=4)
    for i in range(1, count):
        x, y, a, b, area = stats[i]
        if x > 0 and y > 0 and x + a < w and y + b < h and (hair[gaps == i].mean() < 0.5 or area < ppc ** 2):
            body[gaps == i] = 1
    # a thin lock that ends on the skin does not end the neck; thick hair and a ponytail do
    thick = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, disc(max(2, int(0.75 * ppc))))
    thin, end = (hair & (thick == 0)).astype(np.uint8), int(0.5 * ppc)
    count, lock, stats, _ = cv2.connectedComponentsWithStats(thin)
    for i in range(1, count):
        x, y, a, b, area = stats[i]
        if b < 1.5 * ppc:
            continue
        tip = np.zeros_like(thin)
        tip[y + b - end:y + b] = lock[y + b - end:y + b] == i
        ring = cv2.dilate(tip, disc(max(2, int(0.25 * ppc)))) > tip
        if body[ring].mean() > 0.7:
            body[lock == i] = 1
    return body > 0


def edges(body, chin, ppc):
    """The neck's left and right edge, row by row, from a little above the chin downwards."""
    h, got = body.shape[0], {}
    first = int(np.clip(chin[1] + 0.3 * ppc, 0, h - 1))
    for step, stop in ((1, min(h, int(chin[1] + 8 * ppc))), (-1, max(0, int(chin[1] - 2.5 * ppc)))):
        x = float(chin[0])
        for y in range(first, stop, step):
            edge = np.flatnonzero(np.diff(np.r_[0, body[y].astype(np.int8), 0]))
            runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a > 2.5 * ppc]
            if not runs:
                continue
            a, b = got[y] = min(runs, key=lambda r: 0 if r[0] <= x < r[1] else min(abs(r[0] - x), abs(r[1] - x)))
            x = (max(a, x - 6 * ppc) + min(b, x + 6 * ppc)) / 2
    rows = np.array(sorted(got))
    return rows, np.array([got[y] for y in rows], float)


def corner(rows, edge, sign, chin_y, ppc):
    """Where the outline first turns clearly outwards onto the shoulder. Only the turn counts, so a leaning neck works too."""
    line = np.c_[cv2.medianBlur((edge * sign).astype(np.float32)[None], 5)[0], rows] / ppc
    far = np.flatnonzero(line[:, 0] > line[:, 0].min() + 14)
    line = line[:far[0]] if len(far) else line
    if len(line) < 9:
        return None
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.arange(0, along[-1], 0.1)            # a point every millimetre
    q = np.c_[np.interp(at, along, line[:, 0]), np.interp(at, along, line[:, 1])]

    def lean(d):                                 # 0 straight down, 90 straight outwards
        return np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    for arm in ARMS_CM:
        n = int(arm * 10)
        if len(q) < 2 * n + 1:
            return None
        before, after = lean(q[n:-n] - q[:-2 * n]), lean(q[2 * n:] - q[n:-n])
        turn = np.where((after >= FLAT) & (q[n:-n, 1] >= chin_y / ppc - LEVEL_CM), after - before, -1.0)
        if turn.max() < TURN:
            continue
        good = turn >= max(TURN, 0.6 * turn.max())       # the first such stretch, at its sharpest point
        a = int(np.argmax(good))
        b = a + int(np.argmin(np.r_[good[a:], False]))
        i = a + int(np.argmax(turn[a:b]))
        return q[n + i, 0] * ppc * sign, q[n + i, 1] * ppc
    return None


def hair_over_shoulder(layers, body, chin, end, sign, ppc):
    """Whether hair lies over the shoulder just above this end: going outwards there, hair is followed by skin again. The real corner is then higher, under the hair."""
    skin, hair, rows = layers["body"] > 0.5, layers["hair"] > 0.5, []
    for y in range(int(max(end[1] - ppc, 0)), int(end[1] - 0.1 * ppc)):
        x = int(chin[0])
        while 0 < x < body.shape[1] - 1 and body[y, x]:
            x += sign
        line = np.arange(x, np.clip(x + sign * int(3 * ppc), 0, body.shape[1] - 1), sign)
        over = hair[y, line]
        rows.append(over[:max(int(0.2 * ppc), 1)].mean() > 0.5 and (skin[y, line] & ~over)[int(np.argmax(over)):].sum() > 0.3 * ppc if len(line) else False)
    return len(rows) > 0 and np.mean(rows) > 0.7


def bare_beside_hair(layers, body, chin, end, sign, ppc):
    """Whether this corner is bare while hair touches the shoulder within 1.2 cm outside it: the necklace then goes under that hair."""
    hair, beside = layers["hair"] > 0.5, []
    for y in range(int(max(end[1] - 1.5 * ppc, 0)), int(end[1])):
        x = int(chin[0])
        while 0 < x < body.shape[1] - 1 and body[y, x]:
            x += sign
        a, b = sorted((x, x + sign * int(0.5 * ppc)))
        beside.append(hair[y, max(a, 0):max(b, 1)].mean() > 0.5)
    touch = False
    for x in range(int(end[0]), int(np.clip(end[0] + sign * 1.2 * ppc, 0, body.shape[1] - 1)), sign):
        rows = np.flatnonzero(body[int(max(end[1] - ppc, 0)):, x])
        if len(rows):
            top = int(max(end[1] - ppc, 0)) + rows[0]
            touch |= hair[max(top - int(0.2 * ppc), 0):top + 1, x].mean() > 0.5
    return len(beside) > 0 and np.mean(beside) < 0.4 and touch


def ends(layers, chin, ppc):
    """Both ends and how each was found, or None when neither side shows a corner. layers: hair and body, 0-1."""
    rows, edge = edges(solid_body(layers, ppc), chin, ppc)
    if len(rows) < 20:
        return None
    found = [corner(rows, edge[:, k], sign, chin[1], ppc) for k, sign in ((0, -1), (1, 1))]
    if found == [None, None]:
        return None
    how = ["corner" if c else "level with the other side" for c in found]
    body = solid_body(layers, ppc)
    for k, sign in ((0, -1), (1, 1)):
        if found[k] is not None and hair_over_shoulder(layers, body, chin, found[k], sign, ppc):
            how[k] = "under hair"                # the older search may know better
        elif found[k] is not None and bare_beside_hair(layers, body, chin, found[k], sign, ppc):
            how[k] = "beside hair"
    for k, sign in ((0, -1), (1, 1)):
        if found[k] is None:                     # hidden by hair: the neck's edge at the height of the side that shows
            y = found[1 - k][1]
            found[k] = (edge[np.argmin(np.abs(rows - y)), k] + sign * 0.3 * ppc, y)
    return [[float(v) for v in c] for c in found], how
