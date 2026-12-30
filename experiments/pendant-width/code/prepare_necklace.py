"""Prepare a necklace once, before anyone tries it on: cut-out, line, pendant, type, material and depth map.

    tryon\\.venv\\Scripts\\python tryon\\prepare_necklace.py PRODUCT_PHOTO OUT_FOLDER

Nothing is traced or typed in. Writes necklace.json, product.png (colour + opacity), height.png and check.jpg.
This may take its time; the try-on (place_necklace.py) only reads the result.
"""
import heapq
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from clean_cutout import clean
from collar3d import upright

cv2.setNumThreads(1)
f32 = np.float32
WORK, GRID = 1800, 360          # longest side for the colour work, and for finding the path
PAD = 20                        # empty margin on that grid: wide enough that closing small breaks cannot seal it where the necklace touches the photo's edge
STIFF = 0.085                   # a band wider than this share of the whole piece keeps its own shape
EVEN = 0.95                     # halves matching this well: the piece is even enough to find its middle by mirroring
disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)
fit = lambda m, k, how=cv2.INTER_AREA: cv2.resize(m, None, fx=k, fy=k, interpolation=how)


class Unsure(SystemExit):
    """The photo cannot be read reliably; better no result than a wrong one."""


def load(path, how=cv2.IMREAD_COLOR):
    """Any image file as an array, or None. Works with any file name."""
    try:
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), how)
    except (OSError, cv2.error):
        return None
    return other_kinds(path, how) if image is None else image


def other_kinds(path, how):
    """AVIF and others that OpenCV cannot open, in the same form OpenCV gives."""
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            clear = how == cv2.IMREAD_UNCHANGED and ("A" in image.getbands() or "transparency" in image.info)
            image = np.array(image.convert("RGBA" if clear else "RGB"))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    return cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA if clear else cv2.COLOR_RGB2BGR)


def read(path):
    image = load(path, cv2.IMREAD_UNCHANGED)
    if image is not None and (image.ndim == 2 or image.shape[2] == 3):
        image = load(path)                   # read this way, a phone photo is also turned upright
    if image is None:
        raise Unsure(f"cannot read {path}")
    if image.dtype != np.uint8:
        image = (image / 257).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if max(image.shape[:2]) > WORK:
        image = fit(image, WORK / max(image.shape[:2]))
    alpha = image[..., 3] if image.shape[2] == 4 and (image[..., 3] < 128).mean() > 0.05 else None
    return image[..., :3].copy(), alpha


def difference(small):
    """How much each point stands out from the background around it, in colour, brightness and fine detail."""
    lab = cv2.cvtColor(small.astype(f32) / 255, cv2.COLOR_BGR2LAB)
    k = 160 / max(small.shape[:2])
    tiny = cv2.cvtColor(fit(small, k), cv2.COLOR_BGR2LAB)
    pad = 40
    tiny = cv2.copyMakeBorder(tiny, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    ground = cv2.medianBlur(tiny, 55)[pad:-pad, pad:-pad]
    ground = cv2.resize(cv2.GaussianBlur(ground, (0, 0), 4), small.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(f32)
    ground = np.dstack([ground[..., 0] / 2.55, ground[..., 1] - 128, ground[..., 2] - 128])
    gap = lab - ground
    away = np.sqrt((0.6 * gap[..., 0]) ** 2 + (1.3 * gap[..., 1]) ** 2 + (1.3 * gap[..., 2]) ** 2)
    grey = lab[..., 0]
    detail = np.sqrt(cv2.GaussianBlur((grey - cv2.GaussianBlur(grey, (0, 0), 2.5)) ** 2, (0, 0), 3))
    return away + 1.2 * detail, away


def cut_out(image):
    """Opacity of the necklace on any fairly calm background, whatever it is made of."""
    k = min(1.0, 900 / max(image.shape[:2]))
    small = fit(image, k)
    h, w = small.shape[:2]
    stand, away = difference(small)
    top = np.percentile(stand, 99.5)
    if top < 12:
        raise Unsure("nothing stands out from the background in this photo")
    level = cv2.threshold((np.clip(stand / top, 0, 1) * 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)[0] / 255 * top
    seed = stand > level
    # things that run out of the picture in one corner (a prop, a cloth) are not the necklace
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, disc(0.008 * max(h, w))))
    best, main = -1, 0
    for i in range(1, count):
        x, y, a, b, area = stats[i]
        sides = (x <= 1) + (y <= 1) + (x + a >= w - 1) + (y + b >= h - 1)
        value = np.hypot(a, b) * np.sqrt(area) * (0.15 if sides >= 2 else 0.6 if sides else 1)
        if value > best:
            best, main = value, i
    if main == 0:
        raise Unsure("no necklace found in the photo")
    near = cv2.dilate((labels == main).astype(np.uint8), disc(0.03 * max(h, w))) > 0
    keep = np.isin(labels, [i for i in range(1, count) if i == main or ((labels == i) & near).sum() > 0.5 * stats[i, 4]])
    if (keep & seed).mean() > 0.6 or not (keep & (stand > 1.7 * level)).any():
        raise Unsure("the necklace cannot be told from the background")
    mark = np.full((h, w), cv2.GC_BGD, np.uint8)
    mark[near] = cv2.GC_PR_BGD
    mark[keep & seed] = cv2.GC_PR_FGD
    mark[keep & (stand > 1.7 * level)] = cv2.GC_FGD
    cv2.setRNGSeed(1)
    cv2.grabCut(small, mark, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    mask = ((mark == cv2.GC_FGD) | (mark == cv2.GC_PR_FGD)).astype(np.uint8)
    # fill glints inside the metal, keep real openings; drop crumbs
    outline, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for i, c in enumerate(outline):
        inside = np.zeros_like(mask)
        if tree[0][i][3] >= 0 and cv2.contourArea(c) < 0.0004 * h * w:
            cv2.drawContours(inside, [c], -1, 1, -1)
            if stand[inside > 0].mean() > 0.6 * level:
                mask |= inside
    # background showing through openings, such as between hanging drops
    through = cv2.morphologyEx(((away < 0.5 * level) & (mask > 0)).astype(np.uint8), cv2.MORPH_OPEN, disc(2))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(through)
    # only on a dark background: on a light one, a background-coloured spot is nearly always shine on the piece
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if np.median(grey[mask == 0]) < np.median(grey[mask > 0]) - 10:
        mask[np.isin(labels, [i for i in range(1, count) if stats[i, 4] > 0.00006 * h * w])] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    crumbs = [i for i in range(1, count) if stats[i, 4] < 0.00004 * h * w]
    mask[np.isin(labels, crumbs)] = 0
    alpha = cv2.resize(mask * 255, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    alpha = cv2.ximgproc.guidedFilter(image, alpha, int(max(2, 1.5 / k)), 60)
    return np.clip((alpha.astype(f32) - 70) * 255 / 130, 0, 255).astype(np.uint8)


def walk(cost, start, goal=None):
    """Cheapest way over a grid of costs; without a goal, the cost of reaching every point."""
    h, w = cost.shape
    c = cost.ravel().tolist()
    far, back = [1e18] * (h * w), [-1] * (h * w)
    begin = start[0] * w + start[1]
    end = -1 if goal is None else goal[0] * w + goal[1]
    far[begin], heap = 0.0, [(0.0, begin)]
    steps = [(-w, 1, 0), (w, 1, 0), (-1, 1, -1), (1, 1, 1), (-w - 1, 1.414, -1), (-w + 1, 1.414, 1), (w - 1, 1.414, -1), (w + 1, 1.414, 1)]
    while heap:
        d, i = heapq.heappop(heap)
        if d > far[i]:
            continue
        if i == end:
            break
        x = i % w
        for step, size, dx in steps:
            j = i + step
            if 0 <= j < h * w and 0 <= x + dx < w:
                n = d + size * c[j]
                if n < far[j]:
                    far[j], back[j] = n, i
                    heapq.heappush(heap, (n, j))
    if goal is None:
        return np.array(far).reshape(h, w)
    path = [end]
    while path[-1] != begin:
        path.append(back[path[-1]])
        if path[-1] < 0:
            raise Unsure("the necklace could not be followed from end to end")
    return np.array([(i % w, i // w) for i in path[::-1]], float)


def arc(p):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def resample(p, n):
    s = arc(p)
    at = np.linspace(0, s[-1], n)
    return np.c_[np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]


def smooth(p, sigma, n=300):
    """Even points along a line, smoothed without pulling the ends in."""
    p = resample(np.asarray(p, float), n)
    if sigma <= 0:
        return p
    pad = min(int(3 * sigma) + 1, n - 1)
    q = np.vstack([2 * p[0] - p[pad:0:-1], p, 2 * p[-1] - p[-2:-pad - 2:-1]])
    kernel = np.exp(-0.5 * (np.arange(-pad, pad + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    return np.c_[[np.convolve(q[:, i], kernel, "same")[pad:-pad] for i in (0, 1)]].T


def normals(p, centre):
    """Unit directions pointing away from the inside of the loop."""
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.c_[-t[:, 1], t[:, 0]]
    return n if ((p - centre) * n).sum() > 0 else -n


def even_ends(alpha, shut, cost, a, b, k):
    """The ends of a piece whose halves mirror each other: on each side, the point farthest from the middle along the piece.

    The two points farthest apart can lie on a stone hanging in the middle; then the line would run down through it.
    a and b are returned unchanged when they already mirror each other, or when the piece is not even enough to tell.
    """
    spin, middle, _, match = upright(alpha, 90)
    if match < EVEN:
        return a, b
    rows, cols = np.indices(shut.shape)
    place = lambda y, x: np.stack([(x - PAD) / k, (y - PAD) / k], -1) @ spin.T - (middle, 0)
    p, q = place(*a), place(*b)
    if np.hypot(p[0] + q[0], p[1] - q[1]) * k < 0.15 * GRID:
        return a, b
    across = place(rows, cols)[..., 0] * k
    cheap = np.where(np.abs(across) < 1, 1e-6, cost)      # free along the middle: distances then count from it
    far = walk(cheap, np.unravel_index(np.argmin(np.abs(across)), shut.shape))
    return tuple(np.unravel_index(np.argmax(np.where((shut > 0) & side, far, -1)), shut.shape) for side in (across < 0, across > 0))


def follow(alpha):
    """The line the necklace hangs along, left end to right end, and whether the photo shows a closed loop."""
    k = GRID / max(alpha.shape)
    solid = (fit(alpha, k) > 70).astype(np.uint8)
    solid = cv2.copyMakeBorder(solid, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT)
    h, w = solid.shape
    ys, xs = np.nonzero(solid)
    if len(ys) < 60:
        raise Unsure("too little of the necklace was found")
    box = (np.ptp(xs) + 1) * (np.ptp(ys) + 1)
    hole = None
    for r in (0, 1, 2, 3, 5, 7):              # fine chains can have small breaks
        shut = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, disc(r)) if r else solid
        count, labels, stats, middle = cv2.connectedComponentsWithStats(1 - shut, connectivity=4)
        outside = labels[0, 0]
        # the loop's opening starts near the top of the piece; one that starts lower is a hole in the pendant
        inner = [i for i in range(1, count) if i != outside and stats[i, 4] > 0.12 * box and stats[i, 1] - ys.min() < 0.3 * np.ptp(ys)]
        if inner:
            i = max(inner, key=lambda j: stats[j, 4])
            hole = labels == i
            break
    inside = cv2.distanceTransform(shut, cv2.DIST_L2, 5)
    cost = np.where(shut > 0, 1 + 3 / (1 + inside), 14.0)
    if hole is not None:                      # closed loop: open it at the top, behind the neck
        hy, hx = np.nonzero(hole)
        x = int(np.median(hx[hy <= hy.min() + 0.03 * np.ptp(hy)]))
        y = hy[hx == x].min()
        cost[:int(hy.mean()), x] = 1e9         # no way through here: go round the bottom
        column = np.flatnonzero(shut[:y + 1, x])
        y = int(column[-1]) if len(column) else y
        a, b, centre = (y, x - 1), (y, x + 1), np.array([hx.mean(), hy.mean()])
    else:                                     # open: its ends are the two points farthest apart along it
        rows, cols = np.nonzero(shut)
        start = int(np.argmin(rows + 0.001 * cols))
        reach = lambda q: np.where(shut > 0, walk(cost, q), -1)
        a = np.unravel_index(np.argmax(reach((rows[start], cols[start]))), shut.shape)
        b = np.unravel_index(np.argmax(reach(a)), shut.shape)
        a, b = even_ends(alpha, shut, cost, a, b, k)
        centre = None
    path = walk(cost, a, b)
    if hole is None and (shut[path[:, 1].astype(int), path[:, 0].astype(int)] == 0).sum() > 0.05 * GRID:
        # the way jumped the gap between the two ends: look again, keeping to the piece itself
        count, labels, stats, _ = cv2.connectedComponentsWithStats(shut)
        biggest = 1 + int(np.argmax(stats[1:, 4]))
        if solid[labels == biggest].sum() > 0.95 * solid.sum():
            shut = (labels == biggest).astype(np.uint8)
            cost = np.where(shut > 0, cost, 1e5)
            rows, cols = np.nonzero(shut)
            start = int(np.argmin(rows + 0.001 * cols))
            a = np.unravel_index(np.argmax(reach((rows[start], cols[start]))), shut.shape)
            b = np.unravel_index(np.argmax(reach(a)), shut.shape)
            path = walk(cost, a, b)
    if arc(path)[-1] < 0.8 * np.ptp(xs):
        raise Unsure("the line through the necklace is too short to be right")
    if centre is None:
        centre = (path[0] + path[-1]) / 2 * 0.5 + path.mean(0) * 0.5
    if path[0][0] > path[-1][0]:
        path = path[::-1]
    return (path - PAD) / k, (centre - PAD) / k, hole is not None


def sides(alpha, p, centre, reach):
    """How far the necklace extends inwards and outwards from the line, at every point of it."""
    n = normals(p, centre)
    steps = np.arange(0, reach, 1.0)
    found = []
    for sign in (-1, 1):
        x, y = (p[:, i, None] + sign * n[:, i, None] * steps for i in (0, 1))
        hit = cv2.remap(alpha, x.astype(f32), y.astype(f32), cv2.INTER_LINEAR) > 110
        found.append(np.where(hit.any(1), steps[hit.shape[1] - 1 - hit[:, ::-1].argmax(1)], 0))
    return found[0], found[1], n


def running(v, size, q):
    pad = size // 2
    v = np.pad(v, pad, "edge")
    return np.percentile(np.lib.stride_tricks.sliding_window_view(v, 2 * pad + 1), q, axis=1)


def understand(image, alpha):
    path, centre, closed = follow(alpha)
    line = smooth(path, 2)
    ys, xs = np.nonzero(alpha > 128)
    piece = np.array([np.ptp(xs), np.ptp(ys)], float)
    # local thickness of the band, not counting what hangs from it
    near = sides(alpha, line, centre, 0.2 * piece[0])
    near = running(near[0], 9, 90), running(near[1], 9, 90), near[2]        # beads: measure across them, not between
    band = float(np.percentile(near[0] + near[1], 40))
    if band < 2:
        raise Unsure("the chain is too thin or unclear in this photo; use a larger photo")
    stiff = band > STIFF * piece[0]
    # lay the line just inside the smooth inner edge: hanging parts then cannot pull it about
    inner = running(near[0], 21 if stiff else 9, 50)
    line = line + near[2] * (min(band, float(np.percentile(near[0] + near[1], 25))) / 2 - inner)[:, None]
    line = smooth(line, 9 if stiff else 2.5)
    on = np.flatnonzero(cv2.remap(cv2.dilate(alpha, disc(band / 3)), line[:, 0].astype(f32), line[:, 1].astype(f32), cv2.INTER_LINEAR) > 110)
    line = resample(line[on[0]:on[-1] + 1], 300)
    n = normals(line, centre)
    pendant = None
    if not stiff:
        steps = np.arange(0, 0.6 * piece.max(), 1.0)
        x, y = line[:, 0, None] + n[:, 0, None] * steps, line[:, 1, None] + n[:, 1, None] * steps
        out = (cv2.remap(alpha, x.astype(f32), y.astype(f32), cv2.INTER_LINEAR) > 110).sum(1).astype(float)
        usual = max(float(np.median(out)), 1)
        big = cv2.morphologyEx((out > max(2.6 * usual, 1.1 * band)).astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((13, 1), np.uint8))[:, 0]
        edge = np.flatnonzero(np.diff(np.r_[0, big, 0]))
        runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if a > 0.1 * len(line) and b < 0.9 * len(line)]
        if runs:
            a, b = max(runs, key=lambda r: out[r[0]:r[1]].sum())
            if b - a < 0.4 * len(line) and out[a:b].sum() > 0.5 * sum(out[i:j].sum() for i, j in runs):
                pendant = [max(a - 1, 0) / (len(line) - 1), min(b + 1, len(line) - 1) / (len(line) - 1)]
    # material, from its own colours
    k = min(1.0, 500 / max(image.shape[:2]))
    pix = cv2.cvtColor(fit(image, k).astype(f32) / 255, cv2.COLOR_BGR2LAB)[fit(alpha, k) > 200]
    light, chroma = pix[:, 0], np.hypot(pix[:, 1], pix[:, 2])
    mid = pix[(light > 25) & (light < 92)] if ((light > 25) & (light < 92)).sum() > 50 else pix
    a, b = np.median(mid[:, 1:], axis=0)
    hue, strong = np.degrees(np.arctan2(b, a)) % 360, np.hypot(a, b)
    if np.percentile(light, 60) < 24:
        name = "black or very dark"
    elif strong > 14 and 62 <= hue <= 105:
        name = "yellow gold"
    elif strong > 10 and 25 <= hue < 62:
        name = "rose gold or copper"
    elif strong <= 14:
        name = "pearl or white" if np.median(light) > 68 and light.std() < 24 else "silver or white metal"
    else:
        name = "coloured"
    info = {"kind": "stiff" if stiff else "flexible", "closed_loop": bool(closed), "pendant": pendant, "material": name,
            "band_share": round(band / piece[0], 3), "band_px": round(band, 1), "width_px": float(piece[0]),
            "light_spread": round(float(light.std()), 1), "median_lab": [round(float(v), 1) for v in np.median(pix, axis=0)], "highlight": round(float(np.percentile(light, 95)), 1),
            "line": np.round(resample(line, 61), 1).tolist(), "centre": np.round(centre, 1).tolist()}
    info["warnings"] = check(info, alpha, line, image)
    return info


CUT_OFF = "the photo shows only the lowest part of the chain, so the pendant's real size cannot be told; type the pendant's width, or use a photo that shows the whole chain"


def check(info, alpha, line, image):
    """Reasons not to trust the reading."""
    h, w = alpha.shape
    solid, bad = alpha > 128, []
    share = solid.mean()
    if share < 0.004 or share > 0.6:
        bad.append(f"the cut-out covers {share:.0%} of the photo")
    on = cv2.remap(cv2.dilate(alpha, disc(max(3, info["band_px"]))), line[:, 0].astype(f32), line[:, 1].astype(f32), cv2.INTER_LINEAR) > 110
    if on.mean() < 0.9:
        bad.append(f"the line leaves the necklace for {1 - on.mean():.0%} of its length")
    ends = line[[0, -1]]
    cut = (np.minimum(ends, (w, h) - ends).min(1) < 0.03 * max(h, w)).all()          # a chain that only touches the edge on its way round is still whole
    if (solid[0].any() or solid[-1].any() or solid[:, 0].any() or solid[:, -1].any()) and (cut or info["closed_loop"]):
        bad.append("the necklace runs out of the photo" + ("; type the pendant's width when adding it, or its size will be a guess" if info["pendant"] and not info["closed_loop"] else ""))
    low = line[:, 1].argmax() / len(line)
    if not 0.2 < low < 0.8:
        bad.append("the lowest point is not near the middle; the photo may be sideways or upside down")
    ground = cv2.dilate(solid.astype(np.uint8), disc(0.02 * w)) - cv2.dilate(solid.astype(np.uint8), disc(0.006 * w)) > 0
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(f32)
    gap = np.linalg.norm(np.median(lab[solid], 0) - np.median(lab[ground], 0)) if ground.any() else 99
    if gap < 14:
        bad.append("the necklace and background are nearly the same colour; the edge may be wrong")
    if info["kind"] == "flexible" and not info["closed_loop"] and cut and np.ptp(line[:, 0]) < 0.75 * info["width_px"]:
        bad.append(CUT_OFF)
    return bad


def find_balls(image, alpha, band):
    """Smooth shiny domes and beads: x, y, radius of the smooth part. Patterned rims and engraved discs are left out."""
    k = min(2.0, 90 / band) if band < 90 else 90 / band
    grey = cv2.cvtColor(fit(image, k, cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    found = cv2.HoughCircles(cv2.GaussianBlur(grey, (0, 0), 1.5), cv2.HOUGH_GRADIENT_ALT, 1.5, 12, param1=200, param2=0.75,
                             minRadius=8, maxRadius=60)
    if found is None:
        return np.zeros((0, 3))
    balls = []
    ring, turn = np.linspace(0.3, 1.0, 36), np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for x, y, r in sorted(found[0].tolist(), key=lambda c: -c[2]):
        if not (0 <= int(y / k) < alpha.shape[0] and 0 <= int(x / k) < alpha.shape[1]) or alpha[int(y / k), int(x / k)] < 128:
            continue
        look = cv2.remap(grey, (x + r * ring[:, None] * np.cos(turn)).astype(f32), (y + r * ring[:, None] * np.sin(turn)).astype(f32),
                         cv2.INTER_LINEAR).astype(f32)
        wide = np.hstack([look[:, -7:], look, look[:, :7]])
        busy = np.median(np.abs(look - cv2.blur(wide, (11, 1))[:, 7:-7]), 1)        # fine pattern running round the ring
        calm = np.percentile(busy[:15], 40)
        if calm > 9:
            continue                                             # engraved, not a smooth ball
        edge = np.flatnonzero((busy > max(2.2 * calm, 4)) & (ring > 0.6))
        r *= ring[edge[0]] if len(edge) else 0.97
        if any(np.hypot(x - a, y - b) < 0.8 * c for a, b, c in balls):
            continue                                             # a reflection inside a ball already found
        balls.append((x, y, r))
    return np.array(balls).reshape(-1, 3) / k


def relief(image, alpha, band, balls, dark):
    """Height above the skin side, in photo pixels. Every bright island between dark gaps is rounded by its own width."""
    solid = (alpha > 128).astype(np.uint8)
    plate = 0.12 * band
    rise = lambda into, top: top * np.sqrt(np.clip(1 - (1 - np.clip(into / np.maximum(top, 1e-3), 0, 1)) ** 2, 0, 1))
    height = rise(cv2.distanceTransform(solid, cv2.DIST_L2, 5), plate)
    if not dark:                                                 # on black pieces gaps cannot be told from surface
        light = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0].astype(f32)
        light = cv2.GaussianBlur(light, (0, 0), max(0.8, 0.012 * band))
        weight = cv2.GaussianBlur(solid.astype(f32), (0, 0), 0.25 * band) + 1e-3
        usual = cv2.GaussianBlur(light * solid, (0, 0), 0.25 * band) / weight
        gaps = (light < 0.62 * usual) & (solid > 0)
        gaps = cv2.morphologyEx(gaps.astype(np.uint8), cv2.MORPH_OPEN, disc(max(1, 0.008 * band)))
        for x, y, r in balls:                                    # dark reflections in a ball are not gaps
            cv2.circle(gaps, (int(x), int(y)), int(r), 0, -1)
        into = cv2.distanceTransform(((solid > 0) & (gaps == 0)).astype(np.uint8), cv2.DIST_L2, 5)
        height = height * 0.7 + rise(into, 0.07 * band)
    for x, y, r in balls:
        x0, x1, y0, y1 = max(int(x - r), 0), int(x + r) + 2, max(int(y - r), 0), int(y + r) + 2
        patch = height[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y0 + patch.shape[0], x0:x0 + patch.shape[1]]
        rho = ((gx - x) ** 2 + (gy - y) ** 2) / r ** 2
        patch[:] = np.where(rho < 1, np.maximum(patch, 0.9 * plate + 0.7 * r * np.sqrt(np.clip(1 - rho, 0, 1))), patch)
    return cv2.GaussianBlur(height.astype(f32), (0, 0), max(0.8, 0.012 * band)) * solid


def analyse(path, out, pendant_cm=None):
    image, alpha = read(path)
    if alpha is None:
        alpha, cleaned = cut_out(image), "own cut-out"
    else:                                    # a ready-made cut-out can bring along shadow from a dark background
        alpha, cleaned = clean(image, alpha)
    info = understand(image, alpha)
    if not info["closed_loop"]:              # the opening belongs at the top: turn sideways or upside-down photos
        line = np.array(info["line"])
        x, y = (line[0] + line[-1]) / 2 - line.mean(0)
        turns = int(np.round(np.degrees(np.arctan2(x, -y)) / 90)) % 4
        if turns:
            image, alpha = np.rot90(image, turns).copy(), np.rot90(alpha, turns).copy()
            info = understand(image, alpha)
            info["turned"] = turns * 90
    if pendant_cm:
        if not info["pendant"]:
            raise Unsure("no pendant was found on this necklace; leave its width empty")
        import longer
        info["pendant_cm"], info["pendant_px"] = pendant_cm, longer.pendant_px(alpha, np.array(info["line"], float), info["pendant"], info["band_px"])
        info["warnings"] = [w for w in info["warnings"] if w != CUT_OFF and "runs out of the photo" not in w]      # the size is known now, and the chain can be continued
    serious = [w for w in info["warnings"] if "covers" in w or "leaves" in w or w == CUT_OFF]
    if not info["closed_loop"] and any("lowest point" in w for w in info["warnings"]):
        serious.append("it is not clear which way up this necklace goes; use a photo of it from the front, with its opening at the top")
    if serious:
        raise Unsure("; ".join(serious))
    balls = find_balls(image, alpha, info["band_px"])
    height = relief(image, alpha, info["band_px"], balls, info["material"] == "black or very dark")
    info["shadow_clean_up"] = cleaned
    info["balls"], info["height_unit"] = np.round(balls, 1).tolist(), 1 / 64
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "product.png"), np.dstack([image, alpha]))
    cv2.imwrite(str(out / "height.png"), np.clip(height * 64, 0, 65535).astype(np.uint16))
    (out / "necklace.json").write_text(json.dumps(info, indent=1))
    view = image * (0.25 + 0.75 * (alpha[..., None] / 255.0))
    view = view.astype(np.uint8)
    line = np.array(info["line"])
    cv2.polylines(view, [line.astype(np.int32)], False, (0, 0, 255), max(2, view.shape[1] // 350))
    if info["pendant"]:
        fine = resample(line, 300)
        a, b = (int(v * 299) for v in info["pendant"])
        cv2.polylines(view, [fine[a:b + 1].astype(np.int32)], False, (255, 120, 0), max(5, view.shape[1] // 150))
    gx, gy = cv2.Sobel(height, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(height, cv2.CV_32F, 0, 1, scale=1 / 8)
    clay = np.clip((0.5 * gx + 0.6 * gy + 0.65) / np.sqrt(gx ** 2 + gy ** 2 + 1), 0, 1) * 235 * (alpha / 255.0) + 12
    clay = np.repeat(clay.astype(np.uint8)[..., None], 3, 2)
    for x, y, r in balls:
        cv2.circle(view, (int(x), int(y)), int(r), (0, 255, 0), 2)
    cv2.imwrite(str(out / "check.jpg"), fit(np.hstack([view, clay]), 700 / max(view.shape[:2])))
    return info


if __name__ == "__main__":
    answer = analyse(*sys.argv[1:3])
    print(json.dumps({k: v for k, v in answer.items() if k not in ("line", "centre", "balls")}))
