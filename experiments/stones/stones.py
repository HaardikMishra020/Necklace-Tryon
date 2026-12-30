"""Chains of wide stones or beads: finds the single stones and moves each of them in one piece, never bent, split or cut in half."""
import cv2
import numpy as np

SMALL = 0.17            # a stone's radius is at least this share of the chain's width
LEAST = 6               # fewer round parts than this is not a chain of stones
FILLED = 0.68           # round parts fill at least this share of a chain of stones
SHOWN, PEEPS = 0.55, 0.12    # the last stone is shown whole if this much of it is above the neck's edge; it is left out if only a sliver, less than the second share, is in view


def find(alpha, band):
    """Centre and radius of each round part of the cut-out: the largest circles that fit in it, none inside another."""
    inside = cv2.distanceTransform((alpha > 128).astype(np.uint8), cv2.DIST_L2, 5)
    top = cv2.dilate(inside, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((inside >= top) & (inside > SMALL * band))
    r = inside[ys, xs]
    kept = np.empty((0, 3))
    for i in np.argsort(-r):
        if not len(kept) or (np.hypot(kept[:, 0] - xs[i], kept[:, 1] - ys[i]) > np.maximum(kept[:, 2], 0.45 * band)).all():
            kept = np.vstack([kept, (xs[i], ys[i], r[i])])
    return kept


def made_of(alpha, line, share, band):
    """The stones of the piece if its chain is made of stones or beads, None for other chains."""
    found, near = find(alpha, band), np.zeros(alpha.shape, np.uint8)
    n = len(line) - 1
    parts = [line[:int(share[0] * n) + 1], line[int(np.ceil(share[1] * n)):]] if share else [line]
    for part in parts:
        cv2.polylines(near, [np.round(part).astype(np.int32)], False, 1, int(1.3 * band))
    if share:                                # not the pendant
        middle = line[int((share[0] + share[1]) / 2 * n)]
        cv2.circle(near, (int(middle[0]), int(middle[1])), int(band), 0, -1)
    area = ((alpha > 128) & (near > 0)).sum()
    x, y = found[:, 0].astype(int), found[:, 1].astype(int)
    on = near[y, x] > 0
    fill = (np.pi * found[on, 2] ** 2).sum() / max(area, 1)
    return (found if on.sum() >= LEAST and fill >= FILLED else None), round(float(fill), 2)


def owner(pix, stones):
    """The stone each point belongs to: the one whose circle is nearest."""
    whose = np.empty(len(pix), int)
    for i in range(0, len(pix), 20000):
        part = pix[i:i + 20000]
        whose[i:i + 20000] = (((part[:, None] - stones[None, :, :2]) ** 2).sum(-1) - stones[None, :, 2] ** 2).argmin(1)
    return whose


def lay(found, fixed, torn, even, even_s, even_n, start, to, reach, scale, held):
    """Puts the stones one after another on the curve, from its lowest point outwards.

    fixed: stones of the pendant; torn: stones the photo cuts; start: the lowest point on the source line; to(t): place, direction and
    outward side at t pixels from the curve's lowest point; reach: how far the curve goes on each side; held(centre): where the pendant puts a point.
    Returns for each placed stone: which one it is, its place, its turn, and its distance from the lowest point.
    """
    spot = ((found[:, None, :2] - even[None]) ** 2).sum(-1).argmin(1)
    was = np.gradient(even, axis=0)[spot]
    t, aside = (even_s[spot] - start) * scale, ((found[:, :2] - even[spot]) * even_n[spot]).sum(1) * scale
    which, far = [], []
    for sign in (-1, 1):
        row = np.flatnonzero(~fixed & (np.sign(t) == sign if sign > 0 else t <= 0))
        row = row[np.argsort(np.abs(t[row]))]
        cut = np.flatnonzero(torn[row][-3:])
        if len(cut):                         # what the edge of the photo cuts, and anything beyond it
            row = row[:max(len(row) - 3, 0) + cut[0]]
        if len(row) < 2:
            continue
        go = t[row].copy()
        if fixed.any():                      # the first stone stays next to the pendant
            gap = np.linalg.norm(found[fixed, :2] - found[row[0], :2], axis=1)
            beside = np.flatnonzero(fixed)[gap.argmin()]
            tries = np.linspace(-1.2, 1.2, 97) * found[row[0], 2] * scale
            place, _, side = to(go[0] + tries)
            touch = min(gap.min(), found[row[0], 2] + found[beside, 2]) * scale          # turned, they would show a gap: let them touch
            miss = np.abs(np.linalg.norm(place + side * aside[row[0]] - held(found[beside, :2]), axis=1) - touch)
            go += tries[(miss + 0.02 * np.abs(tries)).argmin()]
        # a chain that is too short goes on with copies of its own stones, in the same order
        n, size = len(row), found[row, 2]
        ways = np.arange(2, max(n // 2, 2) + 1)
        ways = ways[ways < n]
        if len(ways):
            step = int(ways[np.argmin([np.abs(size[w:] - size[:-w]).mean() for w in ways])])
            pace = go[-1] - go[-1 - step]
            row, go = list(row), list(go)
            while abs(go[-1]) < reach[sign > 0] + found[row[-1], 2] * scale and abs(pace) > 1 and len(row) < 400:
                row.append(row[-step]); go.append(go[-step] + pace)
        which += list(row); far += list(go)
    which, far = np.array(which, int), np.array(far, float)
    place, way, side = to(far)
    turn = np.arctan2(way[:, 1], way[:, 0]) - np.arctan2(was[which, 1], was[which, 0])
    return which, place + side * aside[which][:, None], turn, far


def whole(above, view, alpha, whose, far):
    """The last stones at the neck: shown whole or not at all where the neck's edge would cut them. Hair in front still hides them."""
    soft = cv2.dilate((whose + 1).astype(np.float32), np.ones((3, 3), np.uint8)).astype(int) - 1
    whose = np.where((whose < 0) & (alpha > 0), soft, whose)      # the soft rim belongs to its stone
    at, count = whose >= 0, len(far)
    add = lambda m: np.bincount(whose[at], m[at], count)
    area = np.maximum(add(alpha), 1e-6)
    over, seen = add(alpha * above) / area, add(alpha * above * view) / area
    out, changed = above.copy(), 0
    for sign in (-1, 1):
        for i in sorted(np.flatnonzero((np.sign(far) == sign) & (seen > 0.004)), key=lambda i: -abs(far[i])):
            keep = seen[i] >= PEEPS and over[i] >= SHOWN
            if over[i] < 0.995 or not keep:
                out[whose == i] = float(keep)
                changed += 1
            if keep:
                break
    return out, changed
