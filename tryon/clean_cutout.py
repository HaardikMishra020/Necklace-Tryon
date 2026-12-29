"""Remove leftover background shadow from the edge of a cut-out. Works on any photo; does nothing when it cannot be sure.

A leftover bit is shadow: no lighter than the background beside it, with the background's colour, and connected to the outside.
"""
import cv2
import numpy as np
f32 = np.float32
LIGHTER, TINT, REACH, DARKER = 3.0, 6.0, 0.014, 12.0     # Lab units; reach as a share of the piece's size; how much darker the background must be


def clean(image, alpha):
    """Returns (new opacity, what happened)."""
    ys, xs = np.nonzero(alpha > 128)
    size = max(np.ptp(ys), np.ptp(xs)); k = min(1.0, 1600 / size)
    im = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); a = cv2.resize(alpha, im.shape[1::-1], interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 0.8).astype(f32) / 255, cv2.COLOR_BGR2LAB)
    piece, reach = a > 128, max(int(REACH * size * k), 4)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    far = cv2.dilate((a > 10).astype(np.uint8), disc(reach // 2)) == 0          # clearly background, past the soft shadow
    if far.mean() < 0.02:
        return alpha, "no clear background"
    if im[far].std(0).max() < 0.5:
        return alpha, "the photo's background was erased, nothing to compare with"
    if np.median(lab[..., 0][far]) > np.median(lab[..., 0][piece]) - DARKER:
        return alpha, "background not darker than the piece, left alone"
    s = 2.5 * reach; weight = cv2.GaussianBlur(far.astype(f32), (0, 0), s) + 1e-4 * cv2.GaussianBlur(far.astype(f32), (0, 0), 6 * s) + 1e-9
    near = np.dstack([(cv2.GaussianBlur(lab[..., c] * far, (0, 0), s) + 1e-4 * cv2.GaussianBlur(lab[..., c] * far, (0, 0), 6 * s)) / weight for c in range(3)])
    # a shadow is the background with less light, so its colour fades as it darkens: compare with the background dimmed to this point's lightness
    linear = lambda x: cv2.cvtColor(x.astype(f32), cv2.COLOR_LAB2LBGR)
    lit = lambda x: ((x + 16) / 116) ** 3
    dim = np.clip(lit(lab[..., 0]) / np.maximum(lit(near[..., 0]), 1e-4), 0, 1)[..., None]
    ideal = cv2.cvtColor((linear(near) * dim).astype(f32), cv2.COLOR_LBGR2LAB)
    tint = np.hypot(lab[..., 1] - ideal[..., 1], lab[..., 2] - ideal[..., 2])
    shadow = (lab[..., 0] < near[..., 0] + LIGHTER) & (tint < TINT)
    shadow = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, disc(1)) > 0   # single dark points are engraving
    gone, ring = ~piece, disc(1)
    for _ in range(reach):                                   # walk in from the outside, through shadow only
        grown = (cv2.dilate(gone.astype(np.uint8), ring) > 0) & (shadow | gone)
        if (grown == gone).all():
            break
        gone = grown
    gone &= piece
    if gone.sum() > 0.25 * piece.sum():
        return alpha, "too much would go, left alone"
    keep = piece & ~gone
    n, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8))      # crumbs that hung on the shadow only
    keep[np.isin(labels, [i for i in range(1, n) if stats[i, 4] < 0.00004 * keep.size])] = False
    taken = cv2.dilate((piece & ~keep).astype(np.uint8), disc(2)) > 0
    soft = np.clip((cv2.ximgproc.guidedFilter(im, (keep * 255).astype(np.uint8), 2, 60).astype(f32) - 60) * 255 / 140, 0, 255)
    new = np.where(taken, np.minimum(a, soft), a).astype(f32)
    smudge = (a <= 128) & shadow & ~keep & (cv2.dilate(taken.astype(np.uint8), disc(reach)) > 0)     # the faint rim of the same shadow
    new[smudge & (cv2.dilate(keep.astype(np.uint8), disc(1)) == 0)] = 0
    loss = cv2.resize(a.astype(f32) - new, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha - np.clip(loss, 0, 255), 0, 255).astype(np.uint8), f"removed {100 * (piece & ~keep).sum() / piece.sum():.1f}%"
