"""A chain that the product photo cuts off: how wide its pendant is in the photo, and more chain made from its own links."""
import cv2
import numpy as np

f32 = np.float32


def pendant_px(alpha, line, share, band):
    """Width of the pendant in photo pixels: everything that hangs off the chain's line, or lies between the two points where the chain meets it."""
    k = max(1, max(alpha.shape) // 600)                          # a large photo is measured on every k-th pixel
    alpha, line, band = alpha[::k, ::k], np.asarray(line) / k, band / k
    ys, xs = np.nonzero(alpha > 128)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    fine = np.linspace(0, s[-1], 600)
    path = np.c_[np.interp(fine, s, line[:, 0]), np.interp(fine, s, line[:, 1])]
    far, at = np.empty(len(xs)), np.empty(len(xs), int)
    for i in range(0, len(xs), 20000):
        d = ((np.c_[xs, ys][i:i + 20000, None] - path[None]) ** 2).sum(-1)
        at[i:i + 20000], far[i:i + 20000] = d.argmin(1), np.sqrt(d.min(1))
    part = ((at / 599 > share[0]) & (at / 599 < share[1])) | (far > 1.2 * band)
    mask = np.zeros(alpha.shape, np.uint8)
    mask[ys[part], xs[part]] = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    return float(stats[1 + int(np.argmax(stats[1:, 4])), 2]) * k if count > 1 else 0.0


def repeat(strip, start, stop):
    """How far along the chain its look repeats: the longest stretch whose far end looks like its beginning."""
    w = max(6, int(0.8 * strip.shape[0]))
    look = strip.astype(f32) / 255
    look = look[..., :3] * look[..., 3:]
    first = look[:, start:start + w]
    ways = np.arange(max(w, (stop - start) // 3), stop - start - w)
    if len(ways) == 0:
        return None
    miss = np.array([np.abs(look[:, start + t:start + t + w] - first).mean() for t in ways])
    return int(ways[np.flatnonzero(miss < miss.min() * 1.1 + 1e-6)[-1]])


def lengthen(product, height, line, share, band, need):
    """Adds `need` pixels of chain at each end. Returns the larger pictures, the line, the pendant's place on it, and how far everything moved."""
    from prepare_necklace import arc, resample, smooth
    total = arc(line)[-1]
    fine = smooth(resample(line, max(int(total), 50)), 3, max(int(total), 50))       # one point for each pixel
    reach, skip = int(np.ceil(1.3 * band)) + 2, int(2 * band) + 3                     # the cut-out is soft where the photo ends: start a little inside
    made, rays = [], []
    for side in (0, 1):
        way = fine if side == 0 else fine[::-1]
        stop = int((share[0] if side == 0 else 1 - share[1]) * len(way) - 2 * band)
        along = np.gradient(way, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        across = np.c_[-along[:, 1], along[:, 0]]
        off = np.arange(-reach, reach + 1)
        grid = way[None] + across[None] * off[:, None, None]
        strip = cv2.remap(product, grid[..., 0].astype(f32), grid[..., 1].astype(f32), cv2.INTER_CUBIC, borderValue=0)
        deep = cv2.remap(height, grid[..., 0].astype(f32), grid[..., 1].astype(f32), cv2.INTER_LINEAR, borderValue=0)
        step = repeat(strip, skip, stop)
        if step is None:
            return None                      # too little chain to copy from
        a = way[skip]
        out = way[skip] - way[min(skip + int(4 * band), stop)]
        out[0] = min(out[0], 0) if side == 0 else max(out[0], 0)                      # the two new parts must not cross
        out /= np.linalg.norm(out)
        made.append((strip, deep, step)); rays.append((a, out, across[skip]))
    ends = np.array([a + out * (need + skip) for a, out, _ in rays])
    low = np.floor(np.minimum(ends.min(0), 0) - 2 * reach).astype(int)
    high = np.ceil(np.maximum(ends.max(0), product.shape[1::-1]) + 2 * reach).astype(int)
    w, h = high - low
    big, tall = np.zeros((h, w, 4), np.uint8), np.zeros((h, w), f32)
    x0, y0 = -low
    big[y0:y0 + product.shape[0], x0:x0 + product.shape[1]] = product
    tall[y0:y0 + product.shape[0], x0:x0 + product.shape[1]] = height
    for (a, out, across), (strip, deep, step) in zip(rays, made):
        a = a - low
        n = np.array([out[1], -out[0]])                                               # same hand as `across`, whose chain runs the other way
        n = n if n @ across > 0 else -n
        far = a + out * (need + skip)
        box = np.floor(np.minimum(a, far) - 2 * reach).astype(int).clip(0), np.ceil(np.maximum(a, far) + 2 * reach).astype(int)
        gy, gx = np.mgrid[box[0][1]:min(box[1][1], h), box[0][0]:min(box[1][0], w)]
        rel = np.stack([gx, gy], -1) - a
        t, d = rel @ out, rel @ n
        here = (t > 0) & (t < need + skip) & (np.abs(d) < reach)
        u = skip + np.mod(-t, step)
        new = cv2.remap(strip, u.astype(f32), (d + reach).astype(f32), cv2.INTER_CUBIC)
        up = cv2.remap(deep, u.astype(f32), (d + reach).astype(f32), cv2.INTER_LINEAR)
        view, rise = big[gy[0, 0]:gy[-1, 0] + 1, gx[0, 0]:gx[0, -1] + 1], tall[gy[0, 0]:gy[-1, 0] + 1, gx[0, 0]:gx[0, -1] + 1]
        view[here], rise[here] = new[here], up[here]
        old = (t > 0) & ~here & (t < 1.5 * skip) & (np.abs(d) < 3 * reach)           # what is left of the soft cut end
        view[old], rise[old] = 0, 0
    middle = fine[skip:len(fine) - skip]
    line = np.vstack([ends[:1], middle, ends[1:]]) - low
    s = arc(line)
    at = [(s[1] + (v * (len(fine) - 1) - skip) * total / (len(fine) - 1)) / s[-1] for v in share]
    line = resample(line, max(int(s[-1] / 4), 100))
    return big, tall, line, at, -low
