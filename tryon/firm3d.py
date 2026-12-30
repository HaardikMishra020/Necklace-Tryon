"""A stiff piece placed as one. Its neck line is a closed ring of a real length that falls round the neck like a string of beads: where that ring
comes to rest gives the piece its size, height and tilt. The piece hangs from it as one firm sheet that bends gently and never follows
every hollow of the skin. What the photo shows beyond the ring's widest points runs round the back; the neck hides it."""
import cv2, numpy as np
import collar3d
from prepare_necklace import arc, normals, resample, smooth

CLEAR = 0.002           # m it rests above the skin


def neck_line(info, alpha):
    """Upright turn of the piece in its photo, and the inner edge of its band from left to right, in upright photo points."""
    spin = collar3d.upright(alpha)[0]; line = smooth(np.array(info["line"], float), 8, 400); n = normals(line, np.array(info["centre"])); edge = (line - n * info["band_px"] / 2) @ spin.T
    return spin, edge if edge[0, 0] < edge[-1, 0] else edge[::-1]


def settle(body, length):
    """The ring at rest. One too short to close round this neck gets a longer chain at the back."""
    from loop3d import fall
    for _ in range(12):
        ring, still = fall(body, length * body.unit, 0.003); now = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum() / body.unit
        if now < 1.015 * length: break
        length *= 1.04
    return ring, length, still


def sheet(p, z, weight):
    """A firm sheet through these points: it may curve round the body and lean, in one gentle sweep."""
    k = 0.08; t = lambda x, y: np.stack([np.ones_like(x), x / k, y / k, (x / k) ** 2, x * y / k ** 2, (y / k) ** 2, x ** 2 * y / k ** 3], -1); w = np.sqrt(weight)[:, None]
    c = np.linalg.lstsq(np.vstack([t(p[:, 0], p[:, 1]) * w, 0.05 * np.sqrt(weight.sum()) * np.diag([0, 0.3, 0, 0, 1, 1, 1])]), np.r_[z * w[:, 0], np.zeros(7)], rcond=None)[0]
    return lambda x, y: t(x, y) @ c


def look(g, m, p):
    """Reads the map m, given at the turned photo grid g, at upright photo points p."""
    o, a, b = g[0, 0], g[0, 1] - g[0, 0], g[1, 0] - g[0, 0]; q = (p - o) @ np.linalg.inv(np.stack([a, b]))
    return cv2.remap(m.astype(np.float32), q[:, :1].astype(np.float32).copy(), q[:, 1:].astype(np.float32).copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)


def turn(body, axes, edge, size, ring, l, r, g, shown, sheet_at, lift):
    """The sides of the piece lie on the shoulder: every stone keeps its distance from the neck line, and the way it points turns with the body under it.
    Seen from the front the sheet stays as it is; towards the sides it gives way to this, and round the back the neck line follows the ring."""
    n = len(edge); u = arc(edge) * size; il, ir = int(edge[:, 0].argmin()), int(edge[:, 0].argmax()); K = np.zeros((n, 3))
    K[il:ir + 1] = np.stack([look(g, sheet_at[..., c], edge[il:ir + 1]) for c in range(3)], 1)
    for i, side, some in ((il, l, range(0, il)), (ir, r, range(ir + 1, n))):       # beyond the widest points: along the ring, backwards
        k = int(np.linalg.norm(ring - side, axis=1).argmin()); one, two = np.roll(ring, -k, 0), np.roll(ring[::-1], k + 1, 0); path = one if one[5, 2] < two[5, 2] else two; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        for j in some: K[j] = [np.interp(abs(u[j] - u[i]), t, path[:, c]) for c in range(3)] + (K[i] - side)
    K = np.stack([cv2.GaussianBlur(np.pad(K[:, c], 60, mode="reflect", reflect_type="odd")[:, None], (0, 0), sigmaX=0.1, sigmaY=8)[60:-60, 0] for c in range(3)], 1)
    along = np.gradient(K, axis=0); along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9); out = np.stack([-along[:, 2], np.zeros(n), along[:, 0]], 1); out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    if out[(il + ir) // 2, 2] < 0: out = -out
    # how steeply the body falls away from the neck line, measured on the skin, one angle for each place along it
    skin = (body.skin()[0] - body.base) @ axes.T; far = np.arange(0.010, 0.051, 0.008); places = np.arange(0, n, 10); fall = []
    for j in places:
        d, w = [], []
        for e in far:
            q = K[j] + out[j] * e; near = (np.hypot(skin[:, 0] - q[0], skin[:, 2] - q[2]) < 0.006) & (skin[:, 1] > q[1] - 0.015)
            if near.any(): d.append(skin[near, 1].min() - q[1]); w.append(e)
        fall.append(np.arctan2(np.dot(d, w), np.dot(w, w)) if len(d) > 2 else np.nan)
    fall = np.array(fall); ok = np.isfinite(fall); fall = np.interp(np.arange(n), places[ok], np.clip(fall[ok], 0, 1.4)) if ok.any() else np.full(n, 0.5); fall = cv2.GaussianBlur(fall[:, None], (0, 0), sigmaX=0.1, sigmaY=0.035 / (u[-1] / n), borderType=cv2.BORDER_REPLICATE)[:, 0]      # a firm piece twists only gently: over 3.5 cm
    way = np.cos(fall)[:, None] * out + np.sin(fall)[:, None] * np.array([0, 1.0, 0]); facing = np.degrees(np.arccos(np.clip(out[:, 2], -1, 1))); share = np.clip((facing - 20) / 65, 0, 1); share = share * share * (3 - 2 * share); share[:il] = share[ir + 1:] = 1
    # every point of the photo: its nearest place on the neck line, and how far out from it
    tan = np.gradient(edge, axis=0); step = np.linalg.norm(tan, axis=1); tan /= step[:, None]; nor = np.stack([tan[:, 1], -tan[:, 0]], 1); nor = nor if nor[(il + ir) // 2, 1] > 0 else -nor
    at = np.argwhere(cv2.dilate(shown.astype(np.uint8), np.ones((5, 5))) > 0); q = g[at[:, 0], at[:, 1]].astype(np.float32); e32 = edge.astype(np.float32); k = np.concatenate([((c[:, None] - e32[None]) ** 2).sum(-1).argmin(1) for c in np.array_split(q, len(q) // 20000 + 1)])
    d = q - edge[k]; t = (d * tan[k]).sum(1); e = (d * nor[k]).sum(1) * size; f = np.clip(k + t / step[k], 0, n - 1); rest = (k + t / step[k] - f) * step[k] * size; get = lambda m: np.stack([np.interp(f, np.arange(n), m[:, c]) for c in range(m.shape[1])], 1)
    turned = get(K) + get(way) * e[:, None] + get(along) * rest[:, None] - np.array([0, lift * 0.5, 0]); w = get(share[:, None]); new = sheet_at.copy(); new[at[:, 0], at[:, 1]] = (1 - w) * sheet_at[at[:, 0], at[:, 1]] + w * turned
    return np.moveaxis(new, -1, 0)


def stiff(body, info, folder, person, length_cm=38.0):
    product = cv2.imread(str(folder / "product.png"), -1); alpha = product[..., 3]; spin, edge = neck_line(info, alpha); tall, side = body.depth.shape; H, W = alpha.shape
    # square to the person: across the shoulders, down as in the photo, and out towards the viewer
    X = body.corners[1] - body.corners[0]; X /= np.linalg.norm(X); Y = np.array([0, 1.0, 0]); Y -= X * (Y @ X); Y /= np.linalg.norm(Y); Z = np.cross(X, Y); Z *= -np.sign(Z[2]) or 1
    axes = np.stack([X, Y, Z]); ring3, length, still = settle(body, length_cm / 100); ring = (ring3 - body.base) @ axes.T; l, r = ring[ring[:, 0].argmin()], ring[ring[:, 0].argmax()]; wide = r[0] - l[0]
    ahead = ring[ring[:, 2] > np.interp(ring[:, 0], [l[0], r[0]], [l[2], r[2]])]; ahead = ahead[ahead[:, 0].argsort()]; behind = ring[ring[:, 2].argmin()]; sides = (l + r) / 2; low = ahead[np.abs(ahead[:, 0] - sides[0]) < 0.25 * wide]; low = low[low[:, 1].argmax()]
    rise = float(np.clip((sides[1] - behind[1]) / max(np.hypot(sides[1] - behind[1], sides[2] - behind[2]), 1e-6), -0.9, 0.9))
    # the photo's neck line: its widest points are the ring's sides, its lowest is the ring's front
    tl, tr = edge[edge[:, 0].argmin()], edge[edge[:, 0].argmax()]; size = wide / (tr[0] - tl[0]); inner = edge[(edge[:, 0] > tl[0] + 0.25 * (tr[0] - tl[0])) & (edge[:, 0] < tr[0] - 0.25 * (tr[0] - tl[0]))]; bottom = inner[:, 1].max(); drop = (bottom - (tl[1] + tr[1]) / 2) * size
    press = float(np.clip((low[1] - sides[1]) / max(drop, 1e-3), 0.3, 1.2))      # a piece photographed lying flat shows its neck line longer than one seen from the front
    gx, gy = np.meshgrid(np.arange(0, W, 2.0), np.arange(0, H, 2.0)); g = np.stack([gx, gy], -1) @ spin.T; x = (g[..., 0] - tl[0]) * size + l[0]; high = np.clip((g[..., 0] - tl[0]) / (tr[0] - tl[0]), 0, 1); top = tl[1] + (tr[1] - tl[1]) * high
    lean = (r[1] - l[1]) * (high - 0.5); down = (g[..., 1] - bottom) * size
    # the skin under it, seen square
    flat = (body.v - body.base) @ axes.T; tri = flat[body.faces]; mid = tri.mean(1); step = 0.002; n = 260; at = lambda p: p[..., :2] / step + (n / 2, n / 2 - 40); front = np.full((n, n), -9, np.float32)
    up = (body.v - body.base) @ body.axis; r2 = np.linalg.norm(body.v - body.base - up[:, None] * body.axis, axis=1); neck = ~((up > 0.02) & (r2 > 0.085)) & (up < 0.095); use = neck[body.faces].all(1) & (np.abs(mid) < 0.25).all(1)      # the jaw is not neck
    for i in np.argsort(mid[use][:, 2]): cv2.fillConvexPoly(front, np.round(at(tri[use][i]) * 8).astype(np.int32), float(mid[use][i, 2]), shift=3)
    shown = cv2.dilate(alpha, np.ones((5, 5)))[::2, ::2][:gx.shape[0], :gx.shape[1]] > 110; est = np.where(down < 0, down * press, down * 0.9) + low[1] + lean; pick = shown & (g[..., 1] >= top); q = np.stack([x[pick], est[pick]], 1)[::37]
    c = np.round(at(q)).astype(int); ok = ((c >= 0) & (c < n)).all(1); q, c = q[ok], c[ok]; z = front[c[:, 1], c[:, 0]]; q, z = q[z > -8], z[z > -8]
    p = np.vstack([q, ahead[:, :2]]); zz = np.r_[z, ahead[:, 2]]; ww = np.r_[np.ones(len(q)), np.full(len(ahead), len(q) / len(ahead))]; firm = sheet(p, zz, ww); lift = max(float(np.percentile(z - firm(q[:, 0], q[:, 1]), 90)), 0) + CLEAR
    # lengths down the front stay true: the chest slopes, so a step along the piece is a smaller step down
    d = np.arange(0, 0.40, step); col = firm(np.full(len(d), low[0]), low[1] + d); walked = np.r_[0, np.cumsum(np.hypot(step, np.diff(col)))]
    y = np.where(down < 0, down * press, np.interp(down, walked, d)) + low[1] + lean; z = firm(x, y) + lift; over = np.maximum(top - g[..., 1], 0) * size       # beyond the widest points: round the back
    ty = (top - bottom) * size * press + low[1] + lean; y = np.where(over > 0, ty - over * rise, y); z = np.where(over > 0, firm(x, ty) + lift - over * np.sqrt(1 - rise ** 2), z)
    x, y, z = turn(body, axes, edge, size, ring, l, r, g, shown, np.stack([x, y, z], -1), lift)
    P = body.base + x[..., None] * X + y[..., None] * Y + z[..., None] * Z; uv = body.see(P); S = int(np.clip(np.ceil(60 / person["px_per_cm"]), 2, 5)); source, near = np.full((tall * S, side * S, 2), -1, np.float32), np.full((tall * S, side * S), 9, np.float32)
    a, b = uv[:-1, :-1], uv[1:, 1:]; use = np.argwhere(cv2.dilate(alpha, np.ones((5, 5)))[1::2, 1::2][:gx.shape[0] - 1, :gx.shape[1] - 1] > 0)
    for i, j in use:                         # small patches are nearly flat: inside each, straight lines stay straight
        (u0, v0), (u1, v1) = uv[i, j] * S, uv[i + 1, j + 1] * S; xa, xb, ya, yb = int(np.floor(min(u0, u1))), int(np.ceil(max(u0, u1))) + 1, int(np.floor(min(v0, v1))), int(np.ceil(max(v0, v1))) + 1
        if xa < 0 or ya < 0 or xb > side * S or yb > tall * S: continue
        ex, ey = uv[i, j + 1] * S - (u0, v0), uv[i + 1, j] * S - (u0, v0); det = ex[0] * ey[1] - ex[1] * ey[0]
        if abs(det) < 1e-6: continue
        yy, xx = np.mgrid[ya:yb, xa:xb]; s, t = ((xx - u0) * ey[1] - (yy - v0) * ey[0]) / det, ((yy - v0) * ex[0] - (xx - u0) * ex[1]) / det; ok = (s > -0.05) & (s < 1.05) & (t > -0.05) & (t < 1.05) & (P[i, j, 2] < near[ya:yb, xa:xb])
        source[ya:yb, xa:xb][ok] = np.stack([gx[i, j] + 2 * s, gy[i, j] + 2 * t], -1)[ok]; near[ya:yb, xa:xb][ok] = P[i, j, 2]
    zoom = size / P[..., 2].mean() * body.focal * body.k * S; soft = max(0.4 / zoom, 0.3) if zoom < 1 else 0.3; al = cv2.GaussianBlur(alpha.astype(np.float32) / 255, (0, 0), soft); col = cv2.GaussianBlur(product[..., :3].astype(np.float32) * (alpha[..., None] / 255.0).astype(np.float32), (0, 0), soft)
    A, C = (cv2.remap(i, source[..., 0], source[..., 1], cv2.INTER_CUBIC, borderValue=0) for i in (al, col)); deep = cv2.resize(body.depth, (side * S, tall * S), interpolation=cv2.INTER_LINEAR)
    A = np.clip(A, 0, 1)
    hide = np.clip((deep - near + 0.012) / 0.003, 0, 1); C *= hide[..., None]; A *= hide      # the far side goes behind the neck
    a = cv2.resize(A, (side, tall), interpolation=cv2.INTER_AREA); c3 = cv2.resize(C, (side, tall), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-3)[..., None]
    ends = body.see(body.base + np.stack([l, r]) @ axes); mid = np.array([[ends[:, 0].mean(), np.flatnonzero(a[:, int(np.clip(ends[:, 0].mean(), 0, side - 1))] > 0.5).min(initial=tall - 1)]])
    return np.clip(c3, 0, 255), a, size * body.focal * body.k / body.base[2], np.vstack([ends, mid]), {"lowest": float(uv[shown][:, 1].max()), "width_cm": round(float(np.ptp((np.argwhere(alpha > 110)[:, ::-1] @ spin.T)[:, 0]) * size / body.unit * 100), 1), "ring_cm": round(length * 100, 1), "ring_wide_cm": round(wide / body.unit * 100, 1), "press": round(press, 2), "rise": round(rise, 2), "lift_mm": round(lift * 1000, 1), "neck_moved_cm": body.moved}
