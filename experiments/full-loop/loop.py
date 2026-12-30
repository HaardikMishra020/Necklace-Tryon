"""Trial, now in the app as tryon/loop3d.py (R255); this copy shows how it was tested. the whole necklace round the 3D body, hidden only by what is in front of it. No neck points, no cut ends, nothing stretched.

    python experiments/full-loop/loop.py PERSON_FOLDER NECKLACE_FOLDER OUT_FOLDER

PERSON_FOLDER holds crop.png, layers.npz, person.json and body.npz as the app saves them. Beads: a closed string falls onto the body.
Stiff piece: moved as one, sized by its own neck opening. Light and shadow are the app's own (tryon/).
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True; sys.path.insert(0, str(ROOT / "tryon"))
import cv2, numpy as np
import place_necklace as pl, stones
from prepare_necklace import arc, resample, smooth

NECK = (3343, 1596)
DRAFT = "draft" in sys.argv         # quick: without light and shadow
SIZE = "body"           # how big the person is: the 3D body's own size, or "face" for the app's estimate from the face


class Body:
    """The 3D body in front of the portrait's camera (metres: right, down, away), and how far it is at every pixel."""

    def __init__(self, folder, person, body_mask, hair):
        z = np.load(Path(folder) / "body.npz"); self.faces = np.load(ROOT / "tryon/body_faces.npy")
        self.v = z["pred_vertices"].astype(float) + z["pred_cam_t"]; self.k = person["photo_width"] / z["size"][0]
        self.focal, self.half, self.at = float(z["focal"]), np.array(z["size"]) / 2, np.array(person["crop_at"], float)
        joints = z["pred_keypoints_3d"] + z["pred_cam_t"]
        self.corners = self.v[list(NECK)]; self.base = self.corners.mean(0); ears = joints[[3, 4]].mean(0)
        self.axis = (ears - self.base) / np.linalg.norm(ears - self.base)
        self.unit = 1.0 if SIZE == "body" else person["px_per_cm"] * 100 * self.base[2] / (self.focal * self.k)      # metres of the 3D body in one real metre: the app's size comes from the face
        self.moved = []; self.match(body_mask, hair, person["px_per_cm"]); self.n = self.normals()
        self.depth = self.distances(body_mask)
        edge = cv2.erode((body_mask > 0.5).astype(np.uint8), pl.disc(0.15 * person["px_per_cm"]))      # in_front makes the body that much bigger
        self.depth[(edge == 0) & (hair < 0.3)] = 9                                          # where the photo shows no body, nothing hides the piece

    def normals(self):
        n = np.zeros_like(self.v); t = self.v[self.faces]; fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        if (fn * (t.mean(1) - self.v.mean(0))).sum() < 0: fn = -fn
        for i in range(3): np.add.at(n, self.faces[:, i], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def match(self, mask, hair, ppc, rounds=6, most=2.0, wide=1.2):
        """Moves the 3D body's outline onto the photo's, along neck, slope and shoulders alike, in whatever direction the edge is off.
        Only what the photo shows counts: skin outside the 3D body proves the body is wider there; hair at the edge proves nothing.
        A hidden stretch keeps the 3D body's own shape. most: an edge further off than this many cm is another edge (a hand, a sleeve)."""
        z = min(1.0, 20 / ppc); unit = ppc * z; small = lambda m: cv2.resize(m.astype(np.float32), None, fx=z, fy=z, interpolation=cv2.INTER_AREA); pad = int(4 * unit)
        photo = cv2.copyMakeBorder((small(mask) > 0.5).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE); cover = cv2.dilate(cv2.copyMakeBorder((small(hair) > 0.3).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_REPLICATE), np.ones((2 * int(0.2 * unit) + 1,) * 2, np.uint8))
        tall, side = photo.shape; far = cv2.distanceTransform(1 - photo, cv2.DIST_L2, 5) - cv2.distanceTransform(photo, cv2.DIST_L2, 5); far = cv2.GaussianBlur(far, (0, 0), 0.15 * unit); gy, gx = np.gradient(far)
        flat = lambda: self.see(self.v) * z + pad; near = np.linalg.norm(self.v - self.base, axis=1) < 0.35; tri = self.faces[near[self.faces].all(1)]; first = flat(); top = (self.see((self.base + self.axis * 0.10)[None])[0, 1]) * z + pad
        for _ in range(rounds):
            o = flat(); m = np.zeros((tall, side), np.uint8)
            for q in np.round(o[tri] * 8).astype(np.int32): cv2.fillConvexPoly(m, q, 1, shift=3)
            c = np.vstack([k[:, 0] for k in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]); c = c[(c[:, 1] > top) & (c[:, 0] > pad) & (c[:, 0] < side - pad - 1) & (c[:, 1] < tall - pad - 1)][::2]
            if len(c) < 10: break
            x, y = c.T; off = far[y, x]; d = -off[:, None] * np.stack([gx[y, x], gy[y, x]], 1); there = np.round(c + d).astype(int).clip(0, [side - 1, tall - 1]); hid = (cover[there[:, 1], there[:, 0]] > 0) | (cover[y, x] > 0)
            ok = (np.abs(off) < most * unit) & ((off < 0) | ~hid); c, d = c[ok], d[ok]
            if not ok.any(): break
            v = np.flatnonzero(near); K = np.exp(-((o[v, None] - c[None]) ** 2).sum(-1) / (2 * (wide * unit) ** 2)); step = K @ d / (K.sum(1, keepdims=True) + 0.15 * wide * unit)
            move = o[v] + step - first[v]; l = np.linalg.norm(move, axis=1, keepdims=True); goal = first[v] + move * np.minimum(1, most * unit / np.maximum(l, 1e-9))
            self.v[v, :2] += (goal - o[v]) / z / (self.focal * self.k) * self.v[v, 2:]
        moved = np.linalg.norm(flat() - first, axis=1)[near] / unit; self.moved = [round(float(moved.max()), 2), round(float(np.percentile(moved, 90)), 2)]

    def see(self, p):
        return (p[..., :2] / p[..., 2:] * self.focal + self.half) * self.k - self.at

    def distances(self, mask):
        """The 3D body's distance per pixel, stretched by a few millimetres where the photo's own outline is wider."""
        tall, side = mask.shape; t = self.v[self.faces]; t = t[np.linalg.norm(t.mean(1) - self.base, axis=1) < 0.45]
        for _ in range(2): a, b, c = t[:, 0], t[:, 1], t[:, 2]; ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2; t = np.concatenate([np.stack(q, 1) for q in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        flat = self.see(t); z = t[..., 2].mean(1); out = np.full((tall, side), 9, np.float32)
        ok = np.flatnonzero((flat[..., 0].max(1) > 0) & (flat[..., 0].min(1) < side) & (flat[..., 1].max(1) > 0) & (flat[..., 1].min(1) < tall))
        for i in ok[np.argsort(-z[ok])]: cv2.fillConvexPoly(out, np.round(flat[i] * 8).astype(np.int32), float(z[i]), shift=3)
        self.mesh = out.copy(); have = np.where(out > 8, 0, out)
        for _ in range(60):                  # the depth of the body's edge goes on outwards, not that of its nearer front
            have = np.where(have == 0, cv2.dilate(have, np.ones((3, 3), np.uint8)), have)
        even = cv2.GaussianBlur(have, (0, 0), 8) / np.maximum(cv2.GaussianBlur((have > 0).astype(np.float32), (0, 0), 8), 1e-6)
        out = np.where((out > 8) & (mask > 0.5) & (have > 0), even, out)
        return out

    def skin(self, reach=0.26, step=0.004):
        """Points and outward directions all over the skin around the neck."""
        t = self.faces[np.linalg.norm(self.v[self.faces].mean(1) - self.base, axis=1) < reach]; p, n = self.v[t], self.n[t]
        many = int(np.ceil(np.percentile(np.linalg.norm(p[:, 1] - p[:, 0], axis=1), 98) / step)); P, N = [], []
        for i in range(many + 1):
            for j in range(many + 1 - i):
                w = np.array([i, j, many - i - j]) / many; P.append(np.tensordot(p, w, (1, 0))); N.append(np.tensordot(n, w, (1, 0)))
        P, N = np.vstack(P), np.vstack(N); _, one = np.unique(np.round(P / step).astype(int), axis=0, return_index=True)
        N = N[one]; return P[one].astype(np.float32), (N / np.linalg.norm(N, axis=1, keepdims=True)).astype(np.float32)


def fall(body, length, r, count=110, bar=0.0):
    """A closed, unstretchable string of this length round the neck, sunk under its own weight until the body holds it. r: how thick it is."""
    P, N = body.skin(); up = body.axis; side = body.corners[1] - body.corners[0]; side -= up * (side @ up); side /= np.linalg.norm(side); fore = np.cross(side, up)
    fore *= np.sign(-fore[2]) or 1; a = np.linspace(0, 2 * np.pi, count, endpoint=False); link = np.full((count, 1), length / count); light = np.ones((count, 1))
    if bar: link[-1] = bar; link[:-1] = (length - bar) / (count - 1); light[[0, -1]] = 0.04            # a pendant hangs between the last and the first point and pulls on both
    middle = body.base + up * 0.012; radius = length / (2 * np.pi)
    x = middle + radius * (np.sin(a)[:, None] * side + np.cos(a)[:, None] * fore); was = x.copy()
    pull = np.array([0, 1.0, 0]); steps = 900
    for i in range(steps):
        if i % 25 == 0:                      # only skin near the string can touch it
            low, high = x.min(0) - 0.03, x.max(0) + 0.03; ok = ((P > low) & (P < high)).all(1); p, n = P[ok], N[ok]
        slow = 1 - i / steps; go = x + 0.9 * (x - was) + pull * 0.0004 * max(slow, 0.02); was = x; x = go
        for _ in range(24):
            for half in (0, 1):              # every second link at a time
                k = np.arange(half, count, 2); m = (k + 1) % count; d = x[m] - x[k]; l = np.linalg.norm(d, axis=1, keepdims=True); c = d * (1 - link[k] / np.maximum(l, 1e-9)) / (light[k] + light[m]); x[k] += c * light[k]; x[m] -= c * light[m]
        f = x.astype(np.float32); at = ((f ** 2).sum(1)[:, None] + (p ** 2).sum(1)[None] - 2 * f @ p.T).argmin(1); gap = ((x - p[at]) * n[at]).sum(1); x = x + n[at] * np.clip(r - gap, 0, 0.004)[:, None]
    return x, float(np.linalg.norm(x - was, axis=1).max())


def beads(body, info, folder, person, length_cm):
    product = cv2.imread(str(folder / "product.png"), -1); line = np.array(info["line"], float); band = info["band_px"]
    scale = pl.place(info, person, length_cm)[2]; found = stones.made_of(product[..., 3], resample(line, 600), None, band)[0]          # the size the app gives it
    even = smooth(line, 900 * band / arc(line)[-1], 900); s = arc(even); spot = ((found[:, None, :2] - even[None]) ** 2).sum(-1).argmin(1); order = np.argsort(s[spot]); found, spot = found[order], spot[order]; t = s[spot]
    was = np.gradient(even, axis=0)[spot]; metre = lambda px: px * scale / (person["px_per_cm"] * 100) * body.unit      # photo points of the product to metres at the body
    ring, still = fall(body, length_cm / 100 * body.unit, metre(np.median(found[:, 2])))
    low = ring[:, 1].argmax(); ring = np.roll(ring, -low, 0); ring = ring if ring[len(ring) // 4, 0] > ring[-len(ring) // 4, 0] else np.roll(ring[::-1], 1, 0)
    path = np.vstack([ring, ring[:1]]); along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; total = along[-1]
    # the string of the photo, repeated in its own order until it closes
    mid = np.abs(t - s[even[:, 1].argmax()]).argmin(); r = metre(found[:, 2]); where, which = [0.0], [mid]
    ways = [w for w in range(2, len(t) // 2) ]; step = min(ways, key=lambda w: np.abs(found[w:, 2] - found[:-w, 2]).mean())
    for sign in (1, -1):
        i, at, rest = mid, 0.0, total / 2
        while True:
            j = i + sign
            if not 0 <= j < len(t): j -= sign * step
            real = i + sign == j; at += metre(abs(t[j] - t[i])) if real else metre(found[i, 2] + found[j, 2]) * 1.02
            if at > rest - (0 if sign > 0 else r[j]): break
            where.append(sign * at); which.append(j); i = j
    where, which = np.array(where) % total, np.array(which); centre = np.stack([np.interp(where, along, path[:, c]) for c in range(3)], 1); ahead = np.stack([np.interp((where + 0.004) % total, along, path[:, c]) for c in range(3)], 1)
    c2, a2 = body.see(centre), body.see(ahead); turn = np.arctan2(*(a2 - c2).T[::-1]) - np.arctan2(was[which, 1], was[which, 0])
    tall, side = body.depth.shape; S = int(np.clip(np.ceil(60 / person["px_per_cm"]), 2, 5)); colour, cover = np.zeros((tall * S, side * S, 3), np.float32), np.zeros((tall * S, side * S), np.float32); deep = cv2.resize(body.depth, (side * S, tall * S), interpolation=cv2.INTER_LINEAR)
    whose = stones.owner(np.argwhere(product[..., 3] >= 0)[:, ::-1], found).reshape(product.shape[:2]); zoom = body.focal * body.k / centre[:, 2] * metre(1.0) * S
    for b in np.argsort(-centre[:, 2]):
        (x, y, rp), R = found[which[b]], r[which[b]]; g, w = zoom[b], int(np.ceil(rp * 1.25 * zoom[b])) + 2; X, Y = np.round(c2[b] * S).astype(int)
        if not (w < X < side * S - w and w < Y < tall * S - w): continue
        co, si = np.cos(turn[b]) / g, np.sin(turn[b]) / g; gy, gx = np.mgrid[-w:w + 1, -w:w + 1].astype(np.float32); u, v = x + co * gx + si * gy, y - si * gx + co * gy
        mm = lambda im, how=cv2.INTER_LINEAR: cv2.remap(cv2.GaussianBlur(im, (0, 0), max(0.35 / g, 0.3)) if how == cv2.INTER_LINEAR else im, u.astype(np.float32), v.astype(np.float32), how, borderValue=0)
        own = (whose == which[b]).astype(np.float32) * product[..., 3] / 255; a = np.clip(mm(own), 0, 1); rgb = mm(product[..., :3].astype(np.float32) * own[..., None]) / np.maximum(a, 1e-3)[..., None]
        front = centre[b, 2] - np.sqrt(np.maximum(R ** 2 - (gx ** 2 + gy ** 2) / (S * body.focal * body.k / centre[b, 2]) ** 2, 0)); box = np.s_[Y - w:Y + w + 1, X - w:X + w + 1]
        a = a * np.clip((deep[box] - front) / 0.001 + 0.5, 0, 1); colour[box] = colour[box] * (1 - a[..., None]) + rgb * a[..., None]; cover[box] = cover[box] * (1 - a) + a
    a = cv2.resize(cover, (side, tall), interpolation=cv2.INTER_AREA)
    return cv2.resize(colour, (side, tall), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-3)[..., None], a, scale, body.see(ring), {"beads": len(which), "moving_mm": round(still * 1000, 2), "string_cm": round(total / body.unit * 100, 1), "neck_moved_cm": body.moved, "in_front_cm": round(float(np.linalg.norm(np.diff(path, axis=0), axis=1)[(centre_seen := body.see(path[:-1]), body.mesh[np.clip(centre_seen[:, 1].astype(int), 0, tall - 1), np.clip(centre_seen[:, 0].astype(int), 0, side - 1)] > path[:-1, 2] - 0.01)[1]].sum() / body.unit * 100), 1), "body_unit": round(body.unit, 3)}


def hanging(body, info, folder, person, length_cm):
    """A chain with a pendant: the weight pulls the string into its shape, the pendant hangs from it as one solid, upright piece."""
    product = cv2.imread(str(folder / "product.png"), -1); line = np.array(info["line"], float); band = info["band_px"]; H, W = product.shape[:2]; al = product[..., 3].astype(np.float32) / 255
    scale = pl.place(info, person, length_cm)[2]; metre = lambda px: px * scale / (person["px_per_cm"] * 100) * body.unit; src = smooth(line, 5, 1200); s = arc(src); i, j = (int(v * 1199) for v in info["pendant"])
    ys, xs = np.nonzero(product[..., 3] > 60); q = np.c_[xs, ys].astype(np.float32); near = np.concatenate([((g[:, None] - src[None, ::3]) ** 2).sum(-1).argmin(1) * 3 for g in np.array_split(q, len(q) // 20000 + 1)])
    side_n = pl.normals(src, np.array(info["centre"])); d = ((q - src[near]) * side_n[near]).sum(1); solid = ((near > i) & (near < j)) | ((np.abs(s[near] - (s[i] + s[j]) / 2) < 1.6 * (s[j] - s[i]) + 2 * band) & (d > 1.2 * band))
    piece = np.zeros((H, W), np.float32); piece[ys[solid], xs[solid]] = al[ys[solid], xs[solid]]; chain = al * (piece == 0); a0, b0 = src[i], src[j]; bar = max(metre(np.linalg.norm(b0 - a0)), 0.002)
    ring, still = fall(body, length_cm / 100 * body.unit, max(metre(band) / 2, 0.001), bar=bar); ends = [ring[0], ring[-1]]; way = [ring, ring[::-1]]
    if ends[0][0] > ends[1][0]: way = way[::-1]
    tall, side = body.depth.shape; S = int(np.clip(np.ceil(60 / person["px_per_cm"]), 2, 5)); deep = cv2.resize(body.depth, (side * S, tall * S), interpolation=cv2.INTER_LINEAR); total, weight = np.zeros((tall * S * side * S, 3), np.float64), np.zeros(tall * S * side * S); added = np.zeros_like(weight)
    soft = lambda z: max(0.4 / z, 0.3)
    for k, path in enumerate(way):           # one half of the chain after the other, from the pendant to the back of the neck
        path = path[:len(path) // 2 + 1]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; zoom = metre(1) * body.focal * body.k * S / path[:, 2].mean(); fine = np.arange(0, t[-1], metre(1) * 0.45 / zoom); P = np.stack([np.interp(fine, t, path[:, c]) for c in range(3)], 1); P = np.stack([cv2.GaussianBlur(P[:, c:c + 1], (0, 0), sigmaX=0.1, sigmaY=max(0.004 / (fine[1] - fine[0]), 0.5), borderType=cv2.BORDER_REPLICATE)[:, 0] for c in range(3)], 1)
        c2 = body.see(P) * S; v = np.gradient(c2, axis=0); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); have = (s[i] if k == 0 else s[-1] - s[j]) - 0.6 * band; u = fine / metre(1); fold = np.abs((u + have) % (2 * have) - have); u = np.where(u < have, u, fold)      # a chain the photo cuts goes on with its own links
        at = s[i] - u if k == 0 else s[j] + u; c0 = np.stack([np.interp(at, s, src[:, c]) for c in (0, 1)], 1); n0 = np.stack([np.interp(at, s, side_n[:, c]) for c in (0, 1)], 1); n2 = np.stack([-v[:, 1], v[:, 0]], 1); n2 *= np.sign((n2 * (0, 1)).sum(1, keepdims=True) + 1e-9)
        clear = np.clip((deep[np.clip(c2[:, 1].astype(int), 0, tall * S - 1), np.clip(c2[:, 0].astype(int), 0, side * S - 1)] - P[:, 2] + 0.004) / 0.002, 0, 1); big = [cv2.GaussianBlur(m, (0, 0), soft(zoom)) for m in (chain, product[..., :3].astype(np.float32) * chain[..., None])]
        for e in np.arange(-3 * band, 3 * band, 0.45 / zoom):      # the traced line is not exactly on a thin chain
            g = (c0 + n0 * e).astype(np.float32); o = np.round(c2 + n2 * e * zoom).astype(int); ok = (o >= 0).all(1) & (o[:, 0] < side * S) & (o[:, 1] < tall * S); gu, gv = g[:, :1].copy(), g[:, 1:].copy(); aa = cv2.remap(big[0], gu, gv, cv2.INTER_LINEAR).reshape(-1) * clear; cc = cv2.remap(big[1], gu, gv, cv2.INTER_LINEAR).reshape(-1, 3) * clear[:, None]
            f = o[ok, 1] * side * S + o[ok, 0]; np.add.at(total, f, cc[ok]); np.maximum.at(weight, f, aa[ok]); np.add.at(added, f, aa[ok])
    rgb = (total / np.maximum(added, 1e-6)[:, None]).reshape(tall * S, side * S, 3).astype(np.float32); cover = weight.reshape(tall * S, side * S).astype(np.float32)
    # the pendant: turned with the chest under it, never bent
    hold = (ends[0] + ends[1]) / 2; Pt, N = body.skin(); close = np.linalg.norm(Pt - hold - (0, 0.02, 0), axis=1) < 0.03; n = N[close].mean(0) if close.any() else np.array([0, 0, -1.0]); narrow = float(np.clip(abs(n[2]) / max(np.hypot(n[0], n[2]), 1e-6), 0.6, 1)); zoom = metre(1) * body.focal * body.k * S / hold[2]; c, h0 = body.see(hold) * S, (a0 + b0) / 2
    M = np.float32([[zoom * narrow, 0, c[0] - h0[0] * zoom * narrow], [0, zoom, c[1] - h0[1] * zoom]]); low = soft(zoom) if zoom < 1 else 0.3; warp = lambda m: cv2.warpAffine(cv2.GaussianBlur(m, (0, 0), low), M, (side * S, tall * S), flags=cv2.INTER_LINEAR)
    pa = np.clip(warp(piece), 0, 1); pc = warp(product[..., :3].astype(np.float32) * piece[..., None]); rgb = rgb * (cover * (1 - pa))[..., None] + pc; cover = cover * (1 - pa) + pa; a = cv2.resize(cover, (side, tall), interpolation=cv2.INTER_AREA)
    return cv2.resize(rgb, (side, tall), interpolation=cv2.INTER_AREA) / np.maximum(a, 1e-3)[..., None], a, scale, body.see(ring), {"moving_mm": round(still * 1000, 2), "string_cm": round(float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum() / body.unit * 100), 1), "pendant_narrowed": round(narrow, 2), "neck_moved_cm": body.moved}


def finish(folder, necklace, out, length_cm=pl.LENGTH_CM):
    """Draw the piece and give it the app's own light and shadow."""
    folder, necklace = Path(folder), Path(necklace); person, info = json.loads((folder / "person.json").read_text()), json.loads((necklace / "necklace.json").read_text())
    crop, layers = cv2.imread(str(folder / "crop.png")), pl.layers_of(folder); hair, mask = pl.in_front(crop, layers, person["px_per_cm"]); body = Body(folder, person, mask, hair); began = time.time()
    if info["kind"] == "flexible": colour, a, scale, line, said = (hanging if info["pendant"] else beads)(body, info, necklace, person, length_cm)
    else:
        import collar; colour, a, scale, line, said = collar.stiff(body, info, necklace, person, length_cm)
    said["seconds_placing"] = round(time.time() - began, 1); old_draw, old_front = pl.draw, pl.in_front; drawn = []
    curve = np.vstack([[0, -9999], line[np.argsort(line[:, 0])], [a.shape[1], -9999]])

    def draw(*_, **__): drawn.append(1); return colour, a, curve, scale, (np.full(a.shape, -1), np.zeros(0))
    def in_front(*args):
        h, b = old_front(*args); return (h, np.maximum(b, a > 0.02).astype(b.dtype)) if drawn else (h, b)      # it may stand out above the shoulder's outline
    pl.draw, pl.in_front = draw, in_front
    try: pl.wear(folder, necklace, out, length_cm, None if DRAFT else "model")
    finally: pl.draw, pl.in_front = old_draw, old_front
    return said


if __name__ == "__main__":
    SIZE = "face" if "face" in sys.argv else SIZE; print(json.dumps(finish(*sys.argv[1:4], float(next((a[3:] for a in sys.argv if a.startswith('cm=')), pl.LENGTH_CM)))))
