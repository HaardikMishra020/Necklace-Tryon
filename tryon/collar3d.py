"""Lays a stiff necklace on the 3D chest and photographs it with the portrait's own camera, so it turns, tilts and narrows with the body.

The product photo shows the piece from the front. Seen square to the chest, it must look the same; its depth comes from the chest under it.
"""
import cv2
import numpy as np

NECK = (3343, 1596)                                      # the neck-shoulder corners, picture left and right: same surface points on every body
MIDDLE = [*range(2852, 2856), *range(5681, 5715)]        # the middle line of the chest
PAST, CLEAR = 0.3, 0.2                                   # cm: ends this far past the corners; the piece rests this far above the skin


def upright(alpha, reach=21):
    """How far the piece is rotated in its photo (degrees) and where its middle is: the turn at which it best matches its own mirror image.

    reach: how far from upright to look, in degrees; 90 looks everywhere, but cannot tell upright from upside down."""
    k = 160 / max(alpha.shape)
    ys, xs = np.nonzero(cv2.resize(alpha, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 90)
    p = np.c_[xs, ys].astype(float); mid = p.mean(0); p -= mid
    best = (-1, 0.0, 0.0)
    for step, span in ((3.0, reach), (1.0, 3), (0.25, 1)):
        for t in best[1] + np.arange(-span, span + 1e-6, step):
            c, s = np.cos(np.radians(t)), np.sin(np.radians(t))
            q = p @ np.array([[c, -s], [s, c]]).T
            grid = np.zeros((400, 400), np.uint8); at = np.round(q + 200).astype(int); grid[at[:, 1], at[:, 0]] = 1
            grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
            for x in np.arange(-6, 6.5, 0.5) + (q[:, 0].min() + q[:, 0].max()) / 2:
                m = np.round(2 * (200 + x) - (q[:, 0] + 200)).astype(int); ok = (m >= 0) & (m < 400)
                hit = grid[at[ok, 1], m[ok]].sum() / len(q)
                if hit > best[0] + 1e-9:
                    best = (hit, t, x)
    hit, t, x = best
    c, s = np.cos(np.radians(t)), np.sin(np.radians(t)); spin = np.array([[c, -s], [s, c]])
    return spin, float((spin @ mid)[0] / k + x / k), float(t), float(hit)


class Chest:
    """The chest's surface as seen square to it: right across the picture, down, and out towards the viewer; in metres."""

    def __init__(self, body, faces):
        v = body["pred_vertices"].astype(float) + body["pred_cam_t"]
        self.v, self.faces, self.focal, self.size = v, faces, float(body["focal"]), body["size"]
        left, right = v[list(NECK)]
        middle = v[MIDDLE]
        middle = middle[np.argsort(middle @ self.down(body))]
        self.x = (right - left) / np.linalg.norm(right - left)
        hollow = middle[0]; reach = np.linalg.norm(middle - hollow, axis=1)
        y = middle[(reach > 0.05) & (reach < 0.13)].mean(0) - hollow
        y -= self.x * (y @ self.x); self.y = y / np.linalg.norm(y)
        self.out = -np.cross(self.x, self.y)
        self.o = hollow
        self.half = np.linalg.norm(right - left) / 2
        self.top = ((left + right) / 2 - self.o) @ self.y
        self.neck = [((c - self.o) @ self.x, (c - self.o) @ self.y) for c in (left, right)]
        q = v - self.o; X, Y, F = q @ self.x, q @ self.y, q @ self.out
        tri = v[faces]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        face_out = n @ self.out; mid = tri.mean(1) - v.mean(0)
        if ((n * mid).sum(1)).sum() < 0:
            face_out = -face_out
        front = np.zeros(len(v)); np.add.at(front, faces.ravel(), np.repeat(face_out / np.maximum(np.linalg.norm(n, axis=1), 1e-12), 3))
        # above the ring through both corners and the hollow is neck, which the piece goes round
        a, b, c = left, right, hollow; ring = np.cross(b - a, c - a); ring /= np.linalg.norm(ring); ring *= np.sign(ring @ self.y) or 1
        below = (v - a) @ ring
        near = (front > 0.5) & (below > -0.002) & (np.abs(X) < 0.17) & (Y < 0.17) & (F > -0.13)
        self.fit = np.linalg.lstsq(self.terms(X[near], Y[near]), F[near], rcond=None)[0]
        self.miss = float(np.sqrt(np.mean((self.terms(X[near], Y[near]) @ self.fit - F[near]) ** 2)))
        self.low = F[near].min()

    @staticmethod
    def down(body):
        j = body["pred_keypoints_3d"]; d = j[[9, 10]].mean(0) - j[[67, 68]].mean(0); return d / np.linalg.norm(d)

    @staticmethod
    def terms(x, y):
        x, y = x / 0.1, y / 0.1
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3, x ** 4, x * x * y * y], -1)

    def point(self, x, y, lift=0.0):
        """Camera coordinates of points on the piece, lifted off the skin."""
        f = lambda a, b: np.maximum(self.terms(a, b) @ self.fit, self.low - 0.02)
        e = 0.002
        z, zx, zy = f(x, y), (f(x + e, y) - f(x - e, y)) / (2 * e), (f(x, y + e) - f(x, y - e)) / (2 * e)
        n = -zx[..., None] * self.x - zy[..., None] * self.y + self.out
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        return self.o + x[..., None] * self.x + y[..., None] * self.y + z[..., None] * self.out + np.asarray(lift)[..., None] * n, n

    def picture(self, p, width, at):
        """Where camera points fall in the working area, in its pixels."""
        w, h = self.size
        return (p[..., :2] / p[..., 2:] * self.focal + (w / 2, h / 2)) * width / w - at

    def distance(self, width, at, side, tall):
        """How far the body is from the camera at every pixel of the working area; 9 where there is none."""
        flat = self.picture(self.v, width, at); tri = self.faces; z = self.v[tri, 2].mean(1)
        box = flat[tri]; ok = (box.max(1) > 0).all(1) & (box[..., 0].min(1) < side) & (box[..., 1].min(1) < tall)
        out = np.full((tall, side), 9, np.float32)
        for i in np.flatnonzero(ok)[np.argsort(-z[ok])]:
            cv2.fillConvexPoly(out, np.round(box[i] * 8).astype(np.int32), float(z[i]), shift=3)
        return out


def lay(info, line, alpha, chest, wide):
    """Function from photo points to places on the chest (metres), and the scale in metres per photo pixel."""
    spin, middle, tilt, match = upright(alpha)
    q = line @ spin.T
    size = wide * 2 * chest.half / np.ptp(q[:, 0])
    top = min(q[0, 1], q[-1, 1])
    ends = [(q[i, 0] - middle) * size for i in (0, -1)]
    want = [chest.neck[0][0] - PAST / 100, chest.neck[1][0] + PAST / 100]

    def onto(p, share):
        """share: how far along the line each point belongs, 0 to 1. Only the ends are bent, to meet the neck."""
        r = p @ spin.T
        x, y = (r[:, 0] - middle) * size, (r[:, 1] - top) * size + chest.top - PAST / 100
        x = x + np.clip(1 - 2 * share, 0, 1) ** 3 * (want[0] - ends[0]) + np.clip(2 * share - 1, 0, 1) ** 3 * (want[1] - ends[1])
        return x, y
    return onto, size, {"tilt_in_photo": round(tilt, 1), "mirror_match": round(match, 2)}
