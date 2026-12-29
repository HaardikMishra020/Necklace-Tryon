"""How much of a chain runs behind the neck: the 3D body cut by a plane through both chain ends, taken round the back as a taut string."""
import json, sys
sys.path[:0] = ["tryon", "experiments/corner"]
import cv2, numpy as np
from pathlib import Path
import read_person as rp
from corner import people
F = np.load("experiments/sam3d/results/faces.npy").astype(int); rows = []; T = []
def back(v, L, R, up, behind, tilt):
    """Length round the back in the mesh's own metres. tilt: how far the back runs higher than the ends, in degrees."""
    a = (R - L) / np.linalg.norm(R - L); b = behind - a * (behind @ a); b /= np.linalg.norm(b); u = np.cross(a, b); u *= np.sign(u @ up); t = np.radians(tilt); d = b * np.cos(t) + u * np.sin(t); n = np.cross(a, d)
    s = (v - L) @ n; tri = s[F]; pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m = tri[:, i] * tri[:, j] < 0; p, q = v[F[m, i]], v[F[m, j]]; w = (tri[m, i] / (tri[m, i] - tri[m, j]))[:, None]; pts.append(p + (q - p) * w)
    p = np.vstack(pts) - L; xy = np.c_[p @ a, p @ d]; W = np.linalg.norm(R - L); xy = xy[(xy[:, 0] > -.01) & (xy[:, 0] < W + .01) & (xy[:, 1] > 0) & (xy[:, 1] < .25)]
    h = cv2.convexHull(np.vstack([xy, [[0, 0], [W, 0]]]).astype(np.float32))[:, 0]; whole = np.linalg.norm(h - np.roll(h, 1, 0), axis=1).sum(); return whole - W, W, h[:, 1].max()
for n, (f, _) in people().items():
    d = np.load(f"experiments/sam3d/results/{n}.npz"); p = json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); w, h = d["size"]; k = rp.load(f).shape[1] / w; v = d["plain_pred_vertices"]; cam = d["plain_pred_cam_t"]; j = d["plain_pred_keypoints_3d"]
    q = v + cam; flat = (q[:, :2] / q[:, 2:] * d["plain_focal"] + (w / 2, h / 2)) * k; up = j[67] + j[68] - j[9] - j[10]; up /= np.linalg.norm(up); across = j[67] - j[68]; front = np.cross(across, up); chest = v[json.loads("[5690,5695,5700]")].mean(0) - (j[67] + j[68]) / 2; front *= np.sign(front @ chest); behind = -front / np.linalg.norm(front)
    E = []; near = np.linalg.norm(v - j[69], axis=1) < .16
    for e in ("hide_left", "hide_right"):
        t = np.array(p[e]) + p["crop_at"]; dist = np.linalg.norm(flat - t, axis=1); dist[~near] = 1e9; E.append((v[dist.argmin()], dist.min() / p["px_per_cm"]))
    z = (E[0][0][2] + E[1][0][2]) / 2 + cam[2]; mesh_ppc = d["plain_focal"] * k / z / 100; s = mesh_ppc / p["px_per_cm"]
    B = [back(v, E[0][0], E[1][0], up, behind, t) for t in (0, 15, 30)]; m = B[1][0] * 100; rows.append((n, m, m * s)); print(f"{n}: ends apart {B[1][1] * 100:.1f} cm, depth {B[1][2] * 100:.1f} | round the back, tilt 0/15/30: {B[0][0] * 100:.1f} {m:.1f} {B[2][0] * 100:.1f} | in the photo's scale {m * s:.1f} (scale {s:.2f}) | ends missed by {E[0][1]:.1f} {E[1][1]:.1f} cm")
r = np.array([x[1:] for x in rows]); print("body's own cm: mean %.1f, %.1f-%.1f | photo scale: mean %.1f, %.1f-%.1f" % (r[:, 0].mean(), r[:, 0].min(), r[:, 0].max(), r[:, 1].mean(), r[:, 1].min(), r[:, 1].max()))
