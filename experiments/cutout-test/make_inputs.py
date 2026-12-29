"""Test photos with exact outlines: the drawn necklaces, as they are and on busy backgrounds."""
import shutil
from pathlib import Path
import cv2
import numpy as np
cv2.setNumThreads(1)
E, T = Path(__file__).parent, Path("tryon-data/test-photos/necklaces")
f = np.float32
def even(p, step):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; a = np.arange(0, s[-1], step)
    return np.c_[np.interp(a, s, p[:, 0]), np.interp(a, s, p[:, 1])]
def balls(shape, items):
    a = np.zeros(shape, f); yy, xx = np.mgrid[:shape[0], :shape[1]].astype(f)
    for x, y, r, sq in items:
        R = int(r * sq + 3); s = np.s_[max(int(y) - R, 0):int(y) + R + 1, max(int(x) - R, 0):int(x) + R + 1]
        a[s] = np.maximum(a[s], np.clip((1 - np.hypot((xx[s] - x) / r, (yy[s] - y) / r / sq)) * r, 0, 1))
    return a
t, u = np.linspace(0, 2 * np.pi, 2000), np.linspace(-1, 1, 2000); q = np.linspace(np.pi * 1.12, -np.pi * .12, 2000)
P = {"pearls-white": ((1300, 1400), [(x, y, 18, 1) for x, y in even(np.c_[700 + 430 * np.sin(t), 640 - 470 * np.cos(t)], 37)]),
     "silver-blue-pendant": ((1500, 1200), [(x, y, 5.5 if i % 2 else 4, 1) for i, (x, y) in enumerate(even(np.c_[600 + 430 * u, 1000 - 850 * np.abs(u) ** 1.25], 13))] + [(600, 1022, 14, 1), (600, 1100, 64, 1.25)]),
     "black-beads-cream": ((1250, 1300), [(x, y, 24 if i % 3 else 17, 1) for i, (x, y) in enumerate(even(np.c_[650 + 480 * np.cos(q), 420 + 620 * np.sin(q)], 46))])}
rng = np.random.default_rng(3)
def busy(h, w, kind):
    yy, xx = np.mgrid[:h, :w].astype(f); n = lambda s: cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(f), (0, 0), s) * s * 3
    if kind == "wood":
        v = np.sin((yy + 25 * n(60)) / 9) * 10 + np.sin((yy + 30 * n(90)) / 37) * 16 + cv2.GaussianBlur(rng.normal(0, 40, (h, w)).astype(f), (0, 0), sigmaX=25, sigmaY=.8) * 4
        return f([62, 98, 142]) + v[..., None]
    if kind == "fabric":
        v = 14 * np.sin(xx / 2.2) * np.sin(yy / 2.2) + 22 * n(45); return f([120, 95, 150]) + v[..., None]
    v = np.clip(np.abs(n(30)) * 1.0, 0, 1.2); return f([238, 236, 234]) - 85 * (np.exp(-((v / .16) ** 2)))[..., None] + 6 * n(3)[..., None]
for p in T.glob("*"):
    shutil.copy(p, E / "inputs" / p.name)
for (n, (shape, items)), kind in zip(P.items(), ("fabric", "marble", "wood")):
    a = balls(shape, items); cv2.imwrite(str(E / "truth" / f"{n}.png"), (a * 255).astype(np.uint8))
    im = cv2.imread(str(T / f"{n}.jpg")).astype(f); g = busy(*shape, kind)
    s = cv2.GaussianBlur(np.roll(a, (8, 5), (0, 1)), (0, 0), 9)[..., None]
    cv2.imwrite(str(E / "inputs" / f"{n}-on-{kind}.jpg"), (g * (1 - .3 * s) * (1 - a[..., None]) + im * a[..., None]).clip(0, 255), [1, 92])
    cv2.imwrite(str(E / "truth" / f"{n}-on-{kind}.png"), (a * 255).astype(np.uint8))
