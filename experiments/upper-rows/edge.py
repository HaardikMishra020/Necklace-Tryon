import sys, json, cv2, numpy as np
sys.path[:0] = ["tryon"]; cv2.setNumThreads(1)
import importlib.util
from pathlib import Path
import place_necklace as pl
s = importlib.util.spec_from_file_location("n", "experiments/upper-rows/collar3d.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); pl.collar3d = m
A = Path("tryon-data/people/70c04ec9aad9"); N = Path("tryon-data/necklaces/diamond-necklace-02"); p = json.loads((A / "person.json").read_text()); i = json.loads((N / "necklace.json").read_text())
L = pl.on_chest(i, p, A, N); c = L["chest"]; al = cv2.imread(str(N / "product.png"), -1)[..., 3] > 110
xs = np.flatnonzero(al.any(0)); ys = al[:, xs].argmax(0); P = np.c_[xs, ys].astype(float)
near = ((P[:, None] - L["line"][None]) ** 2).sum(-1).argmin(1); sh = pl.arc(L["line"])[near] / pl.arc(L["line"])[-1]
x, y = L["onto"](P, sh); q = c.picture(c.point(x, y, 0.002 * np.ones(len(x)))[0], p["photo_width"], p["crop_at"]); R = c.raise_by(x, y); y0 = y - 0
print("line x", L["line"][[0, -1]], "rise", round(c.rise, 2), "top", c.top, "pull end", L["bend"](np.array([0., 1.])))
for k in range(0, len(xs), max(1, len(xs) // 45)): print(xs[k], ys[k], "share %.2f x %.1f y %.1f R %.1f poly+R %.1f -> %.0f %.0f" % (sh[k], x[k] * 100, y[k] * 100, R[k] * 100, (c.terms(x[k:k+1], y[k:k+1]) @ c.fit)[0] * 100 + R[k] * 100, *q[k]))
print(np.round(c.raised[15::10, ::10] * 100, 1)[:9])
