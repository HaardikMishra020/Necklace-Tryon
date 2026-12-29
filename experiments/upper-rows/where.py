"""What hides each part of the collar: red = 'behind the body', blue = 'facing away', green = 'above the line between the neck ends'."""
import sys, cv2, json, numpy as np
from pathlib import Path
cv2.setNumThreads(1); sys.path.insert(0, "tryon")
import place_necklace as pl, collar3d
A = Path(sys.argv[1]); N = Path("tryon-data/necklaces/diamond-necklace-02")
person = json.loads((A / "person.json").read_text()); info = json.loads((N / "necklace.json").read_text()); ppc = person["px_per_cm"]
L = pl.on_chest(info, person, A, N); chest = L["chest"]; crop = cv2.imread(str(A / "crop.png")); tall, side = crop.shape[:2]
pr = cv2.imread(str(N / "product.png"), -1); k = .5; pr = cv2.resize(pr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
ys, xs = np.nonzero(pr[..., 3] > 110); pix = np.c_[xs, ys] / k
src = L["line"]; near = np.concatenate([((p[:, None] - src[None]) ** 2).sum(-1).argmin(1) for p in np.array_split(pix, 40)]); share = pl.arc(src)[near] / pl.arc(src)[-1]
x, y = L["onto"](pix, share); spot, face = chest.point(x, y, np.full(len(pix), .002))
b = chest.picture(spot, person["photo_width"], person["crop_at"]); D = chest.distance(person["photo_width"], person["crop_at"], side, tall)
at = np.clip(np.round(b).astype(int), 0, (side - 1, tall - 1)); gap = (spot[:, 2] - D[at[:, 1], at[:, 0]]) * 100
q = b + L["bend"](share); c = L["curve"]
row = np.interp(q[:, 0], [c[0][0], c[-1][0]], [c[0][1], c[-1][1]])
behind, turned, above = gap > 1.2, face[:, 2] > 0, q[:, 1] < row - .28 * ppc
print("neck depth fit miss cm", round(chest.miss * 100, 2), "behind %.0f%% turned %.0f%% above %.0f%%" % tuple(100 * m.mean() for m in (behind, turned, above)))
top = y < np.percentile(y, 100); mid = np.abs(x) < .02
for lo in range(-6, 9): 
    m = mid & (y * 100 >= lo) & (y * 100 < lo + 1)
    if m.any(): print("front, %d cm below throat hollow: n %d, depth behind body %.1f cm, hidden %.0f%%" % (lo, m.sum(), np.median(gap[m]), 100 * behind[m].mean()))
print("throat hollow px", chest.picture(chest.o[None], person["photo_width"], person["crop_at"])[0], "neck corners y cm", [tuple(round(float(v) * 100, 1) for v in n) for n in chest.neck], "top cm", round(chest.top * 100, 1), "size cm", round(np.ptp(y) * 100, 1), round(np.ptp(x) * 100, 1))
v = crop.copy(); o = np.argsort(-spot[:, 2])
col = pr[ys, xs, :3].copy(); col[above] = (0, 200, 0); col[turned] = (255, 80, 0); col[behind] = (0, 0, 255)
for i in o: cv2.circle(v, tuple(int(t) for t in np.round(q[i])), 1, col[i].tolist(), -1)
cv2.polylines(v, [c.astype(np.int32)], False, (0, 255, 255), 1)
cv2.imwrite("experiments/upper-rows/where.jpg", np.hstack([v[:916], cv2.imread("experiments/sideways/portrait-after.png")[:916]]))
