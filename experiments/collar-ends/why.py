"""What trims the collar's ends on p1: parts hidden as 'behind the body', and parts cut above the line between the ends."""
import sys, json, cv2, numpy as np
from pathlib import Path
T = Path(sys.argv[1]); sys.path.insert(0, "tryon"); sys.dont_write_bytecode = True
import place_necklace as pl, collar3d
A = T / "out-now/area"; A = A if (A / "person.json").exists() else T / "out-now/person"; N = Path("tryon-data/necklaces/collar-silver-white"); P = json.loads((A / "person.json").read_text()); info = json.loads((N / "necklace.json").read_text()); ppc = P["px_per_cm"]
crop = cv2.imread(str(A / "crop.png")).astype(np.float32); lay = {k: v.astype(np.float32) / 255 for k, v in np.load(A / "layers.npz").items()}; tall, side = crop.shape[:2]
L = pl.on_chest(info, P, A, N); print("curve ends", L["curve"][[0, -1]].round(), "found ends", P["hide_left"], P["hide_right"], "said", L["said"])
hair, body = pl.in_front(crop.astype(np.uint8), lay, ppc); c = L["curve"]
row = np.interp(np.arange(side), [c[0][0], c[-1][0]], [c[0][1], c[-1][1]]); above = np.clip((np.arange(tall)[:, None] - row[None] + .35 * ppc) / (.15 * ppc), 0, 1)
real = collar3d.Chest.distance; pics = []
def show(a, t):
    rgb = pl.draw.last if False else None
for name, off in (("app now", False), ("nothing hidden as behind", True)):
    if off: collar3d.Chest.distance = lambda self, *a: np.full((a[3], a[2]), 9, np.float32)
    col, al, _, _ = pl.draw(info, N, P, pl.LENGTH_CM, False, L); collar3d.Chest.distance = real
    for cut in (True, False):
        s = (al * (above if cut else 1))[..., None]; m = (crop * (1 - s) + col * s).clip(0, 255).astype(np.uint8)
        for h, p in ((P["hide_left"], (0, 0, 255)), (P["hide_right"], (0, 0, 255))): cv2.circle(m, tuple(h), 7, p, -1)
        r = int(2.6 * ppc); parts = [m[max(h[1] - r, 0):h[1] + r, max(h[0] - r, 0):h[0] + r] for h in (P["hide_left"], P["hide_right"])]; v = np.hstack([cv2.resize(q, (420, 420)) for q in parts])
        cv2.putText(v, name + (", cut line on" if cut else ", no cut line"), (6, 410), 0, .7, (255, 255, 255), 4); cv2.putText(v, name + (", cut line on" if cut else ", no cut line"), (6, 410), 0, .7, (0, 0, 0), 1); pics.append(v)
        print(name, "cut" if cut else "no cut", [round(float((s[..., 0][:, :side // 2] if i == 0 else s[..., 0][:, side // 2:]).sum() / ppc ** 2), 1) for i in (0, 1)])
cv2.imwrite("experiments/collar-ends/why.jpg", np.vstack([np.hstack(pics[:2]), np.hstack(pics[2:])]))
