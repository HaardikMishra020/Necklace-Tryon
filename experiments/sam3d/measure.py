"""Finished chain against the real one, both ways, same length: app now / new ends with the app's turn / new ends + chest middle."""
import json, sys
sys.path.insert(0, "experiments/sam3d"); from wear import *
from prepare_necklace import resample
src = Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")]); CM = 800 / 22; exec(src[src.index("def fitted"):src.index("tiles = []")]); tot = {}
for n in ("w2", "w5", "w6", "w7", "w8"):
    old = json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); real = np.array(REAL[n], float); low = real[real[:, 1].argmax()]; R1 = resample(real, 300); k = 800 / old["crop_px"]; row = []
    l, lean = middle(n, rp.load(people()[n][0]).shape[1], old["crop_at"]); l = l * k
    for w, d, past, chest in (("app now", old, .9, 0), ("new ends", json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()), .3, 0), ("new ends + chest", json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()), .3, 1)):
        L, R = ((np.array(d[q]) + np.subtract(d["crop_at"], old["crop_at"])) * k for q in ("hide_left", "hide_right")); base = fitted(L - (.3 * CM, past * CM), R + (.3 * CM, -past * CM), low[1], 0.0 if n == "w2" else .8)
        m = target(l, lean, low[1], CM) - base[base[:, 1].argmax(), 0] if chest else 5.5 * CM * np.sin(np.radians(d["body_turn_deg"])); c = resample(shifted(base, m), 400); near = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2).min(1) / CM
        g = (near(R1, c).mean(), near(R1, c).max(), abs(c[c[:, 1].argmax(), 0] - low[0]) / CM); tot.setdefault(w, []).append(g); row.append(f"{w}: {g[0]:.2f} worst {g[1]:.1f} pendant {g[2]:.1f}")
    print(n, " | ".join(row))
for w, v in tot.items(): print(w, "average", np.round(np.mean(v, 0), 2), "worst", np.round(np.max(v, 0), 2))
