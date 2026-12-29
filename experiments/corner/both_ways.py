"""Uses the saved readings only (no models). Finished chain against the real one, measured BOTH ways, with the app's body turn, none, and the move that would be exactly right."""
import json, sys
sys.path.insert(0, "tryon"); sys.path.insert(0, "experiments/corner")
import numpy as np
from pathlib import Path
import place_necklace as pl
from prepare_necklace import resample
src = Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")]); CM = 800 / 22; exec(src[src.index("def fitted"):src.index("tiles = []")])
tot = {}
for n in ("w2", "w5", "w6", "w7", "w8"):
    old = json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); real = np.array(REAL[n], float); low = real[real[:, 1].argmax()]; R1 = resample(real, 300); row = []
    for w, d in (("app", old), ("new", json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()))):
        k = 800 / old["crop_px"]; L, R = ((np.array(d[q]) + np.subtract(d["crop_at"], old["crop_at"])) * k for q in ("hide_left", "hide_right")); e = np.array([.3 * CM, pl.PAST_CM * CM])
        base = fitted(L - e, R + (e[0], -e[1]), low[1], 0.0 if n == "w2" else .8); need = low[0] - base[base[:, 1].argmax(), 0]; made = 5.5 * CM * np.sin(np.radians(d["body_turn_deg"]))
        for t, m in (("app turn", made), ("no turn", 0.0), ("right move", need)):
            c = resample(shifted(base, m), 400); near = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2).min(1) / CM
            ours = c[c[:, 1] > min(L[1], R[1]) - 1]; g = (near(ours, R1).mean(), near(R1, c).mean(), near(R1, c).max()); tot.setdefault((w, t), []).append(g); row.append(f"{w}/{t}: {g[0]:.2f} {g[1]:.2f} max {g[2]:.1f}")
        row.append(f"need {need / CM:+.1f} made {made / CM:+.1f} turn {d['body_turn_deg']} {d['body_turn_how']}")
    print(n, "\n   " + "\n   ".join(row))
print("average: ours->real, real->ours, worst spot"); [print(k, np.round(np.mean(v, 0), 2)) for k, v in tot.items()]
