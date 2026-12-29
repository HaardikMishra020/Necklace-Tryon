import json, sys
sys.path.insert(0, "tryon")
import numpy as np
from pathlib import Path
from prepare_necklace import resample
src = Path("experiments/worn/measure.py").read_text(encoding="utf-8"); exec(src[src.index("REAL = "):src.index("def fitted")]); CM = 800 / 22
import place_necklace as pl
exec(src[src.index("def fitted"):src.index("tiles = []")])
for w in ("app", "new"):
    for past, out in ((.9, .3), (.6, .3), (.3, .3), (0, .3), (0, 0), (-.3, .3)):
        row = []
        for n in ("w2", "w5", "w6", "w7", "w8"):
            old = json.loads(Path(f"experiments/worn/read/{n}/person.json").read_text()); d = old if w == "app" else json.loads(Path(f"experiments/corner/read/{n}/person.json").read_text()); real = np.array(REAL[n], float); low = real[real[:, 1].argmax()]; R1 = resample(real, 200)
            k = 800 / old["crop_px"]; L, R = ((np.array(d[q]) + np.subtract(d["crop_at"], old["crop_at"])) * k for q in ("hide_left", "hide_right")); base = fitted(L - (out * CM, past * CM), R + (out * CM, -past * CM), low[1], 0.0 if n == "w2" else .8)
            for m in (low[0] - base[base[:, 1].argmax(), 0], 5.5 * CM * np.sin(np.radians(d["body_turn_deg"]))):
                c = resample(shifted(base, m), 300); row.append(np.linalg.norm(R1[:, None] - c[None], axis=2).min(1).mean() / CM)
        r = np.array(row).reshape(5, 2); print(w, f"up {past} out {out} | right move", np.round(r[:, 0], 2), f"mean {r[:, 0].mean():.2f} | app turn", np.round(r[:, 1], 2), f"mean {r[:, 1].mean():.2f}, without w6 {np.delete(r[:, 1], 2).mean():.2f}")
