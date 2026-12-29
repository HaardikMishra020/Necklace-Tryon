"""Where the raised neck and the slide disturb the diamond drops on p6. python kink.py CODE"""
import sys, json, shutil, tempfile, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True; cv2.setNumThreads(1)
import read_person as rp, place_necklace as pl, body3d, prepare_necklace as pn
B = Path("tryon-data/tests"); N = B / "necklaces/diamond-necklace"
for p in sys.argv[2:]:
    with tempfile.TemporaryDirectory() as t:
        a = Path(t) / "a"; ph = next((B / "people" / p).glob("photo.*")); rp.detect(ph, a); shutil.copy(B / "people" / p / "body.npz", a); body3d.add(pn.load(ph), a); q = json.loads((a / "person.json").read_text())
        L = pl.on_chest(json.loads((N / "necklace.json").read_text()), q, a, N)
    c = L["chest"]; l = L["line"]; s = pl.arc(l) / pl.arc(l)[-1]; x, y = L["onto"](l, s)
    print(p, L["said"], "fit miss %.1f cm" % (c.miss * 100), "neck corners", [tuple(round(v * 100, 1) for v in n) for n in c.neck], "rise %.2f" % c.rise, "half %.1f" % (c.half * 100))
    for i in range(0, 201, 14): print("  share %.2f x %5.1f y %5.1f raised %.1f -> %s" % (s[i], x[i] * 100, y[i] * 100, c.raise_by(x[i:i+1], y[i:i+1])[0] * 100, (L["curve"][i] / q["px_per_cm"]).round(1)))
    print("  raised map, cm (rows from 1.5 cm above the corners down, 1 cm apart; columns 2 cm apart)"); print(np.round(c.raised[15::15, ::20] * 100, 1)[:9])
