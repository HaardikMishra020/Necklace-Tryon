"""The app's own code: turns read, same result as the approved pictures, mirrored photo, photos where it must hold back."""
import json, sys, time, shutil
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl, read_person as rp, pipeline
H, T, N, S = Path("experiments/body-turn"), Path("tryon-data/test-photos/people"), Path("tryon-data/necklaces"), Path(sys.argv[1])
P6 = Path("tryon-data/people/cd31c454e41f"); d = json.loads((P6 / "person.json").read_text()); x, y = d["crop_at"]       # the user's photo, put back together from the app's saved parts
full = cv2.imread(str(next(Path("tryon-data/results").glob("*-cd31c4-pendant-wood")) / "full.jpg")); c = cv2.imread(str(P6 / "crop.png")); full[y:y + c.shape[0], x:x + c.shape[1]] = c; cv2.imwrite(str(H / "p6.png"), full)
photos = {**{f"p{i}": T / f"p{i}.jpg" for i in range(1, 6)}, "p6": H / "p6.png"}
print("turns:", {n: rp.body_turn(rp.load(f)) for n, f in photos.items()})
for n in ("p2", "p6"):
    im = rp.load(photos[n]); print(n, "mirrored:", rp.body_turn(im[:, ::-1].copy()), "| half size:", rp.body_turn(cv2.resize(im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)))
face = rp.load(photos["p5"]); print("head only:", rp.body_turn(face[300:2150].copy()), "| no person:", rp.body_turn(rp.load("tryon-data/test-photos/necklaces/collar.jpg")))
info = lambda n: json.loads((N / n / "necklace.json").read_text())
t = time.time(); person = rp.detect(photos["p6"], S / "p6"); print(f"reading p6 fresh: {time.time() - t:.1f} s, turn {person['body_turn_deg']}")
rp.detect(photos["p2"], S / "p2")
for n, old in (("p6", "new-turn"), ("p2", "p2-turn")):
    pl.wear(S / n, N / "pendant-wood", S / f"{n}-out"); a, b = (cv2.imread(str(q / "result.png")).astype(int) for q in (S / f"{n}-out", H / old)); print(n, "against the approved picture: mean difference", round(float(abs(a - b).mean()), 3) if a.shape == b.shape else (a.shape, b.shape))
for neck in ("collar", "collar-silver-white"):
    a, b = (pl.place(info(neck), q, 38.0)[1] for q in (person, {**person, "body_turn_deg": 0})); print(neck, "unchanged by the turn:", bool(np.allclose(a, b)))
rows = []
for neck, cm in (("pearls-white", 38), ("black-beads-cream", 45), ("silver-blue-pendant", 38)):
    r = []
    for turn in (0, person["body_turn_deg"]):
        q = S / f"p6-{turn}"; shutil.copytree(S / "p6", q, dirs_exist_ok=True); (q / "person.json").write_text(json.dumps({**person, "body_turn_deg": turn})); rep = pl.wear(q, N / neck, S / "tmp", cm); r.append(cv2.resize(cv2.imread(str(S / "tmp/result.png")), (600, 600), interpolation=cv2.INTER_CUBIC))
    rows.append(np.vstack(r)); print(neck, rep["warnings"], "drop", rep["drop_cm"], flush=True)
cv2.imwrite(str(H / "other-chains.jpg"), np.hstack(rows))
