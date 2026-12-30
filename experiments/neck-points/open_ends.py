"""Does a necklace's end stop in the open? For 15 photos and both ways of finding the neck ends:
  depth: how far (cm) the point lies from the nearest thing that is not bare skin (hair, clothes, background): the user's rule "skin all round it is wrong"
  open:  the share of the piece's drawn width, just past its end, that is bare skin: what the eye sees as a cut-off end"""
import hashlib, json, os, shutil, sys, tempfile
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True; sys.path.insert(0, "tryon")
import cv2, numpy as np; cv2.setNumThreads(1)
import body3d, place_necklace as pl, prepare_necklace as pn, read_person as rp
rp.light = lambda *a: (0.0, 0.0, 1.0); rp.body_turn = lambda *a: (0.0, "not needed here")
T = Path("tryon-data"); jobs = [(d.name, next(d.glob("photo.*")), d / "body.npz") for d in sorted((T / "tests/people").iterdir())]
jobs += [(f"new{i}", p, T / "test-photos/new-people-3d" / (hashlib.sha256(p.read_bytes()).hexdigest()[:12] + ".npz")) for i, p in enumerate(sorted(q for q in (T / "test-photos/new-people").iterdir() if q.is_file()))]
PIECES = ("silver-blue-pendant", "collar-silver-white", "diamond-necklace-blue-full"); rows = []
for name, file, body in jobs:
    im = pn.load(file)
    for way in ("rules", "model"):
        with tempfile.TemporaryDirectory() as tmp:
            o = Path(tmp) / "p"
            try: rp.detect(file, o, way == "model")
            except SystemExit as e: print(name, way, "refused", e); continue
            shutil.copy(body, o / "body.npz"); body3d.add(im, o); q = json.loads((o / "person.json").read_text()); u = q["px_per_cm"]
            with np.load(o / "layers.npz") as z: L = {k: z[k].astype(np.float32) / 255 for k in z.files}
            hair, _ = pl.in_front(cv2.imread(str(o / "crop.png")), L, u); bare = ((L["skin"] > 0.5) & (hair < 0.5)).astype(np.uint8); far = cv2.distanceTransform(cv2.copyMakeBorder(bare, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1] / u
            at = lambda m, p: float(m[tuple(np.clip(np.round(p[::-1]).astype(int), 0, np.array(m.shape) - 1))])
            row = dict(photo=name, way=way, how=q["hide_how"], depth=[round(at(far, np.array(q[k], float)), 2) for k in ("hide_left", "hide_right")])
            for n in PIECES:
                N = T / "necklaces" / n; info = json.loads((N / "necklace.json").read_text())
                try:
                    laid = pl.on_chest(info, q, o, N); c, s = (laid["curve"], laid["scale"]) if laid else pl.place(info, q, pl.LENGTH_CM)[1:]
                except SystemExit: row[n] = None; continue
                out = []
                for e in (c, c[::-1]):
                    d = e[0] - e[np.searchsorted(pl.arc(e), 0.8 * u)]; d = d / np.linalg.norm(d); side = np.array([-d[1], d[0]]); half = max(info["band_px"] * s / 2, 0.1 * u)
                    out.append(round(float(np.mean([at(bare, e[0] + d * a * u + side * b * half) for a in (0.2, 0.4, 0.6) for b in np.linspace(-0.8, 0.8, 9)])), 2))
                row[n] = out
            rows.append(row); print(name.ljust(5), way, "depth", row["depth"], *["| " + n.split("-")[0] + " " + str(row[n]) for n in PIECES], flush=True)
Path("tryon-data/neck-points/open-ends.json").write_text(json.dumps(rows))
for way in ("rules", "model"):
    R = [r for r in rows if r["way"] == way]; d = np.array([x for r in R for x in r["depth"]]); print(way, len(d), "ends | deeper in skin than 0.3 / 0.5 / 1 cm:", *[int((d > t).sum()) for t in (.3, .5, 1)], "| ends drawn in the open (over half):", *[n.split("-")[0] + " " + str(sum(x > 0.5 for r in R if r[n] for x in r[n])) + "/" + str(sum(2 for r in R if r[n])) for n in PIECES])
