"""Test: move the front of the chain sideways by (depth of the neck's front) x sin(body turn). Nothing in the app changes.
Throat hollows marked by eye earlier (option_test) are only used to measure the error, never to place anything."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import place_necklace as pl
from prepare_necklace import load
K = {"p1": "47e14105cb6d", "p2": "1c1604eec17b", "p3": "786e0e9b74c3", "p4": "e929bef58622", "p5": "055485b4a35e", "new": "cd31c454e41f"}
FRONT = 5.5                                        # cm from the neck's middle forward to the throat hollow: about the neck's own radius
H = Path("experiments/body-turn"); pose = json.loads((H / "pose.json").read_text()); N = Path("tryon-data/necklaces/pendant-wood"); info = json.loads((N / "necklace.json").read_text())
truth = {"new": (129.0, 77.0)}                     # crop pixels, by eye
truth["new"] = (129.0, 100.0)
for n in ("p2", "p3", "p4", "p5"):                 # carry the earlier marks over to today's crops
    f = Path(f"experiments/next-try/stage1/{n}-crop.jpg")
    if not f.is_file(): print("no crop for", n); continue
    old, mark = cv2.imread(str(f), 0), json.loads(Path(f"experiments/composite/option_test/person-{n}.json").read_text()); k0 = mark["crop_px"] / old.shape[0]
    now = cv2.imread(f"tryon-data/people/{K[n]}/crop.png", 0); s = 400 / mark["crop_px"]
    a, b = cv2.resize(old, (400, 400), interpolation=cv2.INTER_AREA), cv2.resize(now, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    part = a[120:320, 80:320]; r = cv2.matchTemplate(b, part, cv2.TM_CCOEFF_NORMED); _, best, _, p = cv2.minMaxLoc(r)
    truth[n] = tuple((np.array(mark["notch"]) * s - (80, 120) + p) / s); print(n, f"match {best:.3f}", np.round(truth[n]))
place0 = pl.place
def placed(turn):
    def place(info, person, length):
        line, c, scale = place0(info, person, length); c = c.copy(); top = (c[0, 1] + c[-1, 1]) / 2
        c[:, 0] += FRONT * person["px_per_cm"] * np.sin(np.radians(turn)) * np.clip((c[:, 1] - top) / (c[:, 1].max() - top), 0, 1)
        return line, c, scale
    return place
centre = lambda c: float(np.median(c[c[:, 1] > c[:, 1].max() - 1.0][:, 0]))
for n, key in K.items():
    P = Path("tryon-data/people") / key; d = json.loads((P / "person.json").read_text()); q, ppc = pose[n], d["px_per_cm"]
    xs = [centre(placed(t)(info, d, 38.0)[1]) for t in (0, q["yaw"])]
    line = f"{n:4s} body turned {q['yaw']:4.0f} | "
    print(line + (f"pendant from throat hollow: now {(xs[0] - truth[n][0]) / ppc:+.1f} cm, with turn {(xs[1] - truth[n][0]) / ppc:+.1f} cm" if n in truth else f"moves {(xs[1] - xs[0]) / ppc:+.1f} cm"))
rows = []
for n in ("new", "p2"):
    P = Path("tryon-data/people") / K[n]; r = []
    for word, t in (("now", 0), ("turn", pose[n]["yaw"])):
        pl.place = placed(t); pl.wear(P, N, H / f"{n}-{word}"); im = cv2.imread(str(H / f"{n}-{word}" / "result.png")); r.append(cv2.resize(im, (900, 900), interpolation=cv2.INTER_CUBIC))
    rows.append(np.hstack(r))
cv2.imwrite(str(H / "now-and-turn.jpg"), np.vstack(rows))
