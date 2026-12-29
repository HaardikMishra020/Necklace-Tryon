"""Neck ends by each method, in cm from the new corner search (+ = outwards, + = lower), and how much hair lies beside the outline."""
import sys, json, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, "tryon"); sys.dont_write_bytecode = True; cv2.setNumThreads(1)
import read_person as rp, neck_ends as ne, prepare_necklace as pn
keep = {}
real = ne.ends
def spy(layers, chin, ppc): keep.update(layers=layers, chin=chin, ppc=ppc); keep["found"] = real(layers, chin, ppc); return None      # None: detect goes on with the older search
ne.ends = spy
import tempfile
real_cut = rp.cut
def cut(*a):
    r = real_cut(*a)
    if not getattr(rp, "_done", False): rp._at = (r[1], r[2])
    return r
rp.cut = cut
real_ce = rp.chain_ends
def ce(*a):
    rp._done = False; r = real_ce(*a); rp._done = True; return r
rp.chain_ends = ce
for p in sys.argv[1:]:
    ph = next(Path(f"tryon-data/tests/people/{p}").glob("photo.*")); im = pn.load(ph)
    with tempfile.TemporaryDirectory() as t: rp.detect(ph, Path(t) / "a"); q = json.loads((Path(t) / "a/person.json").read_text())
    crop, x, y, _ = rp.cut(im, *([0, 0, 1]) ) if False else (None, 0, 0, 0)
    ppc = keep["ppc"]; f, how = keep["found"] or ([[0, 0], [0, 0]], ["none"] * 2); hair, body = keep["layers"]["hair"] > .5, ne.solid_body(keep["layers"], ppc)
    # offset of the wide view, from the chin in both frames
    old = [np.array(q[k], float) + q["crop_at"] for k in ("hide_left", "hide_right")]; b = np.load(f"tryon-data/tests/people/{p}/body.npz"); w, h = b["size"]; v = b["pred_vertices"][[3343, 1596]] + b["pred_cam_t"]; d3 = (v[:, :2] / v[:, 2:] * b["focal"] + (w / 2, h / 2)) * im.shape[1] / w
    # the wide view's place in the photo
    H, W = im.shape[:2]; side = int(min(rp.WIDE_CM * ppc, H, W)); cx, cy = keep["chin"]
    keep["photo_chin"] = None
    for i, s in ((0, -1), (1, 1)):
        c = np.array(f[i]); off = OFF = getattr(rp, "_at", (0, 0)); c = c + off; o, t = (old[i] - c) / ppc * (s, 1), (d3[i] - c) / ppc * (s, 1)
        X, Y = f[i]; rows = range(int(max(Y - 1.5 * ppc, 0)), int(Y)); hh = []
        for r in rows:
            e = int(X); e0 = np.flatnonzero(body[r]); 
            m = int(cx); 
            while 0 < m < body.shape[1] - 1 and body[r, m]: m += s
            a, z = sorted((m, m + s * int(.5 * ppc))); hh.append(hair[r, max(a, 0):max(z, 1)].mean() > .5)
        under = hair[max(int(Y - .5 * ppc), 0):int(Y + .1 * ppc), slice(*sorted((int(X), int(X + s * .8 * ppc))))].mean()
        # rows above the end where, going outwards, hair is followed by skin again
        raw = (keep["layers"]["body"] > .5); over = []
        for r in range(int(max(Y - 3 * ppc, 0)), int(Y - .1 * ppc)):
            m = int(cx)
            while 0 < m < body.shape[1] - 1 and body[r, m]: m += s
            line = np.arange(m, np.clip(m + s * int(3 * ppc), 0, body.shape[1] - 1), s); hr = hair[r, line]; bd = raw[r, line] & ~hr
            first = int(np.argmax(hr)) if hr.any() else None; over.append(first is not None and bd[first:].sum() > .3 * ppc and hr[:max(int(.2 * ppc), 1)].mean() > .5)
        over = np.array(over); high = (int(Y - .1 * ppc) - (int(max(Y - 3 * ppc, 0)) + int(np.argmax(over)))) / ppc + .1 if over.any() else 0
        print("      skin beyond hair in %.0f%% of the rows within 1 cm above, up to %.1f cm above" % (100 * over[-int(.9 * ppc):].mean(), high), end="  ")
        print(p, "left " if i == 0 else "right", how[i], "| older search out %+.1f down %+.1f (%s)" % (*o, q["hide_how"][i]), "| 3D out %+.1f down %+.1f" % tuple(t), "| hair beside %.0f%%, at the corner %.0f%%" % (100 * np.mean(hh), 100 * under), flush=True)
