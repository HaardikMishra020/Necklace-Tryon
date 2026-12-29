"""Every saved necklace, fed in turned by 0, 90, 180 and 270 degrees: does it come out as it was? python turns.py NAMES..."""
import sys, time, json, cv2, numpy as np
cv2.setNumThreads(1); sys.path.insert(0, sys.argv[1])
import prepare_necklace as pn
for n in sys.argv[2:]:
    d = f"tryon-data/necklaces/{n}/"; p = cv2.imread(d + "product.png", -1); old = json.load(open(d + "necklace.json"))
    if n == "diamond-necklace-02": p = np.rot90(p, 1).copy(); old = None
    k = min(1, 1000 / max(p.shape)); 
    for t in range(4):
        s = time.time(); q = np.rot90(p, t).copy(); im, al = q[..., :3].copy(), q[..., 3].copy()
        try:
            i = pn.understand(im, al); turns = 0
            if not i["closed_loop"]:
                l = np.array(i["line"]); x, y = (l[0] + l[-1]) / 2 - l.mean(0); turns = int(np.round(np.degrees(np.arctan2(x, -y)) / 90)) % 4
                if turns and (t + turns) % 4: i = pn.understand(np.rot90(im, turns).copy(), np.rot90(al, turns).copy())
            off = "" if old is None else "line off by max %.1f px, same kind %s" % (np.abs(np.array(i["line"]) - old["line"]).max() if (t + turns) % 4 == 0 else -1, (i["kind"], i["closed_loop"]) == (old["kind"], old["closed_loop"]))
            print(n, "fed", t * 90, "->", "upright" if (t + turns) % 4 == 0 else "WRONG %d" % ((t + turns) % 4 * 90), "closed" if i["closed_loop"] else "open", off, "width", i["width_px"], [w[:25] for w in i["warnings"]], "%.0fs" % (time.time() - s), flush=True)
        except (pn.Unsure, SystemExit) as e: print(n, "fed", t * 90, "refused:", e, flush=True)
