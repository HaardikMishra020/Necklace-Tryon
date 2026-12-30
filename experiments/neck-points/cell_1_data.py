# NECK POINTS, CELL 1 of 3: find photos with a usable necklace and mark where it goes behind the neck. No training yet; no GPU needed.
# Data: CelebAMask-HQ, for NON-COMMERCIAL RESEARCH only: https://github.com/switchablenorms/CelebAMask-HQ (section "Dataset Agreement").
# Read those terms. If your use fits them, change False to True. A model trained on these photos must not go into a product.
I_READ_AND_ACCEPT_THE_TERMS = False

import os, glob, json, random, subprocess, sys, zipfile, collections
import cv2, numpy as np
if not I_READ_AND_ACCEPT_THE_TERMS:
    raise SystemExit("Read the dataset's terms first, then set I_READ_AND_ACCEPT_THE_TERMS = True")
OUT = os.environ.get("NECK_OUT", "/kaggle/working/neck-points"); TMP = os.environ.get("NECK_TMP", "/kaggle/tmp"); INPUT = os.environ.get("NECK_INPUT", "/kaggle/input")
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)

# 1. The photos: a copy already attached to the notebook, else the authors' own download (a few GB, kept outside the saved output)
folder = next((os.path.join(d, n) for d, inside, _ in os.walk(INPUT) for n in inside if n in ("CelebAMask-HQ-mask-anno", "CelebAMaskHQ-mask-anno")), None)
if folder:
    root = os.path.dirname(folder); print("using the attached copy")
    names = {os.path.basename(p): p for d in os.listdir(folder) for p in glob.glob(f"{folder}/{d}/*_neck_l.png")}
    def data(name):
        try:
            with open(f"{root}/{name}", "rb") as f: return f.read()
        except OSError: return None
    masks = os.path.basename(folder)
else:
    pack = f"{TMP}/CelebAMask-HQ.zip"
    if not (os.path.exists(pack) and zipfile.is_zipfile(pack)):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        subprocess.run([sys.executable, "-m", "gdown", "1badu11NqxGf6qM3PTTooQDJvQbejgbTv", "-O", pack])
        if not (os.path.exists(pack) and zipfile.is_zipfile(pack)):
            raise SystemExit("The download did not work (Google Drive limits busy files). Try again later, or attach a copy you may use with Add Input.")
    z = zipfile.ZipFile(pack); known = {n.split("/", 1)[1]: n for n in z.namelist() if "/" in n and not n.startswith("__")}
    names = {n.rsplit("/", 1)[1]: n for n in known if n.endswith("_neck_l.png")}
    masks = next(iter(names.values())).split("/")[0] if names else ""
    data = lambda name: z.read(known[name]) if name in known else None
print(len(names), "photos have a necklace outlined")

def picture(name, how=cv2.IMREAD_COLOR):
    raw = data(name); return None if raw is None else cv2.imdecode(np.frombuffer(raw, np.uint8), how)

def outline(k, part):
    m = picture(f"{masks}/{k // 2000}/{k:05d}_{part}.png", cv2.IMREAD_GRAYSCALE); return np.zeros((512, 512), bool) if m is None else cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST) > 0

# 2. Both ends of each necklace, and what hides it there
def read(k):
    chain, neck = outline(k, "neck_l"), outline(k, "neck"); hair, cloth, skin = outline(k, "hair"), outline(k, "cloth"), outline(k, "skin")
    n, parts, st, _ = cv2.connectedComponentsWithStats(chain.astype(np.uint8))
    for i in range(1, n):
        if st[i, 4] < 15: chain[parts == i] = False
    if chain.sum() < 60: return "too small", None, chain
    if neck.sum() < 1500: return "neck not shown", None, chain
    body = neck | chain; wide = np.array([np.ptp(np.flatnonzero(r)) + 1 if r.any() else 0 for r in body]); width = float(np.median(wide[wide > 0])); middle = float(np.median(np.nonzero(neck)[1]))
    y, x = np.nonzero(chain); ends, why, bad = [], [], []
    for side in (-1, 1):
        on = (x - middle) * side > 0.12 * width
        def no(reason): ends.append(None); why.append(None); bad.append(reason)
        if on.sum() < 15: no("not shown"); continue
        score = y[on] - np.abs(x[on] - middle); best = score <= score.min() + 4                       # highest and furthest out
        p = np.array([x[on][best].mean(), y[on][best].mean()])
        if p[0] < 5 or p[0] > 506 or p[1] > 500: no("cut off by the picture"); continue
        seen = collections.Counter()
        for out in range(5, 20, 2):                                                                   # just past the end, outward and upward
            for up in range(0, 16, 3):
                u, v = int(p[0] + side * out), int(p[1] - up)
                if 0 <= u < 512 and 0 <= v < 512: seen["hair" if hair[v, u] else "clothes" if cloth[v, u] else "skin" if neck[v, u] or skin[v, u] or chain[v, u] else "edge"] += 1
        total = sum(seen.values()) or 1; what = next((w for w in ("hair", "clothes") if seen[w] > 0.35 * total), None) or ("skin" if seen["skin"] > 0.6 * total else "edge")
        if what == "skin": no("outline stops on bare skin"); continue
        ends.append([round(float(v), 1) for v in p]); why.append(what)
    if len(bad) == 2: return next((b for b in bad if b != "not shown"), "not shown"), None, chain
    if not bad and ends[1][0] - ends[0][0] < 0.55 * width: return "ends too close together", None, chain
    return "one end usable" if bad else "usable", {"id": k, "left": ends[0], "right": ends[1], "hidden_by": why, "neck_width": round(width, 1)}, chain

found, reasons, dropped = [], collections.Counter(), []
for i, n in enumerate(sorted(names)):
    k = int(n[:5])
    say, one, _ = read(k); reasons[say] += 1
    if one: found.append(one)
    else: dropped.append((k, say))
    if i % 300 == 299: print(i + 1, "read,", len(found), "usable", flush=True)
json.dump({"size": 512, "source": "CelebAMask-HQ, non-commercial research only", "photos": found}, open(f"{OUT}/points.json", "w"))
hidden = collections.Counter(w for f in found for w in f["hidden_by"] if w)
print("\nUSABLE:", len(found), "of them with both ends:", sum(all(f["hidden_by"]) for f in found), "\nall:", dict(reasons), "\nwhat hides the ends:", dict(hidden))

# 3. Pictures to judge by eye: the marked ends, and the same photo with the chain painted out (so the model learns necks, not chains)
def tile(k, one, text, size=256):
    photo = picture(f"CelebA-HQ-img/{k}.jpg")
    if photo is None: return None
    photo = cv2.resize(photo, (512, 512), interpolation=cv2.INTER_AREA); chain = read(k)[2].astype(np.uint8); clean = cv2.inpaint(photo, cv2.dilate(chain, np.ones((9, 9), np.uint8)), 5, cv2.INPAINT_TELEA)
    for p in [e for e in (one["left"], one["right"]) if e] if one else ():
        c = tuple(int(v) for v in p); cv2.circle(photo, c, 9, (255, 255, 255), -1); cv2.circle(photo, c, 6, (0, 200, 0), -1)
    if not one: photo[chain > 0] = (0, 0, 255)
    both = cv2.resize(np.hstack([photo, clean]), (2 * size, size), interpolation=cv2.INTER_AREA)
    for c, w in (((255, 255, 255), 3), ((0, 0, 0), 1)): cv2.putText(both, f"{k} {text}", (5, size - 7), 0, 0.42, c, w)
    return both

def sheet(tiles, across, file):
    tiles = [t for t in tiles if t is not None]
    if not tiles: return
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % across)
    cv2.imwrite(f"{OUT}/{file}", np.vstack([np.hstack(tiles[i:i + across]) for i in range(0, len(tiles), across)]), [cv2.IMWRITE_JPEG_QUALITY, 88])

pick = random.Random(7)
sheet([tile(f["id"], f, "/".join(w or "-" for w in f["hidden_by"])) for f in pick.sample(found, min(30, len(found)))], 5, "usable.jpg")
sheet([tile(k, None, say) for k, say in pick.sample(dropped, min(15, len(dropped)))], 5, "dropped.jpg")
json.dump({"outlined": len(names), "usable": len(found), "all": dict(reasons), "hidden_by": dict(hidden)}, open(f"{OUT}/counts.json", "w"), indent=1)
with zipfile.ZipFile(f"{OUT}/check-these.zip", "w") as pack_out:
    for f in ("usable.jpg", "dropped.jpg", "counts.json"):
        if os.path.exists(f"{OUT}/{f}"): pack_out.write(f"{OUT}/{f}", f)
# 4. Only what training needs, small enough to upload: each usable photo, its chain, and a map of what is where. Keep it private.
with zipfile.ZipFile(f"{OUT}/train-pack.zip", "w") as small:
    kept = []
    for one in found:
        k = one["id"]; photo = picture(f"CelebA-HQ-img/{k}.jpg")
        if photo is None: continue
        photo = cv2.resize(photo, (768, 768), interpolation=cv2.INTER_AREA); what = np.zeros((512, 512), np.uint8)
        for v, part in enumerate(("skin", "neck", "cloth", "hair", "neck_l"), 1): what[outline(k, part)] = v        # 1 face, 2 neck, 3 clothes, 4 hair, 5 necklace
        small.writestr(f"photos/{k}.jpg", cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()); small.writestr(f"maps/{k}.png", cv2.imencode(".png", what)[1].tobytes()); kept.append(one)
    small.writestr("points.json", json.dumps({"size": 512, "source": "CelebAMask-HQ, non-commercial research only", "photos": kept}))
print("train-pack.zip:", len(kept), "photos,", round(os.path.getsize(f"{OUT}/train-pack.zip") / 1e6), "MB")
try:
    from IPython.display import display, Image, FileLink
    if os.path.exists(f"{OUT}/usable.jpg"): display(Image(f"{OUT}/usable.jpg"))
    os.chdir(os.path.dirname(OUT)); display(FileLink(f"{os.path.basename(OUT)}/check-these.zip"))
except ImportError: pass
print("DONE. Download check-these.zip and put it in the project.")
