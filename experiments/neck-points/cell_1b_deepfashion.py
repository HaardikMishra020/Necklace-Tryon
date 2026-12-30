# NECK POINTS, CELL 1b: download DeepFashion-MultiModal on Kaggle, keep the photos where a chain leaves the neck in plain sight, pack them small.
# Settings: Internet ON, no GPU needed. Keep the notebook PRIVATE: the photos are for non-commercial research and may not be passed on.
I_READ_AND_ACCEPT_THE_TERMS = False      # https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html  -> set to True once you accept them
import os, io, re, json, time, zipfile, random, collections, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image
if not I_READ_AND_ACCEPT_THE_TERMS and os.environ.get("NECK_TERMS") != "1": raise SystemExit("Read the terms at the link above, then set I_READ_AND_ACCEPT_THE_TERMS = True")
TMP, OUT = os.environ.get("NECK_TMP", "/kaggle/tmp"), os.environ.get("NECK_OUT", "/kaggle/working"); os.makedirs(TMP, exist_ok=True); os.makedirs(OUT, exist_ok=True); cv2.setNumThreads(1)
FACE, SKIN, HAIR, NECK, CLOTHES = 14, 15, 13, 20, (1, 2, 4, 21, 9, 23)

# 1. Download (goes on where it stopped if the connection drops)
def fetch(name, key):
    path, url, tries = f"{TMP}/{name}", f"https://drive.usercontent.google.com/download?id={key}&export=download&confirm=t", 0
    if os.path.exists(path) and zipfile.is_zipfile(path): print(name, "is already here"); return path
    while True:
        have = os.path.getsize(path) if os.path.exists(path) else 0
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-"}), timeout=60) as r:
                if "html" in r.headers.get("Content-Type", ""): raise SystemExit(f"Google Drive refuses {name} right now (download limit). Try again later, or tell Claude.")
                if r.status != 206: have = 0
                size = have + int(r.headers["Content-Length"]); shown = have
                with open(path, "ab" if have else "wb") as f:
                    while part := r.read(1 << 22):
                        f.write(part); have += len(part)
                        if have - shown > 1e9: shown = have; print(f"{name}: {have / 1e9:.1f} of {size / 1e9:.1f} GB", flush=True)
            if have >= size and zipfile.is_zipfile(path): print(f"{name}: done, {size / 1e9:.2f} GB"); return path
        except OSError as e: print("connection dropped, going on:", str(e)[:80])
        tries += 1
        if tries > 15: raise SystemExit(f"{name} could not be downloaded. Run the cell again: it goes on where it stopped.")
        time.sleep(5)
began = time.time(); outlines = zipfile.ZipFile(fetch("parsing.zip", "1r-5t-VgDaAQidZLVgWtguaG7DvMoyUv9")); photos = zipfile.ZipFile(fetch("images.zip", "1U2PljA7NE57jcSSzPs21ZurdIPXdYZtN")); print(f"download {(time.time() - began) / 60:.1f} min")

# 2. Sort: where does the chain leave the neck?
def pick(k, m):
    """The two ends of the necklace, or the reason why this photo is no use."""
    if "3_back" in k or "2_side" in k: return "back or side view"
    n, f = m == NECK, m == FACE
    if n.sum() < 15: return "no necklace"
    if f.sum() < 200: return "no face"
    ys, xs = np.where(n); fy, fx = np.where(f); h, w = m.shape; chin = np.percentile(fy, 99.5); u = (chin - np.percentile(fy, .5)) / 17.0       # about pixels per cm
    if fy.min() < 3 or fx.min() < 3 or fx.max() >= w - 3: return "face cut off"
    if ys.max() >= h - 3 or xs.min() < 3 or xs.max() >= w - 3: return "runs out of the picture"
    size = max(3, int(u * 1.2)) | 1; c, l, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(n.astype(np.uint8), np.ones((size, size), np.uint8))); big = 1 + int(np.argmax([(n & (l == i)).sum() for i in range(1, c)])); total = len(ys); ys, xs = np.where(n & (l == big))
    if len(ys) / total <= .6: return "in pieces"
    mid = xs[ys >= np.percentile(ys, 92)].mean(); low = ys.max(); ends = []
    for side in (xs < mid, xs > mid):
        if side.sum() < 4: return "one side only"
        i = np.argmin(ys[side]); x, y = int(xs[side][i]), int(ys[side][i]); R = max(3, int(.8 * u)); p = m[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1]
        near = {"hair": (p == HAIR).mean(), "clothes": np.isin(p, CLOTHES).mean(), "edge": (p == 0).mean(), "face": (p == FACE).mean()}; why = max(near, key=near.get); ends.append((x, y, why if near[why] > .06 else "bare skin"))
    top = min(y for _, y, _ in ends); drop = (low - top) / u
    if low - max(y for _, y, _ in ends) <= 0 and drop <= 1 or drop <= 1: return "hardly a chain"
    if np.median([(np.diff(np.r_[0, n[int(top + q * (low - top))].astype(int)]) == 1).sum() for q in (.25, .4, .55)]) > 2: return "several chains at once"
    if ends[1][0] - ends[0][0] < 4 * u: return "no end at the neck"
    good = []
    for x, y, why in ends: R = int(2 * u); p = m[max(0, y - R):y + R, max(0, x - R):x + R]; good.append(bool(why not in ("bare skin", "face") and y - top < 4 * u and -2 < (y - chin) / u < 11 and (p == SKIN).mean() > .08))
    if not any(good): return "no end at the neck"
    return dict(left=ends[0][:2] if good[0] else None, right=ends[1][:2] if good[1] else None, hidden_by=[e[2] if g else None for e, g in zip(ends, good)], drop_cm=round(float(drop), 2), px_per_cm=round(float(u), 3), face=[int(fx.min()), int(fy.min()), int(fx.max()), int(fy.max())])

def one(job):
    """Judge one photo; if it is good, cut out head, shoulders and chest (about 44 cm wide) with its outline."""
    k, data = job; m = np.array(Image.open(io.BytesIO(data))); v = pick(k, m)
    if isinstance(v, str): return k, v, None
    u, (x0, y0, x1, y1) = v["px_per_cm"], v["face"]; H, W = m.shape; a, b = max(0, int((x0 + x1) / 2 - 22 * u)), max(0, int(y0 - 12 * u)); c, d = min(W, int((x0 + x1) / 2 + 22 * u)), min(H, int(y1 + 30 * u)); move = lambda p: [p[0] - a, p[1] - b] if p else None
    return k, dict(v, id=k, left=move(v["left"]), right=move(v["right"]), face=[x0 - a, y0 - b, x1 - a, y1 - b]), (m[b:d, a:c], (a, b, c, d))
names = [n for n in outlines.namelist() if n.endswith("_segm.png")]; limit = int(os.environ.get("NECK_LIMIT", 0)); names = names[:limit] if limit else names; where = {os.path.basename(n)[:-4]: n for n in photos.namelist() if n.endswith(".jpg")}
kept, why_not, missing, began = [], collections.Counter(), 0, time.time(); pack = zipfile.ZipFile(f"{OUT}/deepfashion-pack.zip", "w")
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for i in range(0, len(names), 400):
        for k, v, cut in pool.map(one, [(os.path.basename(n)[:-9], outlines.read(n)) for n in names[i:i + 400]]):
            if cut is None: why_not[v] += 1; continue
            if k not in where: missing += 1; continue
            m, (a, b, c, d) = cut; im = cv2.imdecode(np.frombuffer(photos.read(where[k]), np.uint8), 1)
            if im is None or im.shape[0] < d or im.shape[1] < c: missing += 1; continue
            pack.writestr(f"photos/{k}.jpg", cv2.imencode(".jpg", im[b:d, a:c], [1, 95])[1].tobytes()); pack.writestr(f"maps/{k}.png", cv2.imencode(".png", m)[1].tobytes()); kept.append(v)
        if i % 4000 == 0: print(f"sorted {min(i + 400, len(names))} of {len(names)}, kept {len(kept)}", flush=True)
pack.writestr("points.json", json.dumps({"photos": kept})); pack.close()

# 3. A sheet to check by eye
def tile(v):
    im = cv2.imdecode(np.frombuffer(zipfile.ZipFile(f"{OUT}/deepfashion-pack.zip").read(f"photos/{v['id']}.jpg"), np.uint8), 1); u = v["px_per_cm"]; f = v["face"]; s = 300 / (26 * u); M = np.float32([[s, 0, 150 - (f[0] + f[2]) / 2 * s], [0, s, 330 - (f[3] + 14 * u) * s]]); w = cv2.warpAffine(im, M, (300, 330), flags=cv2.INTER_CUBIC, borderValue=(200, 200, 200))
    for p in (v["left"], v["right"]):
        if p: cv2.circle(w, tuple(int(q) for q in M @ (p[0], p[1], 1)), 8, (0, 220, 0), 2)
    cv2.putText(w, f"{v['drop_cm']:.0f} cm", (6, 18), 0, .5, (255, 255, 255), 3); cv2.putText(w, f"{v['drop_cm']:.0f} cm", (6, 18), 0, .5, (0, 0, 0), 1); return w
T = [tile(v) for v in random.Random(5).sample(kept, min(48, len(kept)))]; T += [np.full((330, 300, 3), 255, np.uint8)] * (-len(T) % 8); cv2.imwrite(f"{OUT}/deepfashion-sheet.jpg", np.vstack([np.hstack(T[i:i + 8]) for i in range(0, len(T), 8)]))
print(f"\nUSABLE: {len(kept)} photos, {sum(bool(v['left'] and v['right']) for v in kept)} with both ends; photo missing: {missing}; {(time.time() - began) / 60:.1f} min\nleft out:", dict(why_not))
print(f"DONE. deepfashion-pack.zip is {os.path.getsize(f'{OUT}/deepfashion-pack.zip') / 1e6:.0f} MB and stays here for the training cell. Download only deepfashion-sheet.jpg and send it to Claude.")
try:
    from IPython.display import display, FileLink; os.chdir(OUT); display(FileLink("deepfashion-sheet.jpg")); display(FileLink("deepfashion-pack.zip"))
except ImportError: pass
