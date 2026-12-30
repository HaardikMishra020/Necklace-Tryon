# NECK POINTS, CELL 2b: train on the portraits AND the fashion photos, and tell the model how low the chain hangs, so it knows the choker spot and the resting spot.
# Datasets (both for NON-COMMERCIAL RESEARCH only; the photos may not be passed on):
#   CelebAMask-HQ, 1,656 portraits            https://github.com/switchablenorms/CelebAMask-HQ
#   DeepFashion-MultiModal, 2,378 photos      https://github.com/yumingj/DeepFashion-MultiModal
# Starts from DINOv2-Small (facebook/dinov2-small). This cell made tryon/models/neck_points.onnx (by way of to_onnx.py). See README.md.
# Before running: attach BOTH private datasets (train-pack.zip and deepfashion-pack-2.zip) with Add Input. Settings: GPU T4, Internet on.
# The photos are for non-commercial research only: keep the notebook and datasets private; the trained model is a trial and must not go into a product.
import os, re, json, math, random, time, zipfile, zlib, collections
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
FAKE = os.environ.get("NECK_FAKE") == "1"                       # a quick dry run on a few photos
INPUT, OUT = os.environ.get("NECK_INPUT", "/kaggle/input"), os.environ.get("NECK_OUT", "/kaggle/working/neck-model-2"); LIMIT = int(os.environ.get("NECK_LIMIT", 0))
ROUNDS, PER_ROUND, BATCH, SEED = (1, 16, 8, 7) if FAKE else (30, 2400, 32, 7)
CM, SIZE, MAP, X0, Y0, SPAN, REST = 20.1, 448, 64, -64, 130, 640, 6.0      # pixels per cm once lined up; input; heat map; the window; from this drop (cm) the ends are at rest
WHY = ["edge", "hair", "clothes"]; os.makedirs(OUT, exist_ok=True); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); cv2.setNumThreads(1)
gpu = torch.cuda.is_available(); device = "cuda" if gpu else "cpu"
if not gpu and not FAKE: raise SystemExit("Turn the GPU on first: Settings > Accelerator > GPU T4")

# 1. Both sets of photos, whether Kaggle kept them zipped or unpacked them
class Pack:
    def __init__(self, where, zipped): self.box = zipfile.ZipFile(where) if zipped else None; self.where = where; self.names = set(self.box.namelist()) if zipped else None
    def has(self, n): return n in self.names if self.box else os.path.exists(f"{self.where}/{n}")
    def get(self, n): return self.box.read(n) if self.box else open(f"{self.where}/{n}", "rb").read()
packs = {}
for d, _, fs in os.walk(INPUT):
    for p in [Pack(f"{d}/{f}", True) for f in fs if f.endswith(".zip") and "points.json" in zipfile.ZipFile(f"{d}/{f}").namelist()] + ([Pack(d, False)] if "points.json" in fs and os.path.isdir(f"{d}/photos") else []):
        info = json.loads(p.get("points.json")); kind = "portrait" if "size" in info else "fashion"
        if kind == "fashion" and not p.has("lengths.json"): print("Found the first fashion pack; the newer deepfashion-pack-2.zip is needed."); continue
        packs[kind] = (p, info["photos"])
missing = {"portrait": "train-pack.zip", "fashion": "deepfashion-pack-2.zip"}; missing = [v for k, v in missing.items() if k not in packs]
if missing: raise SystemExit("Not found: " + ", ".join(missing) + ". Attach it as a private dataset with Add Input.")

part = lambda k: (lambda v: "test" if v < 12 else "check" if v < 24 else "learn")(zlib.crc32(str(k).encode()) % 100)      # always the same split; the portraits exactly as in cell 2
rows = []
for p in packs["portrait"][1]: rows.append(dict(id=str(p["id"]), set="portrait", part=part(p["id"]), group=str(p["id"]), M=[[1, 0, 0], [0, 1, 0]], pts=[p["left"], p["right"]], why=p["hidden_by"]))
frames = json.loads(packs["fashion"][0].get("frames.json"))
lengths = json.loads(packs["fashion"][0].get("lengths.json")); two = {p["id"] for p in lengths["pairs"]}; unsure = set(lengths["unknown"])      # one neck with a short and a long chain gives two rows
for p in [p for p in packs["fashion"][1] if p["id"] not in two] + lengths["pairs"]:
    if frames.get(p["id"]): g = re.search(r"id_\d+", p["id"])[0]; rows.append(dict(id=p["id"], set="fashion", part=part(g), group=g, M=frames[p["id"]], pts=[p["left"], p["right"]], why=p["hidden_by"], drop=None if p["id"] in unsure else p["drop_cm"] * p["px_per_cm"] * math.hypot(frames[p["id"]][0][0], frames[p["id"]][1][0]) / CM, pair=p["id"] in two))
if LIMIT: rows = [r for s in ("portrait", "fashion") for q, n in (("learn", LIMIT), ("check", LIMIT // 3), ("test", LIMIT // 3)) for r in [r for r in rows if r["set"] == s and r["part"] == q][:n]]

def load(r):
    """Photo, necklace outline and skin tone (angle: over 41 light, 28 medium, 10 tan, below 10 brown and dark); how low the chain hangs, if it can be known."""
    p = packs[r["set"]][0]; im = cv2.imdecode(np.frombuffer(p.get(f"photos/{r['id']}.jpg"), np.uint8), 1); m = cv2.imdecode(np.frombuffer(p.get(f"maps/{r['id']}.png"), np.uint8), 0)
    if r["set"] == "portrait": im = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    chain = (m == (5 if r["set"] == "portrait" else 20)).astype(np.uint8); L, _, b = np.median(cv2.cvtColor((im / 255).astype(np.float32), cv2.COLOR_BGR2LAB)[np.isin(m, (1, 2) if r["set"] == "portrait" else (14, 15))], 0); r["tone"] = math.degrees(math.atan2(L - 50, b))
    if r["set"] == "portrait":
        ys = np.where(chain.any(1))[0]; seen = (ys.max() - min(q[1] for q in r["pts"] if q)) / CM; r["drop"] = seen if ys.max() < 508 or seen >= REST else None      # runs out of the picture: unknown, unless it already hangs low enough to be at rest
    return im, chain
def bare(job):
    """The chain painted out, and someone else's chain shape too, a little moved, so that traces of painting do not give the answer away."""
    r, im, chain, other, move = job; n = 9 if r["set"] == "portrait" else 5; hole = cv2.dilate(chain, np.ones((n, n), np.uint8)); h, w = hole.shape
    if other is not None: hole |= cv2.warpAffine(cv2.dilate(other, np.ones((n, n), np.uint8)), np.float32([[w / other.shape[1], 0, move[0] * w], [0, w / other.shape[1], move[1] * w]]), (w, h), flags=cv2.INTER_NEAREST)
    return cv2.inpaint(im, hole, 5 if r["set"] == "portrait" else 3, cv2.INPAINT_TELEA)
began = time.time(); dice = random.Random(SEED)
with ThreadPoolExecutor(2 if FAKE else os.cpu_count()) as pool:
    for r, (im, chain) in zip(rows, pool.map(load, rows)): r["im"], r["chain"] = im, chain
    learners = {s: [r["chain"] for r in rows if r["set"] == s and r["part"] == "learn"] for s in packs}; jobs = [(r, r["im"], r["chain"], dice.choice(learners[r["set"]]), (dice.uniform(-.09, .09), dice.uniform(-.09, .05))) for r in rows for _ in range(2 if r["part"] == "learn" and r["set"] == "portrait" else 1)]
    for r in rows: r["clean"] = []
    for job, img in zip(jobs, pool.map(bare, jobs)): job[0]["clean"].append(img)
for r in rows: del r["im"], r["chain"]
sets = {q: [r for r in rows if r["part"] == q] for q in ("learn", "check", "test")}; print({q: dict(collections.Counter(r["set"] for r in v)) for q, v in sets.items()}, f"| ready in {time.time() - began:.0f} s | chain length known: {sum(r['drop'] is not None for r in rows)} of {len(rows)}")

class Necks(Dataset):
    """The lined-up view, 32 cm wide with neck and shoulders. For learning it is moved, turned, zoomed, mirrored, relit, blurred and cut off at random."""
    def __init__(self, rows, learn, drop="real"): self.rows, self.learn, self.drop = rows, learn, drop
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        p, r, k = self.rows[i], random, SIZE / SPAN; img = r.choice(p["clean"]) if self.learn else p["clean"][0]; pts = np.array([q or (np.nan, np.nan) for q in p["pts"]], np.float64); why = [WHY.index(w) if w else -1 for w in p["why"]]; drop = p["drop"]
        angle, zoom, dx, dy = (r.uniform(-15, 15), r.uniform(.8, 1.2), r.uniform(-45, 45), r.uniform(-45, 45)) if self.learn else (0, 1, 0, 0)
        A = np.vstack([p["M"], [0, 0, 1]]); B = np.vstack([cv2.getRotationMatrix2D((256, 400), angle, zoom), [0, 0, 1]]); C = np.array([[k, 0, (dx - X0) * k], [0, k, (dy - Y0) * k], [0, 0, 1]]); M = (C @ B @ A)[:2]; s = math.hypot(M[0, 0], M[1, 0])
        if self.learn and p["set"] == "portrait" and r.random() < .6: f = r.uniform(.3, .8); h, w = img.shape[:2]; img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)      # as coarse as the fashion photos
        edge = dict(borderMode=cv2.BORDER_REPLICATE) if not self.learn or r.random() < .5 else dict(borderValue=[r.randint(0, 255)] * 3); img = cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, **edge); pts = pts @ M[:, :2].T + M[:, 2]
        if self.learn:
            low = np.nanmax(pts[:, 1])
            if r.random() < .3 and low + 12 < SIZE: img[r.randint(int(low) + 10, SIZE):] = r.randint(0, 255)             # fashion photos cut off below the neck too, like the portraits
            if r.random() < .5: img = img[:, ::-1].copy(); pts[:, 0] = SIZE - 1 - pts[:, 0]; pts, why = pts[::-1].copy(), why[::-1]
            f = img.astype(np.float32) * r.uniform(.5, 1.35) + r.uniform(-20, 20); grey = f.mean(2, keepdims=True); f = grey + (f - grey) * r.uniform(.5, 1.4); f = f * np.float32([r.uniform(.88, 1.12) for _ in range(3)])
            if r.random() < .3: f = cv2.GaussianBlur(f, (0, 0), r.uniform(.4, 1.6))
            if r.random() < .3: f = f + np.random.normal(0, r.uniform(2, 10), f.shape).astype(np.float32)
            img = np.clip(f, 0, 255).astype(np.uint8)
            if drop is not None: drop = None if r.random() < .15 else drop * r.uniform(.9, 1.1)
        if self.drop != "real": drop = self.drop
        x = (img[..., ::-1].astype(np.float32) / 255 - (.485, .456, .406)) / (.229, .224, .225); pts = pts / SIZE; ok = np.isfinite(pts).all(1) & (np.nan_to_num(pts, nan=-1) > .01).all(1) & (np.nan_to_num(pts, nan=2) < .99).all(1); tell = [0., 0.] if drop is None else [1., min(max(drop, 0), REST) / REST]
        return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32)), torch.tensor(tell), torch.from_numpy(np.where(ok[:, None], np.nan_to_num(pts), 0).astype(np.float32)), torch.from_numpy(ok), torch.tensor([w if o else -1 for w, o in zip(why, ok)])

# 2. The model: DINOv2-Small, which won last time, and a head with three answers on each side: the choker spot, the resting spot, and a best guess when the length is not known
class Net(nn.Module):
    def __init__(self, free):
        super().__init__(); from transformers import Dinov2Model
        self.body = Dinov2Model.from_pretrained("facebook/dinov2-small", torch_dtype=torch.float32); self.body.requires_grad_(False); self.free = free
        for n, p in self.body.named_parameters():
            found = re.search(r"layer\.(\d+)\.", n)
            if free and ((found and int(found[1]) >= 12 - free) or n.startswith("layernorm")): p.requires_grad_(True)
        self.start = nn.Sequential(nn.Conv2d(384, 192, 3, padding=1), nn.GroupNorm(8, 192), nn.GELU(), nn.Dropout2d(.1)); self.mix = nn.Sequential(nn.Conv2d(192, 192, 3, padding=1), nn.GroupNorm(8, 192), nn.GELU())
        self.grow = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(192, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU()); self.spot = nn.Conv2d(128, 6, 1); self.why = nn.Linear(128, 3)
    def look(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.free > 0): return self.body(x).last_hidden_state[:, 1:]
    def point(self, f, tell):
        """A chain between a choker (2 cm) and rest (6 cm) lands between the two spots: their maps are blended by its drop."""
        f = self.grow(self.mix(self.start(f.transpose(1, 2).reshape(len(f), 384, 32, 32)))); choker, rest, guess = self.spot(f).flatten(2).float().chunk(3, 1); a = ((tell[:, 1] * REST - 2) / (REST - 2)).clamp(0, 1)[:, None, None]; heat = torch.where(tell[:, :1, None] > 0, (1 - a) * choker + a * rest, guess); return heat, self.why(torch.einsum("bsn,bcn->bsc", heat.softmax(-1).to(f.dtype), f.flatten(2)))
    def forward(self, x, tell): return self.point(self.look(x), tell)

ys, xs = torch.meshgrid((torch.arange(MAP) + .5) / MAP, (torch.arange(MAP) + .5) / MAP, indexing="ij"); spots = torch.stack([xs, ys], -1).reshape(-1, 2).to(device)
off = lambda pts: ((spots[None, None] - pts[:, :, None]) * MAP).pow(2).sum(-1)
def read(heat):
    p = heat.softmax(-1); top = spots[p.argmax(-1)]; q = p * (off(top) < 3.5 ** 2); sure = q.sum(-1); return (q[..., None] * spots).sum(-2) / sure[..., None].clamp_min(1e-6), sure
def loss_of(heat, say, pts, ok, why):
    aim = torch.softmax(-off(pts) / (2 * 1.5 ** 2), -1); miss = -(aim * heat.log_softmax(-1)).sum(-1); return (miss * ok).sum() / ok.sum().clamp_min(1) + .2 * (F.cross_entropy(say.float().reshape(-1, 3), why.reshape(-1), ignore_index=-1) if (why >= 0).any() else 0)
def judge(net, rows, drop="real"):
    net.eval(); P, S, G, OK, Y = [], [], [], [], []
    with torch.no_grad():
        for x, tell, pts, ok, why in DataLoader(Necks(rows, False, drop), BATCH, num_workers=0 if FAKE else 4):
            with torch.autocast(device, enabled=gpu): heat, say = net(x.to(device), tell.to(device))
            p, sure = read(heat); P.append(p.cpu()); S.append(sure.cpu()); G.append(pts); OK.append(ok); Y.append((say.argmax(-1).cpu() == why)[ok].float())
    P, G, OK = torch.cat(P), torch.cat(G), torch.cat(OK); e = (P - G).norm(dim=-1) * SPAN / CM; return torch.where(OK, e, torch.nan).numpy(), torch.cat(S).numpy(), P.numpy(), float(torch.cat(Y).mean())
def words(e): v = e[np.isfinite(e)]; return {"middle_cm": round(float(np.median(v)), 2), "average_cm": round(float(v.mean()), 2), "over_2cm_percent": round(100 * float((v > 2).mean()), 1), "ends": len(v)} if len(v) else {"ends": 0}
def score(e, rows): return float(np.mean([np.nanmean(e[[i for i, r in enumerate(rows) if r["set"] == s]]) for s in packs]))      # both sets count the same

# darker skin, rarer outfits, chokers, two chains on one neck, and the two sets in balance
times = collections.Counter(r["group"] for r in sets["learn"]); W = np.array([(3 if r["tone"] < 10 else 1.7 if r["tone"] < 28 else 1) / times[r["group"]] ** .5 * (4 if r.get("pair") else 1) * (1.5 if r["drop"] is not None and r["drop"] < 4 else 1) for r in sets["learn"]])
for s in packs: here = np.array([r["set"] == s for r in sets["learn"]]); W[here] *= (.6 if s == "fashion" else .4) / W[here].sum()
def train(name, free):
    net = Net(free).to(device); new = [p for n, p in net.named_parameters() if not n.startswith("body.")]; old = [p for p in net.body.parameters() if p.requires_grad]; opt = torch.optim.AdamW([{"params": new, "lr": 1e-3}] + ([{"params": old, "lr": 2e-5}] if old else []), weight_decay=.05)
    load_ = DataLoader(Necks(sets["learn"], True), BATCH, sampler=WeightedRandomSampler(torch.tensor(W), PER_ROUND), drop_last=True, num_workers=0 if FAKE else 4, persistent_workers=not FAKE, worker_init_fn=lambda i: (random.seed(torch.initial_seed() % 2**32), np.random.seed(torch.initial_seed() % 2**32)))
    steps = ROUNDS * len(load_); plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))); scaler = torch.amp.GradScaler("cuda", enabled=gpu); best, keep, began = 1e9, None, time.time()
    if gpu: torch.cuda.reset_peak_memory_stats()
    for turn in range(ROUNDS):
        net.train(); net.body.eval(); total = 0
        for batch in load_:
            x, tell, pts, ok, why = (v.to(device, non_blocking=True) for v in batch)
            with torch.autocast(device, enabled=gpu): heat, say = net(x, tell)
            loss = loss_of(heat, say, pts, ok, why); opt.zero_grad()
            if not torch.isfinite(loss): continue
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); scaler.step(opt); scaler.update(); plan.step(); total += loss.item()
        e = judge(net, sets["check"])[0]; now = score(e, sets["check"])
        if now < best: best, keep = now, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if turn == 0 or turn % 5 == 4 or turn == ROUNDS - 1: print(f"{name} round {turn + 1}/{ROUNDS}: loss {total / len(load_):.2f}, check photos {now:.2f} cm on average (best {best:.2f}), {(time.time() - began) / 60:.0f} min", flush=True)
    net.load_state_dict(keep); torch.save({"kind": "dino-2", "name": name, "size": SIZE, "window": [X0, Y0, SPAN], "rest": REST, "why": WHY, "weights": {k: v.half() if v.is_floating_point() else v for k, v in keep.items()}}, f"{OUT}/neck-{name}.pt"); return net, {"check_cm": round(best, 3), "minutes": round((time.time() - began) / 60, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if gpu else 0}

# 3. Train twice (only the head; the head and the last four layers), pick by the check photos, then one look at the locked test photos
nets, report, test = {}, {"photos": {q: dict(collections.Counter(r["set"] for r in v)) for q, v in sets.items()}, "models": {}}, sets["test"]
for name, free in (("head", 0), ("deep", 4)): nets[name], report["models"][name] = train(name, free)
report["winner"] = min(report["models"], key=lambda k: report["models"][k]["check_cm"])
is_ = lambda f: np.array([bool(f(r)) for r in test])[:, None]; only = lambda e, f: np.where(is_(f), e, np.nan)
for name, net in nets.items():
    e, sure, P, hid = judge(net, test); m = report["models"][name]; blind = judge(net, test, None)[0]; low, high = judge(net, test, 2.0)[2], judge(net, test, REST)[2]; d = lambda r: r["drop"] if r["drop"] is not None else -1
    m["test"] = {"portraits": words(only(e, lambda r: r["set"] == "portrait")), "fashion": words(only(e, lambda r: r["set"] == "fashion")), "fashion_length_not_told": words(only(blind, lambda r: r["set"] == "fashion")), "choker_under_3cm": words(only(e, lambda r: 0 <= d(r) < 3)), "short_3_to_6cm": words(only(e, lambda r: 3 <= d(r) < 6)), "at_rest": words(only(e, lambda r: d(r) >= 6)), "tan": words(only(e, lambda r: 10 <= r["tone"] < 28)), "brown_and_dark": words(only(e, lambda r: r["tone"] < 10))}
    m["what_hides_it_right_percent"] = round(100 * hid); v = np.isfinite(e); m["surest_80_percent"] = words(e[v][np.argsort(-sure[v])[:max(1, int(.8 * v.sum()))]]); c = SPAN / CM
    m["choker_to_rest_cm"] = {"lower_by": round(float(np.median(high[..., 1] - low[..., 1]) * c), 2), "wider_by": round(float(np.median((high[:, 1, 0] - high[:, 0, 0]) - (low[:, 1, 0] - low[:, 0, 0])) * c), 2)}
    T = []; pick = random.Random(3).sample([i for i, r in enumerate(test) if r["set"] == "fashion"], min(20, sum(r["set"] == "fashion" for r in test))) + random.Random(3).sample([i for i, r in enumerate(test) if r["set"] == "portrait"], min(12, sum(r["set"] == "portrait" for r in test)))
    for i in pick:
        r = test[i]; M = np.float64(r["M"]).copy(); M[:, 2] -= (X0, Y0); q = cv2.warpAffine(r["clean"][0], M * .5, (SPAN // 2, SPAN // 2), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); at = lambda p: (int(p[0] * SPAN / 2), int(p[1] * SPAN / 2))
        for s in (0, 1):
            if r["pts"][s]: g = M[:, :2] @ r["pts"][s] + M[:, 2]; cv2.circle(q, (int(g[0] / 2), int(g[1] / 2)), 7, (0, 200, 0), 2)
            for pt, col in ((low[i, s], (255, 120, 0)), (high[i, s], (0, 140, 255)), (P[i, s], (0, 0, 255))): cv2.circle(q, at(pt), 4, (255, 255, 255), -1); cv2.circle(q, at(pt), 3, col, -1)
        t = ("drop ?" if r["drop"] is None else f"drop {r['drop']:.0f}") + "  " + " / ".join("-" if np.isnan(a) else f"{a:.1f}" for a in e[i]) + " cm"; cv2.putText(q, t, (6, 16), 0, .45, (255, 255, 255), 3); cv2.putText(q, t, (6, 16), 0, .45, (0, 0, 0), 1); T.append(q)
    T += [np.full_like(T[0], 255)] * (-len(T) % 8); cv2.imwrite(f"{OUT}/test-{name}.jpg", np.vstack([np.hstack(T[i:i + 8]) for i in range(0, len(T), 8)]))
json.dump(report, open(f"{OUT}/report.json", "w"), indent=1); print(json.dumps(report, indent=1))
done = os.path.join(os.path.dirname(OUT), "neck-result-2.zip")
with zipfile.ZipFile(done, "w") as z:
    for f in sorted(os.listdir(OUT)): z.write(f"{OUT}/{f}", f)
print("DONE. Download neck-result-2.zip,", round(os.path.getsize(done) / 1e6), "MB. In the pictures: green ring = true point, red = the model told the real length, blue = choker spot, orange = resting spot.")
try:
    from IPython.display import display, FileLink; os.chdir(os.path.dirname(done)); display(FileLink("neck-result-2.zip"))
except ImportError: pass
