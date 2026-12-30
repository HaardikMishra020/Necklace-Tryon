# NECK POINTS, CELL 2 of 3: train two small models to point at where a necklace goes behind a bare neck, and keep the better one.
# Dataset: CelebAMask-HQ, 1,656 portraits, for non-commercial research only: https://github.com/switchablenorms/CelebAMask-HQ. The app uses the later model from cell_2b_train.py.
# Before running: upload train-pack.zip as a PRIVATE Kaggle dataset and attach it (Add Input). Settings: GPU T4, Internet on.
# The photos are for non-commercial research only, so the trained model is a trial and must not go into a product.
import os, io, json, glob, math, random, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
FAKE = os.environ.get("NECK_FAKE") == "1"                       # a quick dry run without real weights
INPUT, OUT = os.environ.get("NECK_INPUT", "/kaggle/input"), os.environ.get("NECK_OUT", "/kaggle/working/neck-model")
EPOCHS, BATCH, SEED, PX_PER_CM = (1 if FAKE else 40), (4 if FAKE else 32), 7, 20.1      # PX_PER_CM: these photos are lined up on the face, so one scale fits all roughly
WHY = ["edge", "hair", "clothes"]; os.makedirs(OUT, exist_ok=True); random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); cv2.setNumThreads(1)
gpu = torch.cuda.is_available(); device = "cuda" if gpu else "cpu"
if not gpu and not FAKE: raise SystemExit("Turn the GPU on first: Settings > Accelerator > GPU T4")

# 1. Photos and points
places = [(d, f) for d, _, fs in os.walk(INPUT) for f in fs if f == "train-pack.zip" or (f == "points.json" and os.path.isdir(f"{d}/photos"))]
if not places: raise SystemExit("train-pack.zip was not found. Attach your private dataset with Add Input.")
where, what = sorted(places, key=lambda p: p[1])[0]
if what == "points.json": get = lambda n: open(f"{where}/{n}", "rb").read()
else: box = zipfile.ZipFile(f"{where}/{what}"); get = box.read
people = json.loads(get("points.json"))["photos"]
if FAKE: people = people[:60]
part = lambda k: (lambda v: "test" if v < 12 else "check" if v < 24 else "learn")(zlib.crc32(str(k).encode()) % 100)      # always the same split
sets = {s: [p for p in people if part(p["id"]) == s] for s in ("learn", "check", "test")}; print({s: len(v) for s, v in sets.items()})

raw = {p["id"]: (get(f"photos/{p['id']}.jpg"), get(f"maps/{p['id']}.png")) for p in people}
photo = lambda k: cv2.resize(cv2.imdecode(np.frombuffer(raw[k][0], np.uint8), 1), (512, 512), interpolation=cv2.INTER_AREA)
chain = lambda k: (cv2.imdecode(np.frombuffer(raw[k][1], np.uint8), 0) == 5).astype(np.uint8)
def bare(job):
    """The chain painted out. Someone else's chain shape is painted out too, a little moved, so that traces of painting do not give the answer away."""
    k, other, move = job; hole = cv2.dilate(chain(k), np.ones((9, 9), np.uint8))
    if other is not None: hole |= cv2.warpAffine(cv2.dilate(chain(other), np.ones((9, 9), np.uint8)), np.float32([[1, 0, move[0]], [0, 1, move[1]]]), (512, 512))
    return cv2.inpaint(photo(k), hole, 5, cv2.INPAINT_TELEA)
learn_ids = [p["id"] for p in sets["learn"]]; dice = random.Random(SEED); began = time.time()
def jobs(s, n): return [(p["id"], dice.choice(learn_ids), (dice.randint(-45, 45), dice.randint(-45, 25))) for p in sets[s] for _ in range(n)]
clean = {}
with ThreadPoolExecutor(os.cpu_count()) as pool:
    for s, n in (("learn", 2), ("check", 1), ("test", 1)):
        todo = jobs(s, n)
        for job, img in zip(todo, pool.map(bare, todo)): clean.setdefault(job[0], []).append(img)
print(f"chains painted out in {time.time() - began:.0f} s")

class Necks(Dataset):
    """An upright 3:4 view of each photo. For learning it is moved, turned, zoomed, mirrored and relit at random."""
    def __init__(self, rows, size, learn): self.rows, self.size, self.learn = rows, size, learn
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        p, (H, W), r = self.rows[i], self.size, random; img = r.choice(clean[p["id"]]) if self.learn else clean[p["id"]][0]
        pts = np.array([p[s] or (np.nan, np.nan) for s in ("left", "right")], np.float32); why = [WHY.index(w) if w else -1 for w in p["hidden_by"]]; k = W / 384
        angle, zoom, dx, dy = (r.uniform(-15, 15), r.uniform(.75, 1.25), r.uniform(-35, 35), r.uniform(-90, 30)) if self.learn else (0, 1, 0, 0)
        M = cv2.getRotationMatrix2D((256, 300), angle, zoom * k); M[:, 2] += (W / 2 - 256 + dx * k, H * 300 / 512 - 300 + dy * k)
        edge = dict(borderMode=cv2.BORDER_REPLICATE) if not self.learn or r.random() < .5 else dict(borderValue=[r.randint(0, 255)] * 3)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if zoom * k < 1 else cv2.INTER_LINEAR, **edge); pts = pts @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32)
        if self.learn:
            if r.random() < .5: img = img[:, ::-1].copy(); pts[:, 0] = W - 1 - pts[:, 0]; pts, why = pts[::-1].copy(), why[::-1]
            f = img.astype(np.float32) * r.uniform(.55, 1.4) + r.uniform(-20, 20); grey = f.mean(2, keepdims=True); f = grey + (f - grey) * r.uniform(.5, 1.4); f = f * np.float32([r.uniform(.88, 1.12) for _ in range(3)])
            if r.random() < .3: f = cv2.GaussianBlur(f, (0, 0), r.uniform(.4, 1.6))
            if r.random() < .3: f = f + np.random.normal(0, r.uniform(2, 10), f.shape).astype(np.float32)
            img = np.clip(f, 0, 255).astype(np.uint8)
        x = (img[..., ::-1].astype(np.float32) / 255 - (.485, .456, .406)) / (.229, .224, .225); pts = pts / (W, H)
        ok = np.isfinite(pts).all(1) & (np.nan_to_num(pts, nan=-1) > 0.01).all(1) & (np.nan_to_num(pts, nan=2) < 0.99).all(1)
        return torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32)), torch.from_numpy(np.where(ok[:, None], np.nan_to_num(pts), 0).astype(np.float32)), torch.from_numpy(ok), torch.tensor([w if o else -1 for w, o in zip(why, ok)])

# 2. The two models: a ready-trained body and the same small new head
MAP = (64, 48)
class Net(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind = kind
        if kind == "vitpose":
            from transformers import VitPoseForPoseEstimation, VitPoseBackboneConfig, VitPoseConfig
            self.size = (256, 192); self.grid = (16, 12)
            self.body = VitPoseForPoseEstimation(VitPoseConfig(backbone_config=VitPoseBackboneConfig(hidden_size=384, num_hidden_layers=2, num_experts=6, part_features=96, out_indices=[2]))).backbone if FAKE else VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-small", torch_dtype=torch.float32).backbone
        else:
            from transformers import Dinov2Model, Dinov2Config
            self.size = (448, 336); self.grid = (32, 24); self.body = Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=2, num_attention_heads=6, image_size=518, patch_size=14)) if FAKE else Dinov2Model.from_pretrained("facebook/dinov2-small", torch_dtype=torch.float32)
            self.body.requires_grad_(False)
        up = lambda a, b: nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.GELU())
        self.start = nn.Sequential(nn.Conv2d(384, 192, 3, padding=1), nn.GroupNorm(8, 192), nn.GELU(), nn.Dropout2d(.1)); self.grow = nn.Sequential(*([up(192, 128), up(128, 128)] if kind == "vitpose" else [up(192, 128)])); self.spot = nn.Conv2d(128, 2, 1); self.why = nn.Linear(128, 3)
    def forward(self, x):
        if self.kind == "vitpose": f = self.body(x, dataset_index=torch.zeros(len(x), dtype=torch.long, device=x.device)).feature_maps[-1]
        else:
            with torch.no_grad(): f = self.body(x).last_hidden_state[:, 1:]
        f = self.grow(self.start(f.transpose(1, 2).reshape(len(x), 384, *self.grid))); heat = self.spot(f).flatten(2).float()
        return heat, self.why(torch.einsum("bsn,bcn->bsc", heat.softmax(-1).to(f.dtype), f.flatten(2)))

ys, xs = torch.meshgrid((torch.arange(MAP[0]) + .5) / MAP[0], (torch.arange(MAP[1]) + .5) / MAP[1], indexing="ij"); spots = torch.stack([xs, ys], -1).reshape(-1, 2).to(device)
def off(pts): d = (spots[None, None] - pts[:, :, None]) * torch.tensor([MAP[1], MAP[0]], device=device); return d.pow(2).sum(-1)
def read(heat):
    """The point, averaged over the few cells round the strongest one, and how sure the model is (share of the map within about 1 cm)."""
    p = heat.softmax(-1); top = spots[p.argmax(-1)]; near = off(top) < 3.5 ** 2; q = p * near; sure = q.sum(-1); return (q[..., None] * spots).sum(-2) / sure[..., None].clamp_min(1e-6), sure

def judge(net, rows):
    net.eval(); E, S, G, OK, Y = [], [], [], [], []
    with torch.no_grad():
        for x, pts, ok, why in DataLoader(Necks(rows, net.size, False), BATCH):
            with torch.autocast(device, enabled=gpu): heat, say = net(x.to(device))
            p, sure = read(heat); e = ((p.cpu() - pts) * torch.tensor([384., 512.])).norm(dim=-1) / PX_PER_CM
            E.append(torch.where(ok, e, torch.nan)); S.append(sure.cpu()); G.append(p.cpu()); OK.append(ok); Y.append((say.argmax(-1).cpu() == why)[ok].float())
    return torch.cat(E).numpy(), torch.cat(S).numpy(), torch.cat(G).numpy(), float(torch.cat(Y).mean())
def words(e): v = e[np.isfinite(e)]; return {"middle_cm": round(float(np.median(v)), 2), "average_cm": round(float(v.mean()), 2), "over_2cm_percent": round(100 * float((v > 2).mean()), 1)}

def train(kind):
    net = Net(kind).to(device); new = [p for n, p in net.named_parameters() if not n.startswith("body.")]; old = [p for p in net.body.parameters() if p.requires_grad]
    groups = [{"params": new, "lr": 1e-3}] + ([{"params": old, "lr": 4e-5}] if old else []); opt = torch.optim.AdamW(groups, weight_decay=.05)
    load = DataLoader(Necks(sets["learn"], net.size, True), BATCH, shuffle=True, drop_last=True, num_workers=0 if FAKE else 4, worker_init_fn=lambda i: (random.seed(torch.initial_seed() % 2**32), np.random.seed(torch.initial_seed() % 2**32)))
    steps = EPOCHS * len(load); plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * .5 * (1 + math.cos(math.pi * min(1, s / steps)))); scaler = torch.amp.GradScaler("cuda", enabled=gpu); best, keep, began = 1e9, None, time.time()
    if gpu: torch.cuda.reset_peak_memory_stats()
    for epoch in range(EPOCHS):
        net.train(); total = 0
        if kind == "dino": net.body.eval()
        for x, pts, ok, why in load:
            x, pts, ok, why = (v.to(device, non_blocking=True) for v in (x, pts, ok, why))
            with torch.autocast(device, enabled=gpu): heat, say = net(x)
            aim = torch.softmax(-off(pts) / (2 * 1.5 ** 2), -1); miss = -(aim * heat.log_softmax(-1)).sum(-1); loss = (miss * ok).sum() / ok.sum().clamp_min(1) + .2 * F.cross_entropy(say.float().reshape(-1, 3), why.reshape(-1), ignore_index=-1)
            if not torch.isfinite(loss): opt.zero_grad(); continue
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.); scaler.step(opt); scaler.update(); plan.step(); total += loss.item()
        e = judge(net, sets["check"])[0]; now = words(e)
        if now["average_cm"] < best: best, keep = now["average_cm"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 5 == 4 or epoch == EPOCHS - 1: print(f"{kind} round {epoch + 1}/{EPOCHS}: loss {total / len(load):.2f}, check photos {now}", flush=True)
    net.load_state_dict(keep); info = {"minutes": round((time.time() - began) / 60, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if gpu else 0, "check": words(judge(net, sets["check"])[0])}
    torch.save({"kind": kind, "size": net.size, "why": WHY, "weights": {k: v.half() if v.is_floating_point() else v for k, v in keep.items()}}, f"{OUT}/neck-{kind}.pt"); return net, info

# 3. Train both, pick by the check photos, then one look at the locked test photos
nets, report = {}, {"photos": {s: len(v) for s, v in sets.items()}, "models": {}}
middle = np.nanmean([[p[s] or (np.nan, np.nan) for s in ("left", "right")] for p in sets["learn"]], 0); guess = np.array([[np.linalg.norm(np.subtract(p[s], middle[i])) / PX_PER_CM if p[s] else np.nan for i, s in enumerate(("left", "right"))] for p in sets["test"]]); report["always_guessing_the_average_spot"] = words(guess)
for kind in ("vitpose", "dino"): nets[kind], report["models"][kind] = train(kind)
report["winner"] = min(report["models"], key=lambda k: report["models"][k]["check"]["average_cm"])
for kind, net in nets.items():
    e, sure, spot, hid = judge(net, sets["test"]); m = report["models"][kind]; m["test"] = words(e); m["what_hides_it_right_percent"] = round(100 * hid)
    v = np.isfinite(e); order = np.argsort(-sure[v]); m["test_surest_80_percent"] = words(e[v][order[:max(1, int(.8 * len(order)))]])
    T = []
    for i in random.Random(3).sample(range(len(sets["test"])), min(24, len(sets["test"]))):
        p = sets["test"][i]; img = clean[p["id"]][0][:, 64:448].copy()
        for s, (gx, gy) in zip(("left", "right"), spot[i]):
            if p[s]: cv2.circle(img, (int(p[s][0] - 64), int(p[s][1])), 8, (0, 200, 0), 3)
            cv2.circle(img, (int(gx * 384), int(gy * 512)), 5, (255, 255, 255), -1); cv2.circle(img, (int(gx * 384), int(gy * 512)), 4, (0, 0, 255), -1)
        cv2.putText(img, f"{p['id']}  " + " / ".join("-" if np.isnan(a) else f"{a:.1f} cm" for a in e[i]), (6, 20), 0, .5, (255, 255, 255), 3); cv2.putText(img, f"{p['id']}  " + " / ".join("-" if np.isnan(a) else f"{a:.1f} cm" for a in e[i]), (6, 20), 0, .5, (0, 0, 0), 1); T.append(img)
    T += [np.full_like(T[0], 255)] * (-len(T) % 8); cv2.imwrite(f"{OUT}/test-{kind}.jpg", cv2.resize(np.vstack([np.hstack(T[i:i + 8]) for i in range(0, len(T), 8)]), None, fx=.75, fy=.75, interpolation=cv2.INTER_AREA))
json.dump(report, open(f"{OUT}/report.json", "w"), indent=1); print(json.dumps(report, indent=1))
done = os.path.join(os.path.dirname(OUT), "neck-result.zip")
with zipfile.ZipFile(done, "w") as z:
    for f in sorted(os.listdir(OUT)): z.write(f"{OUT}/{f}", f)
print("DONE. Download neck-result.zip,", round(os.path.getsize(done) / 1e6), "MB, and put it in the project. In the pictures green rings are the true points, red dots the model's.")
try:
    from IPython.display import display, FileLink; os.chdir(os.path.dirname(done)); display(FileLink("neck-result.zip"))
except ImportError: pass
