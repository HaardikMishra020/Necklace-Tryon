"""Every one of our 15 people with chosen pieces, by one copy of the app: all_people.py CODE READINGS OUT [fast] PIECE...
READINGS keeps what was read from each photo, so redrawing is quick. fast: without the light model. Prints how each end came out."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True; code, keep, out, *P = sys.argv[1:]; sys.path.insert(0, code)
import cv2, numpy as np; cv2.setNumThreads(1)
import body3d, place_necklace as pl, prepare_necklace as pn, read_person as rp
if P[0] == "fast": P = P[1:]; pl.light.match = lambda c, *a: c; pl.light.shade = lambda c, *a: c
RULES = bool(os.environ.get("RULES")) if hasattr(rp, "by_model") else None       # the older app read a person by one method, RULES=1 for collars
T, keep, out = Path("tryon-data"), Path(keep), Path(out); out.mkdir(parents=True, exist_ok=True)
jobs = [(d.name, next(d.glob("photo.*")), d / "body.npz") for d in sorted((T / "tests/people").iterdir())]
jobs += [(f"new{i}", p, T / "test-photos/new-people-3d" / (hashlib.sha256(p.read_bytes()).hexdigest()[:12] + ".npz")) for i, p in enumerate(sorted(q for q in (T / "test-photos/new-people").iterdir() if q.is_file()))]
only = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None
free = lambda: int(subprocess.run(["powershell", "-NoProfile", "-Command", "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)"], capture_output=True, text=True).stdout)
for name, file, body in jobs:
    if only and name not in only: continue
    o = keep / name; im = pn.load(file)
    if not (o / "person.json").exists():
        for _ in range(12):
            if free() >= 2560: break
            time.sleep(5)
        else: sys.exit("stopped: less than 2.5 GB of memory is free")
        rp.detect(file, o, *([] if RULES is None else [not RULES])); shutil.copy(body, o / "body.npz")
    body3d.add(im, o); j = json.loads((o / "person.json").read_text())
    for n in P:
        t = time.time(); N = T / "necklaces" / n; w = out / "work"
        try:
            shutil.rmtree(w, ignore_errors=True); a = rp.extend(file, o, w / "area", pl.room(o, N)); rep = pl.wear(a, N, w / "out")
            full = im[..., :3].copy(); r = cv2.imread(str(w / "out/result.png")); x, y = j["crop_at"]; full[y:y + r.shape[0], x:x + r.shape[1]] = r; cv2.imwrite(str(out / f"{name}-{n}.png"), full)
            e = rep.get("ends", {}); print(name.ljust(5), n[:12].ljust(12), *e.values(), "WARN" if any("may not look right" in v for v in rep["warnings"]) else "", "%.0f s" % (time.time() - t), flush=True)
        except (SystemExit, pn.Unsure) as e: print(name, n, "refused:", e, flush=True)
    json.dump(dict(at=j["crop_at"], ppc=j["px_per_cm"], l=j["hide_left"], r=j["hide_right"]), open(out / f"{name}.json", "w"))
shutil.rmtree(out / "work", ignore_errors=True)
