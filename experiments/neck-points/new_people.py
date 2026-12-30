"""New people with a pendant and a collar, by one copy of the app: new_people.py CODE_FOLDER OUT_FOLDER. One photo at a time, with the saved 3D bodies."""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import cv2, numpy as np; cv2.setNumThreads(1)
import body3d, place_necklace as pl, prepare_necklace as pn, read_person as rp
T, OUT = Path("tryon-data/test-photos"), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
def free(): return int(subprocess.run(["powershell", "-NoProfile", "-Command", "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1KB)"], capture_output=True, text=True).stdout)
W = hasattr(rp, "by_model")
for i, ph in enumerate(sorted(p for p in (T / "new-people").iterdir() if p.is_file())):
    for _ in range(12):
        if free() >= 2560: break
        time.sleep(5)
    else: sys.exit("stopped: less than 2.5 GB of memory is free")
    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        im = pn.load(ph)
        for n in sys.argv[3:] or ("silver-blue-pendant", "collar-silver-white"):
            N, o = Path("tryon-data/necklaces") / n, Path(tmp) / f"p-{n}"
            try:
                way = [rp.by_model(json.loads((N / "necklace.json").read_text()), pl.LENGTH_CM)] if W else []
                rp.detect(ph, o, *way); shutil.copy(T / "new-people-3d" / (hashlib.sha256(ph.read_bytes()).hexdigest()[:12] + ".npz"), o / "body.npz"); body3d.add(im, o)
                j = json.loads((o / "person.json").read_text()); a = rp.extend(ph, o, Path(tmp) / f"a-{n}", pl.room(o, N)); pl.wear(a, N, Path(tmp) / n)
            except (SystemExit, Exception) as e: print(i, n, "| refused:", repr(e)[:150], flush=True); continue
            full = im[..., :3].copy(); r = cv2.imread(str(Path(tmp) / n / "result.png")); x, y = j["crop_at"]; full[y:y + r.shape[0], x:x + r.shape[1]] = r
            cv2.imwrite(str(OUT / f"{i}-{n}.png"), full); print(i, n, j["hide_how"], j.get("model_sure"), "%.0f s" % (time.time() - t), flush=True)
