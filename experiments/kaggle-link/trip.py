"""The link itself, against the stand-in Kaggle: normal trips and everything that can go wrong."""
import os, subprocess, sys, time, json
os.environ["TRYON_KAGGLE_TEST"] = "1"; sys.path.insert(0, "tryon")
from pathlib import Path
import kaggle_link as kl
S = Path(sys.argv[1]); kl.SAVED = S / "link.json"; A = "http://127.0.0.1:8899/k/123/secret/proxy"; py = sys.executable
def fails(what, f):
    t = time.time()
    try: r = f(); print("PROBLEM, no failure:", what, r)
    except kl.NoAnswer as e: print(f"ok  {what}: {e} [{time.time() - t:.1f} s]")
fails("not a Kaggle address", lambda: kl.connect("https://example.com/k/1/proxy")); fails("nonsense", lambda: kl.connect("hello")); fails("look-alike", lambda: kl.connect("https://evilkaggle.net/x"))
fails("server off", lambda: kl.connect(A)); print("   kept nothing:", kl.current() is None)
srv = subprocess.Popen([py, "experiments/kaggle-link/fake_server.py", str(S / "kroot"), "8899"]); time.sleep(1)
fails("wrong address", lambda: kl.connect("http://127.0.0.1:8899/k/999/proxy")); print("   kept nothing:", kl.current() is None)
fails("cell not running", lambda: kl.connect(A)); print("   address kept:", kl.current() is not None, kl.status())
env = {**os.environ, "TRYON_BRIDGE": str(S / "kroot/tryon-bridge"), "TRYON_STAND_IN": "experiments/kaggle-link/stand_in.py", "TRYON_SAM": "experiments/sam3d", "PYTHONUNBUFFERED": "1"}
cell = subprocess.Popen([py, "tryon/kaggle_gpu_cell.py"], env=env); time.sleep(4); print("ok  ready:", kl.status())
try:
    photo = Path("experiments/sam3d/photos/w6.jpg").read_bytes()
    for i in range(2): t = time.time(); r = kl.current().job("body", {"photo.jpg": photo}, {"box": [0, 0, 1000, 1350]}); print("ok  trip", i + 1, {k: v.shape for k, v in r.items()}, f"{time.time() - t:.1f} s")
    print("   left on Kaggle:", os.listdir(S / "kroot/tryon-bridge/in"), os.listdir(S / "kroot/tryon-bridge/out"))
    fails("photo it cannot read", lambda: kl.current().job("body", {"photo.jpg": b"junk"}, {"box": [0, 0, 1, 1]})); fails("unknown task", lambda: kl.current().job("dance", {}, {}))
    r = kl.current().job("body", {"photo.jpg": photo}, {"box": [0, 0, 1000, 1350]}); print("ok  still works after failures"); kl._link = None; print("ok  after a restart of the app:", kl.status())
    kl.SILENT_S = 6; cell.kill(); cell.wait(); time.sleep(8); fails("cell died", lambda: kl.current().job("body", {"photo.jpg": photo}, {"box": [0, 0, 1, 1]}))
finally: cell.kill(); srv.kill()
srv.wait(); fails("session ended", lambda: kl.current().job("body", {"photo.jpg": photo}, {"box": [0, 0, 1, 1]})); kl.disconnect(); print("ok  disconnected:", kl.status(), kl.SAVED.exists())
