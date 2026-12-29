"""The Kaggle cell's own loading and cut-out code, run with pretend torch and downloads: does it start, survive a missing model, and answer?"""
import contextlib, json, os, subprocess, sys, threading, time, types
import numpy as np
from pathlib import Path
S = Path(sys.argv[1]); box = S / "pretend"; pk = S / "pretend-models/birefnet_hr"; pk.mkdir(parents=True, exist_ok=True)
class T:
    def __init__(s, a): s.a = np.asarray(a)
    def __getattr__(s, n): return lambda *k: s if n in ("to", "half", "float", "cpu") else T(1 / (1 + np.exp(-s.a))) if n == "sigmoid" else s.a
    def __getitem__(s, i): return T(s.a[i])
torch = types.ModuleType("torch"); used = []
@contextlib.contextmanager
def device(c): used.append(c); yield
torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "Pretend GPU", device_count=lambda: 2, mem_get_info=lambda i: ((5 + 9 * i) * 2**30, 15 * 2**30), empty_cache=lambda: None, device=device)
torch.no_grad = contextlib.nullcontext; torch.from_numpy = T; sys.modules["torch"] = torch
hub = types.ModuleType("huggingface_hub"); hub.snapshot_download = lambda *a, **k: str(pk); sys.modules["huggingface_hub"] = hub
st = types.ModuleType("safetensors"); stt = types.ModuleType("safetensors.torch"); stt.load_file = lambda f: {}; sys.modules.update({"safetensors": st, "safetensors.torch": stt})
(pk / "BiRefNet_config.py").write_text("class BiRefNetConfig:\n    def __init__(s, bb_pretrained): pass\n")
(pk / "birefnet.py").write_text("class BiRefNet:\n    def __init__(s, config): pass\n    def load_state_dict(s, d, strict): pass\n    def to(s, d): return s\n    eval = half = lambda s: s\n    def __call__(s, x): print('shape', x.a.shape, 'range %.2f..%.2f' % (x.a.min(), x.a.max())); return [x[:, :1]]\n")
sys.path.insert(0, str(pk.parent)); subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout=""); os.environ["TRYON_BRIDGE"] = str(box); os.environ.pop("TRYON_STAND_IN", None)
G = {"__name__": "__main__", "reader": "old one"}
def later():
    while not (box / "status.json").exists() or json.loads((box / "status.json").read_text())["state"] != "ready": time.sleep(.2)
    print("status:", json.loads((box / "status.json").read_text())["tasks"], "| old model dropped:", "reader" not in G)
    (box / "in/a-photo.jpg").write_bytes(Path("experiments/cutout-test/inputs/pearls-white.jpg").read_bytes()); (box / "in/a.json").write_text(json.dumps({"task": "cutout", "files": ["a-photo.jpg"]})); (box / "in/b.json").write_text(json.dumps({"task": "body", "files": [], "box": [0, 0, 1, 1]}))
    time.sleep(6)
    for n in "ab":
        with np.load(box / f"out/{n}.npz") as z: print(n, {k: (z[k].shape, z[k].dtype.name) if z[k].ndim else str(z[k]) for k in z.files})
    G["alive"].set()
threading.Thread(target=later, daemon=True).start(); exec(compile(Path("tryon/kaggle_gpu_cell.py").read_text(encoding="utf-8"), "cell", "exec"), G); print("cards used:", set(used))
