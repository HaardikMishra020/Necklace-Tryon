"""BiRefNet-lite cut-out of one photo. Stops itself if the computer runs low on memory.
    PYTHONPATH=experiments/cutout-test/lib tryon/.venv/Scripts/python experiments/cutout-test/birefnet.py PHOTO OUT_ALPHA.png
"""
import ctypes, os, sys, threading, time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tryon"))
import prepare_necklace as pn


class Mem(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "abcdefg"]


def free():
    m = Mem(length=ctypes.sizeof(Mem)); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.b / 2 ** 30


T0 = time.time()
low = [free()]
if low[0] < 2.5:
    sys.exit(f"only {low[0]:.1f} GB free, not started")


def guard():
    while True:
        low[0] = min(low[0], free())
        if free() < 1.5:
            print(f"STOPPED: memory low after {time.time() - T0:.1f}s", flush=True); os._exit(9)
        time.sleep(0.2)


threading.Thread(target=guard, daemon=True).start()
image, _ = pn.read(sys.argv[1])
o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; o.enable_cpu_mem_arena = False
o.enable_mem_pattern = False; o.log_severity_level = 3; o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
t = time.time(); s = ort.InferenceSession(str(ROOT / "experiments/cutout-test/models/birefnet_lite_fp16.onnx"), o, providers=["CPUExecutionProvider"])
i = s.get_inputs()[0]; loaded = time.time() - t
print("input", i.shape, i.type, f"after loading {free():.1f} GB free (was {low[0]:.1f} lowest)", flush=True)
x = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA if min(image.shape[:2]) > SIZE else cv2.INTER_LINEAR)[..., ::-1] / 255.0
x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float16 if "16" in i.type else np.float32)
t = time.time(); y = s.run(None, {i.name: x})[-1].squeeze().astype(np.float32)
if y.min() < 0 or y.max() > 1:
    y = 1 / (1 + np.exp(-y))
a = cv2.resize(y, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
cv2.imwrite(sys.argv[2], (a.clip(0, 1) * 255).round().astype(np.uint8))
print(Path(sys.argv[1]).name, image.shape[:2], f"load {loaded:.1f}s run {time.time() - t:.1f}s lowest free memory {low[0]:.1f} GB, covers {(a > .5).mean():.1%}", flush=True)
