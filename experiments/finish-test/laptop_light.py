"""PCT-Net's light on the laptop, compared with Kaggle's pictures. One core."""
import sys, time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, "experiments/cutout-test/lib")
import onnxruntime as ort
E, f32 = Path("experiments/finish-test"), np.float32


def session(path=E / "kaggle-light/pct_net.onnx"):
    o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def light(net, placed, mask, smooth=3.0):
    """placed: BGR 0-255, mask 0-1. The model sees 256 pixels and returns a colour recipe; it is applied at full size."""
    rgb = placed[..., ::-1].astype(f32) / 255
    small = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    at = lambda n: ((np.arange(256) + 0.5) * n / 256).astype(int)
    outline = mask.astype(f32)[at(mask.shape[0])][:, at(mask.shape[1])]
    recipe = net.run(None, {"picture": np.dstack([small, outline]).transpose(2, 0, 1)[None].astype(f32)})[0][0]
    if smooth:                                         # the recipe comes in 4-pixel tiles, which show as squares on plain stones
        inside = cv2.dilate((outline > 0.05).astype(f32), np.ones((5, 5)))
        around = np.maximum(cv2.GaussianBlur(inside, (0, 0), smooth), 1e-3)
        recipe = [np.where(inside > 0, cv2.GaussianBlur(p.astype(f32) * inside, (0, 0), smooth) / around, p) for p in recipe]
    recipe = np.asarray(recipe)
    h, w = mask.shape                                  # enlarge with corners aligned, as the model expects
    gx, gy = np.meshgrid(np.linspace(0, 255, w, dtype=f32), np.linspace(0, 255, h, dtype=f32))
    r = [cv2.remap(p, gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for p in recipe.astype(f32)]
    out = np.dstack([sum(r[3 * i + j] * rgb[..., j] for j in range(3)) + r[9 + i] for i in range(3)]).clip(0, 1)
    m = mask[..., None]
    return (out * m + rgb * (1 - m))[..., ::-1] * 255


if __name__ == "__main__":
    t = time.time(); net = session(); print("loading %.1f s" % (time.time() - t))
    for f in sorted((E / "kaggle-light").glob("*.png")):
        raw, m = cv2.imread(str(E / "placed" / f.stem / "result.png")), cv2.imread(str(E / "placed" / f.stem / "mask.png"), 0).astype(f32) / 255
        t = time.time(); x = light(net, raw, m, 0); t = time.time() - t
        d = np.abs(x - cv2.imread(str(f)))[m > .5]
        print(f"{f.stem:20s} {t:.1f} s, difference from Kaggle: average {d.mean():.2f}, 99% under {np.percentile(d, 99):.1f} (of 255)")
        (E / "laptop").mkdir(exist_ok=True); cv2.imwrite(str(E / "laptop" / f.name), light(net, raw, m))
