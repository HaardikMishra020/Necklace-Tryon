"""AVIF reading outside the app: Pillow only when OpenCV can't open the file."""
import sys, time
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import prepare_necklace as pn
def load(path):
    data = np.fromfile(str(path), np.uint8); im = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if im is not None: return im, "opencv"
    from PIL import Image, ImageOps
    with Image.open(path) as p:
        p = ImageOps.exif_transpose(p); alpha = "A" in p.getbands() or "transparency" in p.info; a = np.array(p.convert("RGBA" if alpha else "RGB"))
    return cv2.cvtColor(a, cv2.COLOR_RGBA2BGRA if alpha else cv2.COLOR_RGB2BGR), "pillow"
for f in sorted(Path("tryon-data/worn-photos").iterdir()):
    if not f.is_file(): continue
    t = time.time()
    try: im, by = load(f); print(f.suffix, f.read_bytes()[4:12], im.shape, im.dtype, by, f"{time.time()-t:.2f}s")
    except Exception as e: print(f.name, "FAILED", type(e).__name__, e)
# colours, sizes and transparency survive: write an AVIF from a known picture and read it back
from PIL import Image
import io, tempfile, os
src = cv2.resize(cv2.imread("experiments/worn/photos/w7.jpg"), (400, 500)); d = tempfile.mkdtemp()
Image.fromarray(src[..., ::-1]).save(d + "/a.avif", quality=95); back = load(d + "/a.avif")[0]; print("colour difference", np.abs(back.astype(int) - src).mean().round(2), "if red/blue were swapped", np.abs(back[..., ::-1].astype(int) - src).mean().round(2))
al = np.dstack([src[..., ::-1], np.full(src.shape[:2], 255, np.uint8)]); al[:100, :, 3] = 0; Image.fromarray(al).save(d + "/b.avif", quality=95); b = load(d + "/b.avif")[0]; print("transparency", b.shape, b[:90, :, 3].max(), b[110:, :, 3].min())
ex = Image.Exif(); ex[0x112] = 6; Image.fromarray(src[..., ::-1]).save(d + "/c.avif", exif=ex); print("sideways photo turned upright", src.shape, "->", load(d + "/c.avif")[0].shape)
open(d + "/bad.avif", "wb").write(b"not a picture")
try: load(d + "/bad.avif")
except Exception as e: print("broken file:", type(e).__name__)
