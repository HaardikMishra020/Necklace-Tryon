# Cut out necklace photos with BiRefNet_HR. New notebook: GPU T4, Internet on, add your photos as a dataset (loose files or a zip).
# Gives cutouts.zip: one transparent PNG per photo. Unzip it and add each PNG on the try-on page like any photo.
import gc, glob, importlib, os, subprocess, sys, time, zipfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "kornia", "einops"], check=True)
import numpy as np
import torch
from huggingface_hub import snapshot_download
from IPython.display import FileLink, display
from PIL import Image, ImageOps
from safetensors.torch import load_file

ROOT, ZIP = "/kaggle/working/transparent", "/kaggle/working/cutouts.zip"
REPO, REVISION, SIZE = "ZhengPeng7/BiRefNet_HR", "076862d288157a5a3bd2b3febeb47d0c76a042e9", 2048
photos = sorted(p for p in glob.glob("/kaggle/input/**/*", recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
if not photos:
    raise SystemExit("No photos found: add them as a dataset to this notebook")
if len(photos) > 60:
    raise SystemExit(f"{len(photos)} pictures found. Remove datasets that are not necklace photos, then run this cell again")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(len(photos), "photos, running on", device)
if device == "cpu":
    raise SystemExit("Turn on the GPU first: Settings > Accelerator > GPU T4 x2, then run this cell again")
free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())]
best = max(range(len(free)), key=lambda i: free[i])      # Klein may still be loaded on the other card
torch.cuda.set_device(best)
print("free memory per card:", [f"{f:.1f} GB" for f in free], "- using card", best)
if free[best] < 9:
    print("WARNING: little memory free. If it fails, use Run > Restart session, then run only this cell.")

def load_model(tag, repo, revision):
    """Load the weights straight into the model's own code, so the transformers version does not matter."""
    package = "birefnet_" + tag.replace("-", "_")
    folder = snapshot_download(repo, revision=revision, local_dir=f"/tmp/models/{package}", allow_patterns=["*.py", "*.json", "*.safetensors"])
    open(f"{folder}/__init__.py", "a").close()
    if "/tmp/models" not in sys.path:
        sys.path.insert(0, "/tmp/models")
    importlib.invalidate_caches()
    code = importlib.import_module(package + ".birefnet")
    config = importlib.import_module(package + ".BiRefNet_config").BiRefNetConfig(bb_pretrained=False)
    model = code.BiRefNet(config=config)
    model.load_state_dict(load_file(f"{folder}/model.safetensors"), strict=True)
    return model.to(device).eval().half()

def outline(model, photo):
    x = np.asarray(photo.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].copy()
    with torch.no_grad():
        y = model(torch.from_numpy(x).to(device).half())[-1].sigmoid()[0, 0].float().cpu().numpy()
    return Image.fromarray((y * 255).round().astype(np.uint8))

def transparent(photo, mask):
    """The photo with the outline as transparency. The background colours stay hidden underneath: the app needs them to remove shadow."""
    photo = photo.copy()
    photo.putalpha(mask.resize(photo.size, Image.BILINEAR))
    return photo

os.makedirs(ROOT, exist_ok=True)
model, names = load_model("hr", REPO, REVISION), set()
for path in photos:
    name = stem = os.path.splitext(os.path.basename(path))[0]
    n = 2
    while name in names:                # two photos with the same name
        name, n = f"{stem}-{n}", n + 1
    names.add(name)
    try:                                # one bad photo must not lose the others
        began = time.time()
        photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        photo.thumbnail((2400, 2400), Image.LANCZOS)
        transparent(photo, outline(model, photo)).save(f"{ROOT}/{name}.png")
        print(f"{name}, {time.time() - began:.1f} s")
    except Exception as err:
        print(f"{name} FAILED, copy this to Claude: {type(err).__name__}: {str(err)[-1500:]}")
    torch.cuda.empty_cache()
model = None
gc.collect(); torch.cuda.empty_cache()
done = [f"{ROOT}/{n}.png" for n in sorted(names) if os.path.exists(f"{ROOT}/{n}.png")]
with zipfile.ZipFile(ZIP, "w") as z:
    for f in done:
        z.write(f, os.path.basename(f))
os.chdir("/kaggle/working")
print(len(done), "cut-outs saved, expected", len(photos))
display(FileLink("cutouts.zip"))
