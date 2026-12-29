# Cut out the necklace photos with three BiRefNet models. New notebook: GPU T4, Internet on, add cutout-inputs.zip as a dataset.
import gc, glob, importlib, os, subprocess, sys, time, zipfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "kornia", "einops"], check=True)
import numpy as np
import torch
from huggingface_hub import snapshot_download
from IPython.display import FileLink, display
from PIL import Image
from safetensors.torch import load_file

ROOT, ZIP = "/kaggle/working/cutouts", "/kaggle/working/cutout_results.zip"
MODELS = {"lite": ("ZhengPeng7/BiRefNet_lite", "2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc", 1024),
          "hr-matting": ("ZhengPeng7/BiRefNet_HR-matting", "235c7cfcaf922db398d9ef61365f7709dea159f0", 2048),
          "hr": ("ZhengPeng7/BiRefNet_HR", "076862d288157a5a3bd2b3febeb47d0c76a042e9", 2048)}
photos = sorted(glob.glob("/kaggle/input/**/cutout__*", recursive=True))
if not photos:
    raise SystemExit("No photos found: add cutout-inputs.zip as a dataset to this notebook")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(len(photos), "photos, running on", device)
if device == "cpu":
    raise SystemExit("Turn on the GPU first: Settings > Accelerator > GPU T4 x2, then run this cell again")
free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())]
best = max(range(len(free)), key=lambda i: free[i])      # Klein may still be loaded on the other card
torch.cuda.set_device(best)
print("free memory per card:", [f"{f:.1f} GB" for f in free], "- using card", best)
if free[best] < 9:
    print("WARNING: little memory free. If hr-matting fails, use Run > Restart session, then run only this cell.")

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

def cut(model, path, size):
    photo = Image.open(path).convert("RGB")
    x = np.asarray(photo.resize((size, size), Image.BILINEAR), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].copy()
    with torch.no_grad():
        y = model(torch.from_numpy(x).to(device).half())[-1].sigmoid()[0, 0].float().cpu().numpy()
    return Image.fromarray((y * 255).round().astype(np.uint8)).resize(photo.size, Image.BILINEAR)

for tag, (repo, revision, size) in MODELS.items():
    try:
        os.makedirs(f"{ROOT}/{tag}", exist_ok=True)
        todo = [(p, os.path.splitext(os.path.basename(p))[0].replace("cutout__", "")) for p in photos]
        todo = [(p, name) for p, name in todo if not os.path.exists(f"{ROOT}/{tag}/{name}.png")]
        print(f"{tag}: {len(photos) - len(todo)} already done, {len(todo)} to do")
        model = load_model(tag, repo, revision) if todo else None
        for path, name in todo:
            began = time.time()
            cut(model, path, size).save(f"{ROOT}/{tag}/{name}.png")
            print(f"{tag}: {name}, {time.time() - began:.1f} s")
            torch.cuda.empty_cache()
    except Exception as err:            # one model failing must not lose the other's results
        print(f"{tag} FAILED, copy this to Claude: {type(err).__name__}: {str(err)[-1500:]}")
    model = None
    gc.collect(); torch.cuda.empty_cache()
    with zipfile.ZipFile(ZIP, "w") as z:
        for f in sorted(glob.glob(f"{ROOT}/*/*.png")):
            z.write(f, os.path.relpath(f, ROOT))
os.chdir("/kaggle/working")
print(len(zipfile.ZipFile(ZIP).namelist()), "cut-outs saved, expected", len(photos) * len(MODELS))
display(FileLink("cutout_results.zip"))
