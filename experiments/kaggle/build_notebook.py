"""Writes klein_tryon_kaggle.ipynb next to this file."""
import json
from pathlib import Path

cells = []
def md(text): cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip()})
def code(text): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()})

md('''
# FLUX.3 Image Klein (INT8) try-on on Kaggle
Before running, in the right-hand panel: **Accelerator = GPU T4 x2**, **Internet = On**,
**Add-ons > Secrets**: add `HF_TOKEN` and attach it. Accept the license of
`black-forest-labs/flux-3-image-klein-comfy` on Hugging Face. Add your photos as a **private** dataset.
Run the cells in order. Stop the session when done.
''')
md("## 1. Check the GPU")
code('!nvidia-smi --query-gpu=name,memory.total --format=csv')
md("## 2. Install ComfyUI (about 2-4 minutes)\nIt goes in `/tmp`, which is wiped when the session ends.")
code('''
!git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git /tmp/ComfyUI
!pip install -q -r /tmp/ComfyUI/requirements.txt
''')
md("## 3. Download the model (about 11 GB)")
code('''
from kaggle_secrets import UserSecretsClient
from huggingface_hub import hf_hub_download

token = UserSecretsClient().get_secret("HF_TOKEN")
for name in ["diffusion_models/flux3-image-klein-int8-convrot.safetensors",
             "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
             "vae/flux2-vae.safetensors"]:
    hf_hub_download("black-forest-labs/flux-3-image-klein-comfy", name,
                    token=token, local_dir="/tmp/ComfyUI/models")
    print("ok", name)
''')
md("## 4. Start ComfyUI without its web page")
code('''
import json, subprocess, sys, time, urllib.request, urllib.error

URL = "http://127.0.0.1:8188"
log = open("/tmp/comfy.log", "w")
server = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", "--cuda-device", "0"],
                          cwd="/tmp/ComfyUI", stdout=log, stderr=subprocess.STDOUT)

def get(path):
    return json.load(urllib.request.urlopen(URL + path))

for _ in range(180):
    try:
        get("/system_stats"); print("ComfyUI is ready"); break
    except Exception:
        if server.poll() is not None:
            break
        time.sleep(2)
else:
    print("Still not ready")
if server.poll() is not None:
    print(open("/tmp/comfy.log").read()[-3000:])
''')
md("## 5. Copy your photos in\nLists every image in your dataset.")
code('''
import glob, os, shutil

for path in glob.glob("/kaggle/input/**/*", recursive=True):
    if path.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        shutil.copy(path, "/tmp/ComfyUI/input/")
print(sorted(os.listdir("/tmp/ComfyUI/input")))
''')
md("## 6. The generate function")
code('''
from IPython.display import display
from PIL import Image
import csv, datetime, os, shutil

OUT = "/kaggle/working/outputs"
os.makedirs(OUT, exist_ok=True)

def generate(images, prompt, seed=251038350, width=1024, height=1024, steps=16, name="run"):
    """images: file names in the order the prompt calls them <ref_image_0>, <ref_image_1>, ..."""
    graph = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-int8-convrot.safetensors", "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_int8_convrot.safetensors", "type": "flux3", "device": "default"}},
        "vae":  {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "pos":  {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["clip", 0]}},
        "neg":  {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["clip", 0]}},
        "ref":  {"class_type": "ReferenceMultiLatent", "inputs": {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
                 "resolution": "resize", "resolution.megapixels": 1.0}},
        "size": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "run":  {"class_type": "KSampler", "inputs": {"model": ["unet", 0], "positive": ["ref", 0], "negative": ["ref", 1],
                 "latent_image": ["size", 0], "seed": seed, "steps": steps, "cfg": 1.0,
                 "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "dec":  {"class_type": "VAEDecode", "inputs": {"samples": ["run", 0], "vae": ["vae", 0]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["dec", 0], "filename_prefix": name}},
    }
    for i, file in enumerate(images):
        graph[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": file}}
        graph["ref"]["inputs"][f"images.image{i}"] = [f"img{i}", 0]

    start = time.time()
    request = urllib.request.Request(URL + "/prompt", json.dumps({"prompt": graph}).encode(),
                                     {"Content-Type": "application/json"})
    try:
        job = json.load(urllib.request.urlopen(request))["prompt_id"]
    except urllib.error.HTTPError as err:
        raise RuntimeError(err.read().decode()[:3000])
    while job not in (history := get(f"/history/{job}")):
        if server.poll() is not None:
            raise RuntimeError(open("/tmp/comfy.log").read()[-3000:])
        time.sleep(2)
    result = history[job]
    if result["status"]["status_str"] != "success":
        raise RuntimeError(open("/tmp/comfy.log").read()[-3000:])

    file = result["outputs"]["save"]["images"][0]["filename"]
    shutil.copy(f"/tmp/ComfyUI/output/{file}", f"{OUT}/{file}")
    seconds = round(time.time() - start, 1)
    log_file = f"{OUT}/runs.csv"
    new = not os.path.exists(log_file)
    with open(log_file, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "output", "images", "seed", "width", "height", "steps", "seconds", "prompt"])
        w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), file, " | ".join(images), seed, width, height, steps, seconds, prompt])
    print(file, f"{seconds} s")
    display(Image.open(f"{OUT}/{file}"))
''')
md("## 7. First try (same inputs as your R3)\nThe first run is slow because the model is loading. There is no prompt rewriter here: your words are used as written.")
code('''
PROMPT = """<ref_image_0> is a gold necklace. <ref_image_1> is a close-up of a person's neck and shoulders. Place the necklace from <ref_image_0> around the neck in <ref_image_1>, resting naturally on the collarbones.
Reproduce the necklace exactly, not a redesign: an inner row of smooth round domed gold beads with rope-textured rims, and outside it a row of separate teardrop-shaped pieces, each with a smooth raised teardrop centre, a thin double border and a ring of small petals. Small clusters of gold balls hang below the front pieces.
Keep the framing, skin, pose, lips, hair, dress and background of <ref_image_1> unchanged. Add natural contact shadows."""

generate(["1-necklace-crop.jpg", "2-person-neck-crop.jpg"], PROMPT, name="r3_kaggle")
''')
md("## 8. Download your results\nThen **stop the session** (power button at the top) so it stops using your weekly hours.")
code('''
shutil.make_archive("/kaggle/working/tryon_results", "zip", OUT)
from IPython.display import FileLink
FileLink("tryon_results.zip")
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(cells):
    c["id"] = f"cell{i}"
    if c["cell_type"] == "code":   # catch typos before it reaches Kaggle
        compile("\n".join(l for l in c["source"].splitlines() if not l.startswith("!")), f"cell{i}", "exec")
Path(__file__).with_name("klein_tryon_kaggle.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("written", len(cells), "cells")
