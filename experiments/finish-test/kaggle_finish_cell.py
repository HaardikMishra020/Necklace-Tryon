# Second try of the shadow model, in full precision over both cards. Restart the session first. GPU T4 x2, Internet on, same finish-inputs.zip dataset.
import gc, glob, importlib.util, os, shutil, subprocess, sys, time, traceback, zipfile
from importlib.metadata import version
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
need = [p for p, m in (("omegaconf", "omegaconf"), ("pytorch_lightning", "pytorch_lightning"), ("einops", "einops"), ("diffusers", "diffusers")) if not importlib.util.find_spec(m)]
if "diffusers" not in need and tuple(int(v) for v in version("diffusers").split(".")[:2]) < (0, 34):
    need.append("diffusers==0.41.0")
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from IPython.display import FileLink, display
from PIL import Image

OUT, ZIP, CODE, WEIGHTS = "/kaggle/working/finish2", "/kaggle/working/shadow_results.zip", "/tmp/finish_code", "/tmp/finish_models"
SEEDS = (1, 2, 3)                     # the shadow model draws a different shadow each time
LIBCOM, LIBCOM_AT = "BCMIZB/Libcom_pretrained_models", "fcde0f2a184d067a958aacead42fe383592fc632"
photos = {os.path.basename(p).split("__")[1]: p for p in sorted(glob.glob("/kaggle/input/**/placed__*__result.png", recursive=True))}
sources = glob.glob("/kaggle/input/**/*.py.txt", recursive=True)
if not photos or not sources:
    raise SystemExit("Nothing found: add finish-inputs.zip as a dataset to this notebook")
if not torch.cuda.is_available():
    raise SystemExit("Turn on the GPU first: Settings > Accelerator > GPU T4 x2, then run this cell again")
for path in sources:
    target = f"{CODE}/libcom/" + path.replace("\\", "/").split("/source/libcom/", 1)[1][:-4]
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(path, target)
sys.path.insert(0, CODE)
for name in [m for m in sys.modules if m.split(".")[0] == "libcom"]:
    del sys.modules[name]             # forget the half-precision version of an earlier run
os.environ["LIBCOM_MODEL_DIR"] = WEIGHTS
os.makedirs(f"{WEIGHTS}/pretrained_models", exist_ok=True)
free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())]
card = max(range(len(free)), key=lambda i: free[i])
if len(free) < 2:
    raise SystemExit("This needs both cards: Settings > Accelerator > GPU T4 x2, then run this cell again")
torch.cuda.set_device(card)
side = max((i for i in range(len(free)) if i != card), key=lambda i: free[i])
# Full precision, as its authors run it: the drawing part on one card, the text and control parts on the other.
MAIN = "self.device, dtype=self.weight_dtype)"
SIDE = f"'cuda:{side}', dtype=self.weight_dtype)"
FIXES = [("self.weight_dtype = torch.float16", "self.weight_dtype = torch.float32"),
         ('subfolder="text_encoder", revision=self.args.revision, variant=self.args.variant\n        ).to(' + MAIN, 'subfolder="text_encoder", revision=self.args.revision, variant=self.args.variant\n        ).to(' + SIDE),
         ('subfolder="text_encoder_2", revision=self.args.revision, variant=self.args.variant\n        ).to(' + MAIN, 'subfolder="text_encoder_2", revision=self.args.revision, variant=self.args.variant\n        ).to(' + SIDE),
         ("ControlNetModel.from_pretrained(self.controlnet_model_path).to(" + MAIN, "ControlNetModel.from_pretrained(self.controlnet_model_path).to(" + SIDE),
         ("latents, t, encoder_hidden_states=prompt_ids, added_cond_kwargs=added_conditions,\n",
          f"latents.to('cuda:{side}'), t.to('cuda:{side}'), encoder_hidden_states=prompt_ids.to('cuda:{side}'), added_cond_kwargs={{k: v.to('cuda:{side}') for k, v in added_conditions.items()}},\n"),
         ("controlnet_cond=controlnet_image, return_dict=False", f"controlnet_cond=controlnet_image.to('cuda:{side}'), return_dict=False"),
         ("latents = latents / self.vae.config.scaling_factor", "if not torch.isfinite(latents).all(): raise RuntimeError('the shadow model produced broken numbers')\n                    latents = latents / self.vae.config.scaling_factor")]
path = f"{CODE}/libcom/shadow_generation/shadow_generation.py"
text = open(path, encoding="utf-8").read()
for old, new in FIXES:
    assert text.count(old) == 1, old
    text = text.replace(old, new)
compile(text, path, "exec")
open(path, "w", encoding="utf-8").write(text)
print(f"{len(photos)} photos, card {card} with {free[card]:.1f} GB free, disk {shutil.disk_usage('/tmp').free / 1e9:.0f} GB free")
print(f"second card {side} with {free[side]:.1f} GB free")
if free[card] < 14 or free[side] < 9:
    print("WARNING: little memory free. If the shadow step fails, use Run > Restart session, then run only this cell.")

def fetch(name):
    return hf_hub_download(LIBCOM, name, revision=LIBCOM_AT, local_dir=f"{WEIGHTS}/pretrained_models")

def save_zip():
    with zipfile.ZipFile(ZIP, "w") as z:
        for f in sorted(glob.glob(f"{OUT}/*/*.png")):
            z.write(f, os.path.relpath(f, OUT))

def light():
    from libcom.image_harmonization.source.pct_net import PCTNet
    model = PCTNet()
    model.load_state_dict(torch.load(fetch("PCTNet.pth"), map_location="cpu", weights_only=True))
    model = model.to(f"cuda:{card}").eval()
    tensor = lambda a: torch.from_numpy(a.copy()).float().to(f"cuda:{card}")
    for name, path in photos.items():
        began = time.time()
        image = Image.open(path).convert("RGB")
        mask = Image.open(path.replace("__result", "__mask")).convert("L")
        x, m = np.asarray(image, np.float32) / 255, np.asarray(mask, np.float32) / 255
        xs = np.asarray(image.resize((256, 256), Image.BICUBIC), np.float32) / 255
        ms = np.asarray(Image.fromarray(m).resize((256, 256), Image.NEAREST))
        with torch.no_grad():
            y = model(tensor(xs.transpose(2, 0, 1)), tensor(x.transpose(2, 0, 1)), tensor(ms[None]), tensor(m[None]))
        os.makedirs(f"{OUT}/{name}", exist_ok=True)
        y = (y.clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        Image.fromarray(y).save(f"{OUT}/{name}/light.png")
        print(f"light: {name}, {time.time() - began:.1f} s")

def shadow():
    todo = [(n, s) for n in photos for s in SEEDS if not os.path.exists(f"{OUT}/{n}/shadow-{s}.png")]
    if not todo:
        return print("shadow: already done")
    print("downloading about 14 GB, a few minutes ...")
    for f in ("ip_adapter.ckpt", "Shadow_ppp.ckpt", "Shadow_cls.pth", "Shadow_reg.pth", "Shadow_cls_label.pkl"):
        fetch(f)
    if not os.path.exists(f"{WEIGHTS}/shadow_controlnet/diffusion_pytorch_model.safetensors"):
        packed = fetch("shadow_controlnet.zip")
        zipfile.ZipFile(packed).extractall(WEIGHTS)
        os.remove(packed)
    base = snapshot_download("stabilityai/stable-diffusion-xl-base-1.0", revision="462165984030d82259a11f4367a4eed129e94a7b", local_dir=f"{WEIGHTS}/sdxl",
                             allow_patterns=["tokenizer*/*", "scheduler/*", "text_encoder*/config.json", "text_encoder*/model.fp16.safetensors",
                                             "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"])
    vae = snapshot_download("madebyollin/sdxl-vae-fp16-fix", revision="207b116dae70ace3637169f1ddd2434b91b3a8cd", local_dir=f"{WEIGHTS}/vae",
                            allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
    typed, sys.argv = sys.argv, ["cell", "--pretrained_model_name_or_path", base, "--pretrained_vae_model_name_or_path", vae, "--variant", "fp16"]
    try:
        from libcom.shadow_generation.shadow_generation import ShadowGenerationModel
        model = ShadowGenerationModel(card)
    finally:
        sys.argv = typed
    for name, seed in todo:
        began = time.time()
        image = cv2.imread(f"{OUT}/{name}/light.png")
        mask = cv2.imread(photos[name].replace("__result", "__mask"), 0)
        drawn = model(image, mask, number=1, random_seed=seed)[0]
        small, away = cv2.resize(image, (512, 512), interpolation=cv2.INTER_CUBIC).astype(float), cv2.resize(mask, (512, 512)) == 0
        ratio = drawn.mean(2)[away] / np.maximum(small.mean(2)[away], 1)
        if (ratio < 0.9).mean() > 0.6:
            raise RuntimeError(f"the whole photo went darker (to {np.median(ratio):.2f}), so this is not a shadow")
        cv2.imwrite(f"{OUT}/{name}/shadow-{seed}.png", drawn)
        print(f"shadow: {name}, try {seed}, {time.time() - began:.0f} s, darkened {(ratio < 0.95).mean() * 100:.1f}% of the photo")
        save_zip()

for step in (light, shadow):
    try:
        step()
    except Exception:
        print(f"{step.__name__} FAILED, copy this to Claude:\n{traceback.format_exc()[-2500:]}")
        if step is light:
            break                      # the shadow is drawn on the relit picture
    gc.collect(); torch.cuda.empty_cache()
    save_zip()
os.chdir("/kaggle/working")
print(len(zipfile.ZipFile(ZIP).namelist()) if os.path.exists(ZIP) else 0, "pictures saved, expected", len(photos) * (1 + len(SEEDS)))
for name in photos:
    row = [Image.open(f).convert("RGB").resize((320, 320)) for f in sorted(glob.glob(f"{OUT}/{name}/*.png"))]
    if row:
        display(Image.fromarray(np.hstack([np.asarray(r) for r in row])))
display(FileLink("shadow_results.zip"))
