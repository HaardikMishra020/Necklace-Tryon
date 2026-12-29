# PCT-Net light for all six necklaces, plus a small copy of the model for the laptop. Internet on, add light-inputs.zip as a dataset. Works with or without a GPU.
import glob, os, shutil, subprocess, sys, traceback, zipfile
import importlib.util
if not importlib.util.find_spec("einops"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops"], check=True)
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from IPython.display import FileLink, display
from PIL import Image

OUT, ZIP, CODE = "/kaggle/working/light", "/kaggle/working/light_results.zip", "/tmp/light_code"
photos = {os.path.basename(p).split("__")[1]: p for p in sorted(glob.glob("/kaggle/input/**/light__*__result.png", recursive=True))}
sources = glob.glob("/kaggle/input/**/pct__*.py.txt", recursive=True)
if len(photos) != 6 or len(sources) != 2:
    raise SystemExit(f"Found {len(photos)} photos and {len(sources)} model files, expected 6 and 2: add light-inputs.zip as a dataset")
os.makedirs(CODE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
for path in sources:
    shutil.copyfile(path, f"{CODE}/" + os.path.basename(path)[:-4])
sys.path.insert(0, CODE)
from pct__net import PCTNet
model = PCTNet()
model.load_state_dict(torch.load(hf_hub_download("BCMIZB/Libcom_pretrained_models", "PCTNet.pth", revision="fcde0f2a184d067a958aacead42fe383592fc632"),
                                 map_location="cpu", weights_only=True))
model.eval()
small_input = None
for name, path in photos.items():
    image = Image.open(path).convert("RGB")
    x, m = np.asarray(image, np.float32) / 255, np.asarray(Image.open(path.replace("__result", "__mask")).convert("L"), np.float32) / 255
    xs = np.asarray(image.resize((256, 256), Image.BICUBIC), np.float32) / 255
    ms = np.asarray(Image.fromarray(m).resize((256, 256), Image.NEAREST))
    t = [torch.from_numpy(a.copy()) for a in (xs.transpose(2, 0, 1), x.transpose(2, 0, 1), ms[None], m[None])]
    with torch.no_grad():
        y = model(*t)
    Image.fromarray((y.clamp(0, 1).numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)).save(f"{OUT}/{name}.png")
    small_input = torch.cat([t[0], t[2]])[None]
    print("light:", name)

class Recipe(torch.nn.Module):            # the learned part only: a 256-pixel picture and outline in, a colour recipe out
    def __init__(self):
        super().__init__()
        self.encoder, self.last = model.encoder, model.get_params
    def forward(self, x):
        return self.last(self.encoder(x))

try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"], check=True)
    import onnxruntime
    torch.backends.mha.set_fastpath_enabled(False)
    recipe = Recipe().eval()
    torch.onnx.export(recipe, (small_input,), f"{OUT}/pct_net.onnx", input_names=["picture"], output_names=["recipe"], opset_version=17, dynamo=False)
    with torch.no_grad():
        want = recipe(small_input).numpy()
    got = onnxruntime.InferenceSession(f"{OUT}/pct_net.onnx", providers=["CPUExecutionProvider"]).run(None, {"picture": small_input.numpy()})[0]
    print("laptop copy: size", round(os.path.getsize(f"{OUT}/pct_net.onnx") / 1e6, 1), "MB, largest difference", float(np.abs(got - want).max()))
except Exception:                         # the pictures are still useful without it
    print("LAPTOP COPY FAILED, copy this to Claude:\n" + traceback.format_exc()[-2000:])
with zipfile.ZipFile(ZIP, "w") as z:
    for f in sorted(glob.glob(f"{OUT}/*")):
        z.write(f, os.path.basename(f))
os.chdir("/kaggle/working")
print(len(zipfile.ZipFile(ZIP).namelist()), "files saved, expected 7")
display(FileLink("light_results.zip"))
