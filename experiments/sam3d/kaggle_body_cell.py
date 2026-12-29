# Read each person's body in 3D with SAM 3D Body. New notebook: GPU T4, Internet on, add body-photos.zip as a dataset,
# and add your Hugging Face token under Add-ons > Secrets with the name HF_TOKEN. Gives body_results.zip.
import glob, json, os, subprocess, sys, time, zipfile
CODE, COMMIT, REPO = "/kaggle/working/sam-3d-body", "b5c765a0d89d789985e186d396315e7590887b94", "facebook/sam-3d-body-dinov3"
OUT, ZIP = "/kaggle/working/body", "/kaggle/working/body_results.zip"

import numpy as np
import torch
if not torch.cuda.is_available():
    raise SystemExit("Turn on the GPU first: Settings > Accelerator > GPU T4 x2, then run this cell again")
for packed in glob.glob("/kaggle/input/**/body-photos.zip", recursive=True):      # Kaggle usually unpacks it by itself
    zipfile.ZipFile(packed).extractall("/tmp/body-photos")
lists = glob.glob("/kaggle/input/**/boxes.json", recursive=True) + glob.glob("/tmp/body-photos/**/boxes.json", recursive=True)
if not lists:
    raise SystemExit("boxes.json not found: add body-photos.zip as a dataset to this notebook")
folder, people = os.path.dirname(lists[0]), json.load(open(lists[0]))
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN").strip()
except Exception as err:
    raise SystemExit(f"Hugging Face token not found. Add-ons > Secrets: add one named HF_TOKEN and tick it for this notebook ({type(err).__name__})")

# the weights first: if access is missing, this stops before anything else is installed
from huggingface_hub import hf_hub_download, snapshot_download
try:
    hf_hub_download(REPO, "model_config.yaml")
except Exception as err:
    raise SystemExit(f"No access to the model yet. Open https://huggingface.co/{REPO} with the same account, request access, wait for the approval, then run again.\n{type(err).__name__}: {str(err)[:300]}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "roma", "yacs", "einops", "timm", "omegaconf", "pytorch-lightning", "termcolor", "torchmetrics", "braceexpand", "ftfy", "regex", "iopath", "submitit", "scikit-learn"], check=True)
if not os.path.exists(CODE + "/sam_3d_body"):
    subprocess.run(["git", "clone", "-q", "https://github.com/facebookresearch/sam-3d-body.git", CODE], check=True)
subprocess.run(["git", "-C", CODE, "checkout", "-q", COMMIT], check=True)
if CODE not in sys.path:
    sys.path.insert(0, CODE)
os.makedirs(torch.hub.get_dir(), exist_ok=True)
with open(os.path.join(torch.hub.get_dir(), "trusted_list"), "a") as f:      # the model fetches its image part's code from Meta's dinov3; without this it may wait for a typed yes
    f.write("facebookresearch_dinov3\n")

import cv2
from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
weights = snapshot_download(REPO)
model, config = load_sam_3d_body(weights + "/model.ckpt", device="cuda", mhr_path=weights + "/assets/mhr_model.pt")
reader = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=config)
print(f"model loaded, {torch.cuda.memory_allocated() / 2**30:.1f} GB used")
KEEP = ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "pred_keypoints_2d", "pred_joint_coords", "pred_global_rots", "global_rot", "body_pose_params", "shape_params", "scale_params")

def read(rgb, box, zoom):
    """One reading. zoom 1 is the model's own guess of the lens, 2 a longer portrait lens."""
    h, w = rgb.shape[:2]
    focal = zoom * float(np.hypot(h, w))
    lens = torch.tensor([[[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]]], dtype=torch.float32)
    found = reader.process_one_image(rgb, bboxes=np.array(box, np.float32), cam_int=lens, inference_type="body")[0]
    got = {k: np.asarray(found[k], np.float32) for k in KEEP}
    got["focal"] = np.float32(focal)
    return got

def flat(points, got, w, h):
    p = points + got["pred_cam_t"]
    return p[:, :2] / p[:, 2:] * got["focal"] + (w / 2, h / 2)

os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/faces.npy", np.asarray(reader.faces))
done, failed = [], []
for name, info in people.items():
    try:                                # one bad photo must not lose the others
        began = time.time()
        rgb = cv2.cvtColor(cv2.imread(f"{folder}/{name}.jpg"), cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = info["box"]
        runs = {"plain": read(rgb, info["box"], 1), "long": read(rgb, info["box"], 2),
                "mirror": read(np.ascontiguousarray(rgb[:, ::-1]), [w - x1, y0, w - x0, y1], 1)}
        got = runs["plain"]
        off = float(np.abs(flat(got["pred_keypoints_3d"], got, w, h) - got["pred_keypoints_2d"]).max())     # should be about 0
        np.savez_compressed(f"{OUT}/{name}.npz", size=[w, h], **{f"{r}_{k}": v for r, one in runs.items() for k, v in one.items()})
        view = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for x, y in flat(got["pred_vertices"], got, w, h)[::4]:
            cv2.circle(view, (int(x), int(y)), max(1, h // 900), (0, 255, 0), -1)
        cv2.imwrite(f"{OUT}/{name}.jpg", view)
        done.append(name)
        print(f"{name}, {time.time() - began:.1f} s, projection check {off:.2f} px, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB at most")
    except Exception as err:
        failed.append(name)
        print(f"{name} FAILED, copy this to Claude: {type(err).__name__}: {str(err)[-1500:]}")
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)):
        z.write(f"{OUT}/{f}", f)
print(len(done), "people read, expected", len(people), "| failed:", failed or "none", f"| {os.path.getsize(ZIP) / 1e6:.0f} MB")
from IPython.display import FileLink, Image, display
os.chdir("/kaggle/working")
for name in ("w6", "p7", "w5"):
    if name in done:
        display(Image(f"{OUT}/{name}.jpg", height=500))
display(FileLink("body_results.zip"))
