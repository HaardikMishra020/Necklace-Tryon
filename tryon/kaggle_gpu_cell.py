# The GPU half of the try-on demo. Keep this cell running; the page on the laptop sends photos here and gets the answers back:
# a new necklace is cut out by BiRefNet_HR, a person's body is read in 3D by SAM 3D Body.
# Notebook settings: GPU T4, Internet on, and a secret named HF_TOKEN (Add-ons > Secrets), ticked for this notebook. No dataset needed.
# When it says READY: Run > Kaggle Jupyter Server, copy the "VSCode Compatible URL" and paste it in the try-on page. Keep that address private.
import gc, importlib, json, os, re, shutil, subprocess, sys, threading, time
CODE, COMMIT, REPO = "/kaggle/working/sam-3d-body", "b5c765a0d89d789985e186d396315e7590887b94", "facebook/sam-3d-body-dinov3"
CUT_REPO, CUT_REVISION, CUT_SIZE = "ZhengPeng7/BiRefNet_HR", "076862d288157a5a3bd2b3febeb47d0c76a042e9", 2048

import numpy as np


def bridge_folder():
    """The folder both sides use. It must lie under the folder the notebook's own server shows."""
    roots = []
    try:
        from jupyter_server.serverapp import list_running_servers
        roots += [s.get("root_dir") or s.get("notebook_dir") for s in list_running_servers()]
    except Exception:
        pass
    try:
        running = subprocess.run(["ps", "axww", "-o", "args"], capture_output=True, text=True).stdout
        roots += re.findall(r"(?:notebook[-_]dir|root_dir|preferred_dir)[= ]['\"]?([^\s'\"]+)", running)
    except Exception:
        pass
    roots = [r for r in roots if r and os.path.isdir(r)]
    if not roots or any("/kaggle/working".startswith(r.rstrip("/")) for r in roots):
        return "/kaggle/working/tryon-bridge"
    return os.path.join(roots[0], "tryon-bridge")


BOX = os.environ.get("TRYON_BRIDGE") or bridge_folder()
shutil.rmtree(BOX, ignore_errors=True)               # only this cell's own folder: leftovers of an earlier run
os.makedirs(BOX + "/in"); os.makedirs(BOX + "/out")
about = {"state": "loading", "done": 0, "gpu": "GPU", "tasks": []}


def tell():
    with open(BOX + "/status.tmp", "w") as f:
        json.dump({**about, "time": time.time()}, f)
    os.replace(BOX + "/status.tmp", BOX + "/status.json")


def beat(stop):
    while not stop.wait(4):
        tell()


try:                                                 # a second run of this cell must not leave the first one's sign of life going
    alive.set()
except NameError:
    pass
alive = threading.Event()
tell()
threading.Thread(target=beat, args=(alive,), daemon=True).start()


def start_gpu():
    """The GPU, emptied of what an earlier run of this cell loaded, and the libraries both models need."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("Turn on the GPU first: Settings > Accelerator > GPU T4 x2, then run this cell again")
    about["gpu"] = torch.cuda.get_device_name(0)
    for old in ("reader", "cutter"):
        globals().pop(old, None)
    gc.collect(); torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kornia", "safetensors", "roma", "yacs", "einops", "timm", "omegaconf", "pytorch-lightning", "termcolor", "torchmetrics", "braceexpand", "ftfy", "regex", "iopath", "submitit", "scikit-learn"], check=True)


def load_cutter():
    """Loads BiRefNet_HR, on the card with the most free memory. Weights go straight into the model's own code, so the transformers version does not matter."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    folder = snapshot_download(CUT_REPO, revision=CUT_REVISION, local_dir="/tmp/models/birefnet_hr", allow_patterns=["*.py", "*.json", "*.safetensors"])
    open(f"{folder}/__init__.py", "a").close()
    if "/tmp/models" not in sys.path:
        sys.path.insert(0, "/tmp/models")
    importlib.invalidate_caches()
    code = importlib.import_module("birefnet_hr.birefnet")
    config = importlib.import_module("birefnet_hr.BiRefNet_config").BiRefNetConfig(bb_pretrained=False)
    card = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
    with torch.cuda.device(card):
        model = code.BiRefNet(config=config)
        model.load_state_dict(load_file(f"{folder}/model.safetensors"), strict=True)
        model = model.to("cuda").eval().half()
    print("BiRefNet_HR loaded on card", card)
    return model, card


def load_reader():
    """Loads SAM 3D Body. Returns its reader."""
    import torch
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception as err:
        raise SystemExit(f"Hugging Face token not found. Add-ons > Secrets: add one named HF_TOKEN and tick it for this notebook ({type(err).__name__})")

    from huggingface_hub import hf_hub_download, snapshot_download
    try:
        hf_hub_download(REPO, "model_config.yaml")
    except Exception as err:
        raise SystemExit(f"No access to the model yet. Open https://huggingface.co/{REPO} with the same account, request access, wait for the approval, then run again.\n{type(err).__name__}: {str(err)[:300]}")
    if not os.path.exists(CODE + "/sam_3d_body"):
        subprocess.run(["git", "clone", "-q", "https://github.com/facebookresearch/sam-3d-body.git", CODE], check=True)
    subprocess.run(["git", "-C", CODE, "checkout", "-q", COMMIT], check=True)
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    os.makedirs(torch.hub.get_dir(), exist_ok=True)
    with open(os.path.join(torch.hub.get_dir(), "trusted_list"), "a") as f:      # the model fetches its image part's code from Meta's dinov3; without this it may wait for a typed yes
        f.write("facebookresearch_dinov3\n")

    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    weights = snapshot_download(REPO)
    model, config = load_sam_3d_body(weights + "/model.ckpt", device="cuda", mhr_path=weights + "/assets/mhr_model.pt")
    reader = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=config)
    print("SAM 3D Body loaded; free memory per card:", [f"{torch.cuda.mem_get_info(i)[0] / 2**30:.1f} GB" for i in range(torch.cuda.device_count())])
    return reader


KEEP = ("pred_vertices", "pred_cam_t", "pred_keypoints_3d")


def body(files, ask):
    """One person's body in 3D: surface points, camera and joints, for a photo and the box round the person."""
    import cv2, torch
    rgb = cv2.cvtColor(cv2.imread(files[0]), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    focal = float(np.hypot(h, w))
    lens = torch.tensor([[[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]]], dtype=torch.float32)
    found = reader.process_one_image(rgb, bboxes=np.array(ask["box"], np.float32), cam_int=lens, inference_type="body")
    if not found:
        raise ValueError("no body found")
    return {**{k: np.asarray(found[0][k], np.float32) for k in KEEP}, "focal": np.float32(focal), "size": np.array([w, h])}


def cutout(files, ask):
    """The outline of the necklace in a photo: 0 is background, 255 is necklace, squeezed to a square."""
    import torch
    from PIL import Image
    model, card = cutter
    x = np.asarray(Image.open(files[0]).convert("RGB").resize((CUT_SIZE, CUT_SIZE), Image.BILINEAR), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].copy()
    try:
        with torch.no_grad(), torch.cuda.device(card):
            y = model(torch.from_numpy(x).to("cuda").half())[-1].sigmoid()[0, 0].float().cpu().numpy()
    finally:
        with torch.cuda.device(card):
            torch.cuda.empty_cache()                 # leave the room to the other model
    return {"mask": (y * 255).round().astype(np.uint8)}


TASKS = {"body": body, "cutout": cutout}             # more GPU steps can be added here; the page asks for them by name
LOADERS = {"cutout": ("cutter", load_cutter), "body": ("reader", load_reader)}


def work(name):
    began = time.time()
    try:
        with open(f"{BOX}/in/{name}.json") as f:
            ask = json.load(f)
    except ValueError:                               # still being written: look again in a moment
        return
    files = [f"{BOX}/in/{os.path.basename(p)}" for p in ask["files"]]
    try:
        answer = TASKS[ask["task"]](files, ask)
        about["done"] += 1
        print(f"{ask['task']}: {time.time() - began:.1f} s")
    except Exception as err:                         # one bad photo must not stop the cell
        answer = {"error": np.array(f"{type(err).__name__}: {str(err)[:300]}")}
        print(f"{ask.get('task')} FAILED, copy this to Claude: {type(err).__name__}: {str(err)[-1500:]}")
    for p in (*files, f"{BOX}/in/{name}.json"):      # photos are not kept
        if os.path.exists(p):
            os.remove(p)
    with open(f"{BOX}/{name}.tmp", "wb") as f:
        np.savez_compressed(f, **answer)
    os.replace(f"{BOX}/{name}.tmp", f"{BOX}/out/{name}.npz")


try:
    if os.environ.get("TRYON_STAND_IN"):             # test on the laptop, without the model
        exec(open(os.environ["TRYON_STAND_IN"]).read())
    else:
        start_gpu()
        for task, (place, load) in LOADERS.items():  # one model that cannot load must not stop the other
            try:
                globals()[place] = load()
                about["tasks"].append(task)
            except (Exception, SystemExit) as err:
                print(f"NOT AVAILABLE: {task}. Copy this to Claude: {type(err).__name__}: {str(err)[-1500:]}")
        if not about["tasks"]:
            raise SystemExit("Neither model could be loaded; see the messages above")
    about["state"] = "ready"
    tell()
    print("READY for:", ", ".join({"cutout": "adding necklaces", "body": "3D bodies"}[t] for t in about["tasks"]), "\nNow: Run > Kaggle Jupyter Server, copy the VSCode Compatible URL, paste it in the try-on page.\nLeave this cell running; press stop when the demo is over.")
    while not alive.is_set():
        for file in sorted(os.listdir(BOX + "/in")):
            if file.endswith(".json"):
                work(file[:-5])
        for file in os.listdir(BOX + "/out"):        # answers nobody fetched
            if time.time() - os.path.getmtime(f"{BOX}/out/{file}") > 600:
                os.remove(f"{BOX}/out/{file}")
        time.sleep(0.2)
except KeyboardInterrupt:
    print("Stopped.")
finally:
    alive.set()
    about["state"] = "stopped"
    tell()
