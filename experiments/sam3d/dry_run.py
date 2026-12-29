"""Runs the Kaggle cell here with a stand-in model, to check everything around the real one: files, boxes, mirroring, projection, saving."""
import subprocess, sys, types, os, shutil
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]).resolve(); shutil.rmtree(W, ignore_errors=True); (W / "input/d").mkdir(parents=True); (W / "working").mkdir()
shutil.copy("experiments/sam3d/body-photos.zip", W / "input/d")
class T(np.ndarray): pass
def mod(name, **k):
    m = types.ModuleType(name); m.__dict__.update(k); sys.modules[name] = m; return m
cuda = types.SimpleNamespace(is_available=lambda: True, memory_allocated=lambda: 0, max_memory_allocated=lambda: 0)
hub = types.SimpleNamespace(get_dir=lambda: str(W / "hub"))
mod("torch", cuda=cuda, hub=hub, tensor=lambda v, dtype=None: np.array(v, np.float32), float32=np.float32)
mod("kaggle_secrets", UserSecretsClient=lambda: types.SimpleNamespace(get_secret=lambda n: "stand-in"))
mod("huggingface_hub", hf_hub_download=lambda *a: "", snapshot_download=lambda *a: str(W))
class Reader:
    faces = np.zeros((10, 3), int)
    def __init__(self, **k): pass
    def process_one_image(self, rgb, bboxes, cam_int, inference_type):
        assert rgb.flags["C_CONTIGUOUS"] and rgb.dtype == np.uint8 and bboxes.shape == (4,) and cam_int.shape == (1, 3, 3) and inference_type == "body"
        h, w = rgb.shape[:2]; x0, y0, x1, y1 = bboxes; assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (bboxes, w, h)
        f = cam_int[0, 0, 0]; z = 3.0; rng = np.random.default_rng(0); p2 = np.c_[rng.uniform(x0, x1, 400), rng.uniform(y0, y1, 400)]
        p3 = np.c_[(p2 - (w / 2, h / 2)) / f * z, np.zeros(400)]; one = np.zeros(3)
        return [dict(pred_vertices=p3, pred_cam_t=np.array([0, 0, z]), pred_keypoints_3d=p3[:70], pred_keypoints_2d=p2[:70], pred_joint_coords=one, pred_global_rots=one, global_rot=one, body_pose_params=one, shape_params=one, scale_params=one)]
mod("sam_3d_body", SAM3DBodyEstimator=Reader, load_sam_3d_body=lambda *a, **k: (None, None))
mod("IPython"); mod("IPython.display", FileLink=str, Image=lambda f, height: f, display=print)
subprocess.run = lambda c, **k: print("would run:", " ".join(map(str, c))[:110])
code = Path("experiments/sam3d/kaggle_body_cell.py").read_text(encoding="utf-8").replace("/kaggle/", W.as_posix() + "/").replace('"/tmp/body-photos', f'"{W.as_posix()}/tmp')
here = os.getcwd(); exec(compile(code, "cell", "exec"), {"__name__": "__main__"}); os.chdir(here)
import zipfile; z = zipfile.ZipFile(W / "working/body_results.zip"); print(len(z.namelist()), "files in the result"); d = np.load(W / "working/body/p7.npz"); print(sorted(d.files)[:6], d["size"])
