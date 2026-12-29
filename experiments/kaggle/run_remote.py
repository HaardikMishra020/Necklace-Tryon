"""Run a batch of try-on images on Kaggle from this computer.

    python run_remote.py jobs.json      build the notebook and start it on Kaggle

jobs.json is a list of generate() arguments:
    [{"name": "a", "images": ["x.jpg", "y.jpg"], "prompt": "...", "seed": 1, "width": 1024, "height": 1024}]

The photos must already be in the dataset below. The setup cells come from klein_tryon_kaggle.ipynb.
Afterwards: kaggle kernels status <KERNEL>, then kaggle kernels output <KERNEL> -p <folder>.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
KERNEL = "haardikmishra20/tryon-runner"
DATASETS = ["haardikmishra20/r3-image-pair"]


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


def build(jobs):
    nb = json.loads((HERE / "klein_tryon_kaggle.ipynb").read_text(encoding="utf-8"))
    cells = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cells.append(cell)
        if "def generate(" in "".join(cell["source"]):
            break
    # fail in seconds, not after the install, if the secret is not attached
    check = code("from kaggle_secrets import UserSecretsClient\n"
                 'UserSecretsClient().get_secret("HF_TOKEN")\n'
                 'print("HF_TOKEN found")')
    run = code(f"JOBS = json.loads({json.dumps(json.dumps(jobs))})\nfor job in JOBS:\n    generate(**job)")
    nb["cells"] = [check] + cells + [run]
    return nb


def main(jobs_path):
    jobs = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    folder = HERE / "remote"
    folder.mkdir(exist_ok=True)
    (folder / "tryon-runner.ipynb").write_text(json.dumps(build(jobs), indent=1), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL, "title": KERNEL.split("/")[1], "code_file": "tryon-runner.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": DATASETS, "competition_sources": [],
        "kernel_sources": [], "model_sources": []}, indent=1), encoding="utf-8")
    kaggle = HERE / ".venv" / "Scripts" / "kaggle.exe"
    subprocess.run([str(kaggle), "kernels", "push", "-p", str(folder)], check=True,
                   env={**os.environ, "PYTHONUTF8": "1"})


if __name__ == "__main__":
    main(sys.argv[1])
