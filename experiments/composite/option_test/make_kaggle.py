"""Write the job list and the input zip for the 36 Klein runs of the option test."""
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "composite" / "output" / "option-test"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

PRODUCT = {"pendant": "7-pendant-necklace-crop.jpg", "wide": "1-necklace-crop.jpg"}
DESIGN = {"pendant": "a thin chain of small ribbed gold beads, one pendant with a seated goddess figure, a half ring of "
                     "red stones and seven small hanging gold balls.",
          "wide": "the same round domed beads with rope-textured rims, teardrop-shaped pieces and small hanging ball "
                  "clusters, in the same number and order."}

data = server.all_records()
prompts = {p["id"]: p["text"] for p in data["prompts"]}
blend = prompts[6]
start = blend.index("same pieces, same number, same hanging balls.")
tail = "same pieces, same number, same hanging balls."
boxes = json.loads((HERE / "option3-replies.json").read_text())["boxes_top_left_bottom_right"]
cases = json.loads((OUT / "test-a.json").read_text())["cases"]

jobs = []
for c in sorted(cases, key=lambda c: c["test"]):   # main comparison first, in case the session ends early
    person, kind, worn = c["person"], c["kind"], f"{c['worn']:g}"
    planned = boxes[f"{person}_{kind}_{worn}"][0]
    text3, changed = re.subn(r'"tgt_bbox": \[[^\]]*\]', f'"tgt_bbox": {json.dumps(planned)}',
                             prompts[13 if kind == "pendant" else 12])
    assert changed == 1
    runs = {"1b": ([PRODUCT[kind], f"{c['tag']}_1a.png"], blend.replace(tail, DESIGN[kind]), None),
            "3": ([PRODUCT[kind], f"{person}-crop.jpg"], text3, planned)}
    for seed in ((1,) if c["test"] == "D" else (1, 2)):
        for option, (images, prompt, box) in runs.items():
            jobs.append({"name": f"{c['test']}_{person}_{kind}_{worn}_{option}_seed{seed}", "images": images,
                         "seed": seed, "box": box, "prompt": prompt})

assert len(jobs) == 36 and len({j["name"] for j in jobs}) == 36 and start
files = {name: ROOT / "next-try" / name for name in PRODUCT.values()}
files.update({f"{p}-crop.jpg": ROOT / "next-try" / "stage1" / f"{p}-crop.jpg" for p in ("p2", "p3", "p4", "p5")})
files.update({f"{c['tag']}_1a.png": OUT / f"{c['tag']}_1a.png" for c in cases})
assert all(i in files for j in jobs for i in j["images"])
(OUT / "jobs.json").write_text(json.dumps(jobs, indent=1))
target = OUT / "option-test-inputs.zip"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(OUT / "jobs.json", "jobs.json")
    for name, path in files.items():
        z.write(path, name)
print(len(jobs), "jobs,", len(files), "images,", round(target.stat().st_size / 1e6, 1), "MB")
print(jobs[0]["prompt"], "\n---\n", jobs[1]["prompt"])
