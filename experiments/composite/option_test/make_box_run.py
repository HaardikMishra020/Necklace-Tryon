"""Input zip for a Klein run that uses ONLY the boxes approved in the app's Boxes tab."""
import hashlib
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
BEHIND = ("Both ends of the necklace continue round the sides of the neck and disappear behind it. "
          "No end piece or clasp is visible from the front.\n")
SEEDS = [int(s) for s in sys.argv[1:]] or [1, 2]

data = server.all_records()
prompts = {p["id"]: p["text"] for p in data["prompts"]}
approved = [b for b in data["boxes"] if b.get("approved")]
if not approved:
    raise SystemExit("No approved boxes. Approve some in the app's Boxes tab first.")

jobs, files = [], {}
for b in approved:
    text, changed = re.subn(r'"tgt_bbox": \[[^\]]*\]', f'"tgt_bbox": {json.dumps(b["box"])}',
                            prompts[13 if b["kind"] == "pendant" else 12])
    assert changed == 1
    if b.get("ends"):
        assert "Keep the framing," in text
        text = text.replace("Keep the framing,", BEHIND + "Keep the framing,")
    version = hashlib.sha1(text.encode()).hexdigest()[:5]   # a changed box never reuses an old result
    images = [PRODUCT[b["kind"]], f"{b['person']}-crop.jpg"]
    files[images[0]] = ROOT / "next-try" / images[0]
    files[images[1]] = ROOT / "next-try" / "stage1" / images[1]
    jobs += [{"name": f"box_{b['key']}_{version}_seed{s}", "images": images, "seed": s, "box": b["box"],
              "prompt": text} for s in SEEDS]

target = OUT / "approved-boxes-inputs.zip"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("jobs.json", json.dumps(jobs, indent=1))
    for name, path in files.items():
        z.write(path, name)
print(f"{len(approved)} approved boxes, {len(jobs)} images, about {len(jobs) * 145 // 60} minutes -> {target}")
