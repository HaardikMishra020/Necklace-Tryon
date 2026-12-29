"""Log the shadow clean-up test in the trials app. Runs once."""
import sys, uuid, shutil
from pathlib import Path
sys.path.insert(0, "trials-app"); import server
H, T = Path("experiments/shadow-bits"), "Cut-out: removing dark shadow bits"
assert T not in {r.get("test") for r in server.all_records()["runs"]}
note = "BiRefNet_HR cut-out, new light. Rule in experiments/shadow-bits/clean.py; the other five app necklaces come through unchanged. Not in the app yet. Verdict is Claude's, not yet judged by the user."
for pic, case, who, tested, found, verdict in (
    ("before-pendant-wood-0554", 14, "p5", "Gold pendant before the clean-up", "Dark shadow beside the chain and black bottoms under the small balls", "Partly"),
    ("after-pendant-wood-1c16", 8, "p2", "Gold pendant after the automatic clean-up (compare R151)", "Shadow beside the chain gone, balls round again, design kept; thin dark traces under 3 balls", "Worked"),
    ("after-pendant-wood-0554", 14, "p5", "Gold pendant after the automatic clean-up", "Same result on a second person: chain clean, balls round; thin dark traces under a few balls", "Worked")):
    name = uuid.uuid4().hex[:12] + ".png"; shutil.copyfile(H / pic / "result.png", server.IMAGES / name)
    r = dict.fromkeys(("prompt_id", "seed", "steps", "time_sec", "rewritten", "keep", "next", "s_product", "s_face", "s_body", "s_real"), "")
    r.update(case_id=case, output=name, date="2026-12-29", model="Composite (real photo)", where="Other", resolution="original", test=T, tested=tested, outcome=found, verdict=verdict, tags=f"composite,cutout,birefnet,own-code,shadow,{who},pendant", notes=note)
    print("R%d" % server.save("runs", r), pic)
