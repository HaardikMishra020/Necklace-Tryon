"""Put one editable box per case into the app (Boxes tab). Existing entries are left as they are."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

data = json.loads((ROOT / "composite" / "output" / "option-test" / "test-a-boxes.json").read_text())
have = {b["key"] for b in server.all_records()["boxes"]}
added = 0
for row in data:
    key = row["case"]
    person, kind, worn = key.split("_")
    facts = json.loads((HERE / f"person-{person}.json").read_text())
    point = lambda p: [round(v * 1000 / facts["crop_px"]) for v in facts[p]]
    if key in have:
        continue
    server.save("boxes", {"key": key, "person": person, "kind": kind, "worn": float(worn),
                          "label": f"{person} · {kind} · {worn} cm", "box": row["box_3"], "planner": row["box_3"],
                          "calc": row["box_1"], "ends": kind == "wide", "approved": False,
                          "points": {"notch": point("notch"), "left": point("hide_left"), "right": point("hide_right")}})
    added += 1
print("added", added)
