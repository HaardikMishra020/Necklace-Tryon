"""Record the Option 3 planner replies, compare them with Option 1's outline, and draw one sheet per necklace."""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "composite" / "output" / "option-test"
NAMES = [f"{p}_{k}" for p in ("p2", "p3", "p4", "p5") for k in ("pendant", "wide")]
ASKS = [  # boxes in the order of NAMES, one list per ask
    [[204,374,752,842],[353,278,695,825],[275,232,720,745],[323,232,665,778],[305,362,718,800],[317,227,657,773],[285,232,743,772],[342,227,683,773]],
    [[215,375,775,840],[300,330,660,810],[275,235,695,745],[318,227,570,773],[305,360,685,800],[320,230,600,776],[285,230,705,775],[330,227,585,773]],
    [[204,374,722,842],[225,301,655,846],[275,232,690,745],[285,230,618,776],[305,362,688,800],[305,275,614,820],[285,232,710,772],[285,228,639,774]]]
replies = {f"{n}_{'38' if n.endswith('pendant') else '12'}": [a[i] for a in ASKS] for i, n in enumerate(NAMES)}
replies["p3_pendant_34"] = [[275,232,700,745],[275,232,690,745],[249,226,797,774]]
replies["p3_pendant_41"] = [[273,230,750,748],[275,230,705,748],[275,232,715,745]]
(HERE / "option3-replies.json").write_text(json.dumps(
    {"model": "claude-sonnet-5-6 subagents, no tools used", "prompts_file": "option3-prompts.json",
     "note": "Each ask was one fresh subagent. The 34 and 41 cm cases were asked separately from the rest; "
             "the eight other cases shared one call.", "boxes_top_left_bottom_right": replies}, indent=1))

CM = 22.0 / 1000
data = json.loads((OUT / "test-a.json").read_text())
rows = []
for c in data["cases"]:
    key = f"{c['person']}_{c['kind']}_{c['worn']:g}"
    b1, asks = c["box_1000"], replies[key]
    b3 = asks[0]
    widths, lows = [(b[3] - b[1]) * CM for b in asks], [b[2] * CM for b in asks]
    rows.append({"case": key, "test": c["test"], "width_1": round((b1[3] - b1[1]) * CM, 1),
                 "width_3": round((b3[3] - b3[1]) * CM, 1), "lowest_1": round(b1[2] * CM, 1),
                 "lowest_3": round(b3[2] * CM, 1), "spread_width_3": round(max(widths) - min(widths), 1),
                 "spread_lowest_3": round(max(lows) - min(lows), 1), "box_1": b1, "box_3": b3})
    print("%-15s width %5.1f vs %5.1f   lowest %5.1f vs %5.1f   planner spread w %.1f low %.1f" % (
        key, rows[-1]["width_1"], rows[-1]["width_3"], rows[-1]["lowest_1"], rows[-1]["lowest_3"],
        rows[-1]["spread_width_3"], rows[-1]["spread_lowest_3"]))
(OUT / "test-a-boxes.json").write_text(json.dumps(rows, indent=1))
low = {r["case"]: r for r in rows}
for option in ("1", "3"):
    print("option", option, "lowest point moves", round(low["p3_pendant_41"][f"lowest_{option}"] - low["p3_pendant_34"][f"lowest_{option}"], 1), "cm from 34 to 41")

S = 700
for kind in ("pendant", "wide"):
    tiles = []
    for c, r in zip(data["cases"], rows):
        if c["kind"] != kind:
            continue
        person = json.loads((HERE / f"person-{c['person']}.json").read_text())
        k = S / person["crop_px"]
        plan = cv2.resize(cv2.imread(str(ROOT / "next-try" / "stage1" / f"{c['person']}-crop.jpg")), (S, S), interpolation=cv2.INTER_AREA)
        cv2.polylines(plan, [(np.array(c["curve"]) * k).astype(np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
        for point, colour in (("notch", (0, 255, 0)), ("hide_left", (255, 0, 255)), ("hide_right", (255, 0, 255))):
            cv2.circle(plan, (round(person[point][0] * k), round(person[point][1] * k)), 6, colour, -1)
        for box, colour in ((r["box_1"], (0, 160, 255)), (r["box_3"], (255, 80, 0))):
            t, l, b, rt = [v * S // 1000 for v in box]
            cv2.rectangle(plan, (l, t), (rt, b), colour, 2)
        made = cv2.resize(cv2.imread(str(OUT / f"{c['tag']}_1a.png")), (S, S), interpolation=cv2.INTER_AREA)
        label = "%s %s %s" % (c["test"], c["person"], f"{c['worn']:g} cm")
        for image, text in ((plan, label), (made, "1a (no AI)")):
            cv2.putText(image, text, (12, 30), 0, 0.8, (0, 0, 0), 4)
            cv2.putText(image, text, (12, 30), 0, 0.8, (255, 255, 255), 2)
        tiles.append(np.hstack([plan, np.full((S, 6, 3), 255, np.uint8), made]))
    while len(tiles) % 2:
        tiles.append(np.full_like(tiles[0], 255))
    lines = [np.hstack([a, np.full((S, 30, 3), 255, np.uint8), b]) for a, b in zip(tiles[::2], tiles[1::2])]
    key_bar = np.full((60, lines[0].shape[1], 3), 255, np.uint8)
    for x, text, colour in ((12, "cyan line: calculated curve", (160, 160, 0)), (420, "orange box: Option 1 outline", (0, 120, 220)),
                            (850, "blue box: Option 3 planner", (255, 80, 0))):
        cv2.putText(key_bar, text, (x, 40), 0, 0.8, colour, 2)
    gap = np.full((8, lines[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(OUT / f"test-a-{kind}.jpg"), np.vstack([key_bar] + [x for line in lines for x in (line, gap)]))
