"""Person facts for the option test. Points were marked by eye on a 1000 x 1000 view of each crop.
Writes person-<name>.json (crop pixels) and a sheet with the points drawn."""
import json
import cv2
import numpy as np

CROP_CM = 22.0   # assumption: crop side = 3.46 x eye distance, 6.36 cm between pupils
PEOPLE = {  # notch, left and right hide points, neck edges at the narrow part, head turn
    "p2": ((520, 535), (374, 258), (842, 204), ((370, 180), (825, 180)), "turned"),
    "p3": ((505, 505), (232, 275), (745, 275), ((275, 200), (700, 200)), "front"),
    "p4": ((500, 500), (362, 305), (800, 315), ((395, 200), (780, 200)), "front"),
    "p5": ((500, 525), (232, 285), (772, 285), ((278, 215), (735, 215)), "front")}

tiles = []
for name, (notch, left, right, neck, turn) in PEOPLE.items():
    crop = cv2.imread(f"next-try/stage1/{name}-crop.jpg")
    side = crop.shape[0]
    px = lambda p: [round(p[0] * side / 1000), round(p[1] * side / 1000)]
    facts = {"crop_px": side, "px_per_cm": round(side / CROP_CM, 2), "notch": px(notch),
             "hide_left": px(left), "hide_right": px(right),
             "neck_width_px": px(neck[1])[0] - px(neck[0])[0], "head_turn": turn}
    with open(f"composite/option_test/person-{name}.json", "w") as f:
        json.dump(facts, f, indent=2)
    span = np.hypot(right[0] - left[0], right[1] - left[1]) * CROP_CM / 1000
    print(name, side, "between hide points %.1f cm" % span, "neck %.1f cm" % ((neck[1][0] - neck[0][0]) * CROP_CM / 1000))
    v = cv2.resize(crop, (800, 800), interpolation=cv2.INTER_AREA)
    at = lambda p: (p[0] * 8 // 10, p[1] * 8 // 10)
    cv2.line(v, at(neck[0]), at(neck[1]), (255, 255, 0), 2)
    for p, colour, label in ((notch, (0, 255, 0), "notch"), (left, (255, 0, 255), "left"), (right, (255, 0, 255), "right")):
        cv2.circle(v, at(p), 8, colour, -1)
        cv2.circle(v, at(p), 9, (0, 0, 0), 1)
        cv2.putText(v, label, (at(p)[0] + 12, at(p)[1] + 6), 0, 0.7, colour, 2)
    cv2.putText(v, name, (15, 775), 0, 1.3, (0, 0, 255), 3)
    tiles.append(v)
gap = np.full((800, 10, 3), 255, np.uint8)
top, bottom = np.hstack([tiles[0], gap, tiles[1]]), np.hstack([tiles[2], gap, tiles[3]])
cv2.imwrite("composite/output/option-test/person-points.jpg",
            np.vstack([top, np.full((10, top.shape[1], 3), 255, np.uint8), bottom]))
