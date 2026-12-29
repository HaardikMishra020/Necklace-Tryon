"""Neck crops for the stage 1 test. Crop side = 3.46 x eye distance, centred on the collarbone notch,
so one box per necklace fits every person. Points were read off each photo by eye."""
import cv2
import numpy as np

PEOPLE = {  # name: (eye distance px, notch x, notch y) in <name>-full.jpg
    "p2": (262, 780, 1575), "p3": (474, 2600, 2420), "p4": (285, 1000, 2120), "p5": (475, 1104, 2400)}
BOXES = {"wide": [302, 295, 611, 705], "pendant": [235, 250, 800, 750]}  # top, left, bottom, right of 1000

views = {k: [] for k in BOXES}
for name, (eyes, nx, ny) in PEOPLE.items():
    full = cv2.imread(f"next-try/stage1/{name}-full.jpg")
    side = round(3.46 * eyes)
    x = min(max(nx - side // 2, 0), full.shape[1] - side)
    y = min(max(round(ny - 0.51 * side), 0), full.shape[0] - side)
    crop = full[y:y + side, x:x + side]
    cv2.imwrite(f"next-try/stage1/{name}-crop.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 97])
    print(name, "crop", side, "at", (x, y))
    for kind, (t, l, b, r) in BOXES.items():
        v = cv2.resize(crop, (600, 600), interpolation=cv2.INTER_AREA)
        cv2.rectangle(v, (l * 6 // 10, t * 6 // 10), (r * 6 // 10, b * 6 // 10), (0, 255, 0), 3)
        cv2.putText(v, name, (10, 35), 0, 1.1, (0, 0, 255), 2)
        views[kind].append(v)
for kind, v in views.items():
    cv2.imwrite(f"next-try/stage1/boxes-{kind}.jpg", np.hstack(v))
