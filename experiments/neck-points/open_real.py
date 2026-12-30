"""Where do real chains end? Depth in bare skin (cm) of the marked ends of real chains, chain painted out."""
import json, sys; from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, "tryon"); import cv2, numpy as np; cv2.setNumThreads(1)
import place_necklace as pl, read_person as rp; from mediapipe.tasks.python import vision
H = Path("tryon-data/neck-points/people"); P = json.loads((H / "people.json").read_text()); D = []; u = 20.1 * .7
o = vision.ImageSegmenterOptions(base_options=rp.base("selfie_multiclass_256x256.tflite"), output_confidence_masks=True, output_category_mask=False)
with vision.ImageSegmenter.create_from_options(o) as m:
    for n, p in P.items():
        f = H / f"{n}-2-bare.png"
        if not p["real"] or not f.exists(): continue
        im = cv2.imread(str(f)); L = rp.segment(m, np.ascontiguousarray(im)); hair, _ = pl.in_front(im, L, u); M = np.array(p["M"], float)
        bare = ((L["skin"] > .5) & (hair < .5)).astype(np.uint8); far = cv2.distanceTransform(bare, cv2.DIST_L2, 5) / u; d = []
        for r in p["real"]: q = ((M[:, :2] @ r + M[:, 2]) - (-64, 130)) * .7; x, y = np.clip(np.round(q).astype(int), 0, 447); d.append(round(float(far[y, x]), 2))
        D += d; print(n, im.shape[:2], "real ends lie", d, "cm inside bare skin", flush=True)
D = np.array(D); print(len(D), "real ends | deeper than 0.3 / 0.5 / 1 cm:", *[int((D > t).sum()) for t in (.3, .5, 1)])
