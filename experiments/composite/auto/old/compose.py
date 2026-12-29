"""Hang a necklace photo on a detected person: calculated curve, layers, light and colour. No hand-set person points.

    composite\\auto\\.venv\\Scripts\\python composite\\auto\\compose.py PERSON_FOLDER wide|pendant

Needs person.json, crop.png and layers.npz from detect.py. The path along the product photo is the one traced
once per necklace in the app; sizes come from composite/option_test/necklace.json.
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "composite"), str(ROOT / "composite" / "option_test"), str(ROOT)]
KIND = {"wide": 1, "pendant": 3}
# Gold and skin brightness in R11 (the most natural Klein image), used as the target relation.
PAST_CM = 0.9     # the curve runs this far past the neck outline, so the body hides its ends
KEEP_DARK = False   # True: brighten gold by a factor instead of adding, so gaps between pieces stay dark
CONTRAST = 1.0      # below 1 softens the gold's contrast (only with KEEP_DARK)
GOLD_LAB, GOLD_STD, SKIN_L = (47.7, 8.4, 34.8), 20.0, 68.0
f32 = np.float32


def blur(m, s):
    return cv2.GaussianBlur(m.astype(f32), (0, 0), max(s, 0.3))


def clean_matte(product, mask):
    """Drop background grey showing between the pieces, trim the fringe, bleed gold outwards under the edge."""
    lab = cv2.cvtColor(product, cv2.COLOR_BGR2LAB)
    ground = np.median(lab[cv2.dilate(mask, np.ones((61, 61))) == 0], 0)
    grey = (np.hypot(lab[..., 1].astype(f32) - f32(ground[1]), lab[..., 2].astype(f32) - f32(ground[2])) < 14).astype(np.uint8)
    del lab
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(grey & (mask > 0).astype(np.uint8))
    mask = mask.copy()
    mask[np.isin(labels, 1 + np.flatnonzero(stats[1:, 4] > 1500))] = 0
    mask = cv2.GaussianBlur(cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 2)
    core = (mask > 250).astype(f32)
    around, clean = np.maximum(blur(core, 6), 1e-3), product.copy()
    for c in range(3):              # one colour at a time: the product photo is large
        spread = np.clip(blur(product[..., c] * core, 6) / around, 0, 255).astype(np.uint8)
        clean[..., c] = np.where(core > 0, product[..., c], spread)
    return clean, mask


def hang_necklace(kind, person):
    """The product photo bent onto its calculated curve: colour, opacity, curve."""
    import build
    import server
    comp = {c["id"]: c for c in server.all_records()["composites"]}[KIND[kind]]
    spec = json.loads((ROOT / "composite/option_test/necklace.json").read_text())[kind]
    product = cv2.imread(str(server.IMAGES / comp["necklace"]))
    ppc, side, trace = person["px_per_cm"], person["crop_px"], comp["necklaceCurve"]
    left, right = person["hide_left"], person["hide_right"]
    person = {**person, "hide_left": [left[0] - 0.3 * ppc, left[1] - PAST_CM * ppc],
              "hide_right": [right[0] + 0.3 * ppc, right[1] - PAST_CM * ppc]}
    if kind == "wide":
        curve, scale, info = build.wide_curve(comp, product, person, spec["worn_width_cm"])
        curve = build.resample(curve, 41)
        product, trace = build.turned(product, np.array(trace, float), info["turned_deg"])
    else:
        scale = ppc * spec["photo_loop_length_cm"] / build.arc(build.smooth(trace))[-1]
        curve = build.resample(build.hang(person["hide_left"], person["hide_right"],
                                          (spec["worn_length_cm"] - build.BEHIND_NECK_CM + 2 * PAST_CM) * ppc, spec["chain_weight_g"],
                                          spec["pendant_weight_g"], bar=build.pendant_bar(comp, scale)), 81)
        product = build.clean_chain(product, comp)
    cfg = {"neck_box": [0, 0, side, side], "neck_curve_size": side, "neck_curve": curve.tolist(), "end_fade": 0,
           "necklace_curve_size": product.shape[1], "necklace_curve": np.array(trace).tolist(), "size": 1.0,
           "pixel_scale": float(scale), "side_narrow": 0.3 if kind == "wide" else 0,
           "min_brightness": comp.get("min_brightness", 40), "keep_red": comp.get("keep_red", False)}
    if comp.get("fine_chain"):
        cfg.update(keep_pieces=1500, fill_holes=300)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "s.json").write_text(json.dumps(cfg))
        argv, sys.argv = sys.argv, ["place_necklace", str(Path(tmp) / "s.json"), tmp]
        import place_necklace as pn
        sys.argv = argv
    mask = pn.cut_out(product)
    if kind == "wide":
        product, mask = clean_matte(product, mask)
        colour, alpha, _ = pn.bend(product, mask, 1.0)
        return colour.astype(f32), alpha, curve
    area = np.zeros_like(mask)
    cv2.fillPoly(area, [np.array(comp["pendant"], np.int32)], 255)
    colour, alpha, _ = pn.bend(product, mask & ~area, 1.0)
    src, dst = pn.smooth_curve(trace)[0], pn.smooth_curve(curve)[0]
    low_s, low_d = src[src[:, 1].argmax()], dst[dst[:, 1].argmax()]
    shrink = min(1.0, scale * 1.6)
    small = cv2.resize(product, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(mask & area, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    k = scale / shrink
    move = f32([[k, 0, low_d[0] - low_s[0] * scale], [0, k, low_d[1] - low_s[1] * scale]])
    a = cv2.warpAffine(small_a, move, (side, side)).astype(f32) / 255
    solid = cv2.warpAffine(small, move, (side, side))
    return colour * (1 - a[..., None]) + solid.astype(f32) * a[..., None], a + alpha * (1 - a), curve


def in_front(crop, layers, ppc):
    """How much hair covers each pixel (with single dark strands), and where there is a body to rest on."""
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.5 * ppc) | 1,) * 2)
    around = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, k).astype(f32)
    strand = np.clip(((around - grey) / np.maximum(around, 1) - 0.10) / 0.30, 0, 1)
    near = blur(cv2.dilate((layers["hair"] > 0.5).astype(np.uint8), k), 0.1 * ppc)
    hair = np.maximum(np.clip((layers["hair"] - 0.35) / 0.4, 0, 1), 0.9 * strand * near)
    body = ((layers["skin"] + layers["clothes"]) > 0.5).astype(np.uint8)
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k)
    thick = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.3 * ppc) | 1,) * 2)      # a necklace stands off the skin a little
    return hair, blur(cv2.dilate(body, thick), 1.2)


def compose(folder, kind):
    folder = Path(folder)
    person = json.loads((folder / "person.json").read_text())
    crop = cv2.imread(str(folder / "crop.png")).astype(f32)
    layers = {k: v.astype(f32) / 255 for k, v in np.load(folder / "layers.npz").items()}
    ppc, side = person["px_per_cm"], person["crop_px"]
    colour, alpha, curve = hang_necklace(kind, person)
    hair, body = in_front(crop.astype(np.uint8), layers, ppc)

    # past the hide points the necklace has gone round the neck
    row = np.interp(np.arange(side), [curve[0][0], curve[-1][0]], [curve[0][1], curve[-1][1]])
    above = np.clip((np.arange(side)[:, None] - row[None] + 0.35 * ppc) / (0.15 * ppc), 0, 1)
    seen = alpha * (1 - hair) * body * above
    count, labels, stats, _ = cv2.connectedComponentsWithStats((seen > 0.4).astype(np.uint8))
    keep = np.isin(labels, 1 + np.flatnonzero(stats[1:, 4] > 0.12 * ppc ** 2)).astype(np.uint8)   # no loose specks
    seen = seen * blur(cv2.dilate(keep, np.ones((5, 5))), 0.8)
    solid = seen > 0.6
    if not solid.any():
        sys.exit("the necklace is not visible on this photo")

    # colour: gold keeps the brightness relation to skin it had in the most natural Klein image
    skin = layers["skin"] > 0.8
    lab_crop = cv2.cvtColor(crop / 255, cv2.COLOR_BGR2LAB)
    ring = cv2.dilate(solid.astype(np.uint8), np.ones((int(2 * ppc) | 1,) * 2)) > 0
    skin_l = float(np.median(lab_crop[ring & skin & ~solid][:, 0]))
    lab = cv2.cvtColor(np.clip(colour, 0, 255) / 255, cv2.COLOR_BGR2LAB)
    before = lab[solid].mean(0)
    target = f32(GOLD_LAB) * f32([np.clip(skin_l / SKIN_L, 0.6, 1.15), 1, 1])
    pull = f32([0.8, 0.5, 0.5])
    gain = 1 + 0.35 * (GOLD_STD / max(lab[solid][:, 0].std(), 1) - 1)
    if KEEP_DARK:
        lab *= f32(1 + (target / before - 1) * pull)
        middle = lab[solid][:, 0].mean()
        lab[..., 0] = middle + (lab[..., 0] - middle) * CONTRAST
    else:
        lab[..., 0] = (lab[..., 0] - before[0]) * gain + before[0]
        lab = lab + (target - before) * pull
    colour = np.clip(cv2.cvtColor(lab.clip(-127, 127), cv2.COLOR_LAB2BGR) * 255, 0, 255)
    shade = blur(cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_BGR2GRAY), 0.75 * ppc)
    colour *= np.clip((shade / np.median(shade[solid])) ** 0.8, 0.62, 1.1)[..., None]
    patch = crop[ring & skin & ~solid]
    grain = float(np.median(np.abs((crop - blur(crop, 2))[ring & skin & ~solid])) * 1.48) if len(patch) else 0
    colour = blur(colour, 0.45) + np.random.default_rng(0).normal(0, min(grain, 4), (side, side, 1)).astype(f32)

    # shadow falls away from the light, always at least a little downwards
    x, y, z = person["light_from"]
    size = max(np.linalg.norm([x, y, z]), 1)
    fall = f32([-x / size, max(-y / size, 0.45)])
    fall /= max(np.linalg.norm(fall), 1e-3)
    fall_hard = np.clip(np.hypot(x, y) / size, 0.35, 1)

    def cast(cm, soft):
        dx, dy = fall * cm * ppc
        return blur(cv2.warpAffine(seen, f32([[1, 0, dx], [0, 1, dy]]), (side, side)), soft * ppc)

    dark = 1 - (1 - 0.62 * cast(0.08, 0.037)) * (1 - 0.42 * fall_hard * cast(0.24, 0.1)) * (1 - 0.16 * cast(0.36, 0.4))
    dark *= blur((layers["skin"] + layers["clothes"]).clip(0, 1), 1.5) * (1 - hair)
    under = crop * np.power(np.clip(1 - dark, 0, 1)[..., None], f32([1.25, 1.08, 0.85]))
    result = under * (1 - seen[..., None]) + colour * seen[..., None]
    cv2.imwrite(str(folder / f"{kind}.png"), np.clip(result, 0, 255).astype(np.uint8))
    cv2.imwrite(str(folder / f"{kind}-mask.png"), (seen * 255).astype(np.uint8))
    after = cv2.cvtColor((np.clip(result, 0, 255) / 255).astype(f32), cv2.COLOR_BGR2LAB)[solid]
    ys, xs = np.nonzero(solid)
    print(folder.name, kind, "skin L %.0f gold L %.0f->%.0f width %.1f cm, lowest %.1f cm under the neck points" % (
        skin_l, before[0], after[:, 0].mean(), np.ptp(xs) / ppc,
        (ys.max() - (person["hide_left"][1] + person["hide_right"][1]) / 2) / ppc))


if __name__ == "__main__":
    compose(sys.argv[1], sys.argv[2])
