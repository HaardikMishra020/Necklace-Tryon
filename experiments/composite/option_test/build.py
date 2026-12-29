"""Option test, Test A (no GPU): check the inputs, calculate each necklace curve, bend the photo (1a).

Run from the project folder:  composite\\.venv\\Scripts\\python composite\\option_test\\build.py
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "composite" / "output" / "option-test"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import server  # noqa: E402  (saved traces live in the app database)

BEHIND_NECK_CM = 17.0   # assumption, the same for every person
CASES = [("B", p, k, None) for p in ("p3", "p4", "p5") for k in ("pendant", "wide")]
CASES += [("C", "p3", "pendant", 34), ("C", "p3", "pendant", 41)]
CASES += [("D", "p2", k, None) for k in ("pendant", "wide")]


def load():
    """Shared step: stop on missing or impossible values."""
    necklaces = json.loads((HERE / "necklace.json").read_text())
    people = {p: json.loads((HERE / f"person-{p}.json").read_text()) for p in ("p2", "p3", "p4", "p5")}
    needed = {"pendant": ("worn_length_cm", "photo_loop_length_cm", "chain_weight_g", "pendant_weight_g",
                          "pendant_height_cm", "pendant_width_cm"), "wide": ("worn_width_cm",)}
    for kind, keys in needed.items():
        for key in keys:
            value = necklaces[kind].get(key)
            if not isinstance(value, (int, float)) or value <= 0:
                raise SystemExit(f"necklace.json: {kind}.{key} is missing or not a positive number")
    for name, person in people.items():
        side = person["crop_px"]
        for key in ("notch", "hide_left", "hide_right"):
            if not all(0 <= v <= side for v in person[key]):
                raise SystemExit(f"person-{name}.json: {key} is outside the crop")
        if person["hide_left"][0] >= person["hide_right"][0] or person["px_per_cm"] <= 0:
            raise SystemExit(f"person-{name}.json: impossible side points or scale")
    return necklaces, people


def hang(left, right, length, chain_weight, pendant_weight, links=200, bar=None):
    """A chain of equal, unstretchable links hanging between two points (y points down).
    Solved from the force balance: find the tension at the left end that makes the chain reach the right.
    bar: the piece of chain held by the pendant's two loops; it keeps its shape, upright, at the bottom."""
    left, right = np.array(left, float), np.array(right, float)
    if np.linalg.norm(right - left) >= length:
        raise SystemExit("the chain is too short to reach between the side points")
    node = np.full(links - 1, chain_weight / (links - 1))
    node[links // 2 - 1] += pendant_weight
    above = np.r_[0, np.cumsum(node)]
    total = above[-1]

    def path(q):
        h, v = np.exp(q[0]) * total, q[1] * total
        d = np.c_[np.full(links, h), v - above]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        free = length if bar is None else length - arc(bar)[-1]
        d *= free / links
        if bar is not None:
            d = np.vstack([d[:links // 2], np.diff(bar, axis=0), d[links // 2:]])
        return left + np.vstack([[0, 0], np.cumsum(d, axis=0)])

    q = np.array([np.log(0.3), 0.5])
    for _ in range(100):
        miss = path(q)[-1] - right
        if np.linalg.norm(miss) < 1e-6:
            break
        jac = np.column_stack([(path(q + e)[-1] - right - miss) / 1e-6 for e in np.eye(2) * 1e-6])
        step, t = np.linalg.solve(jac, -miss), 1.0
        while np.linalg.norm(path(q + t * step)[-1] - right) > np.linalg.norm(miss) and t > 1e-4:
            t /= 2
        q = q + t * step
    pts = path(q)
    assert np.linalg.norm(pts[-1] - right) < 0.5, "chain did not converge"
    return pts


def arc(points):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]


def resample(points, n):
    s = arc(points)
    at = np.linspace(0, s[-1], n)
    return np.c_[np.interp(at, s, points[:, 0]), np.interp(at, s, points[:, 1])]


def smooth(points, per=40):
    """Catmull-Rom through traced points, as place_necklace.py draws them."""
    p = np.array(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, per, endpoint=False)[:, None]
    parts = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.vstack(parts + [p[-2][None]])


def gold_mask(image, comp):
    """The same cut-out rule as place_necklace.py, used only to measure the piece's width."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    warm = ((h < 40) | (h > 170)) if comp.get("keep_red") else ((h > 5) & (h < 40))
    mask = ((s > 110) & (v > comp.get("min_brightness", 40)) & warm).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def pendant_bar(comp, scale):
    """The stretch of traced chain that runs through the pendant outline, at output size."""
    src = smooth(comp["necklaceCurve"])
    outline = np.array(comp["pendant"], np.float32)
    inside = [i for i, q in enumerate(src) if cv2.pointPolygonTest(outline, (float(q[0]), float(q[1])), False) >= 0]
    return src[inside[0]:inside[-1] + 1] * scale


def clean_chain(necklace, comp):
    """Black out everything away from the traced chain and the pendant, so no background gets bent along."""
    keep = np.zeros(necklace.shape[:2], np.uint8)
    cv2.polylines(keep, [smooth(comp["necklaceCurve"]).astype(np.int32)], False, 1, 90)
    cv2.fillPoly(keep, [np.array(comp["pendant"], np.int32)], 1)
    return necklace * keep[..., None]


def turned(necklace, curve, degrees):
    """Rotate the photo and its trace together, so photo and target curve share the same 'down'."""
    h, w = necklace.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -degrees, 1.0)
    c, sn = abs(m[0, 0]), abs(m[0, 1])
    size = (int(h * sn + w * c), int(h * c + w * sn))
    m[:, 2] += np.array(size) / 2 - (w / 2, h / 2)
    return cv2.warpAffine(necklace, m, size, flags=cv2.INTER_CUBIC), (np.c_[curve, np.ones(len(curve))] @ m.T).tolist()


def wide_curve(comp, necklace, person, width_cm):
    """The collar's own curve: levelled, scaled to the worn width, ends eased onto the side points."""
    left, right = np.array(person["hide_left"], float), np.array(person["hide_right"], float)
    src = smooth(comp["necklaceCurve"])
    level = lambda a, b: np.arctan2(*(b - a)[::-1])
    turn = level(left, right) - level(src[0], src[-1])
    rot = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    rows, cols = np.nonzero(gold_mask(necklace, comp))
    piece_width = np.ptp((np.c_[cols, rows] @ rot.T)[:, 0])
    scale = width_cm * person["px_per_cm"] / piece_width
    dst = resample(src @ rot.T * scale, 201)
    dst += (left + right) / 2 - (dst[0] + dst[-1]) / 2
    u = arc(dst) / arc(dst)[-1]
    pull_l, pull_r = left - dst[0], right - dst[-1]
    dst += np.clip(1 - 2 * u, 0, 1)[:, None] ** 3 * pull_l + np.clip(2 * u - 1, 0, 1)[:, None] ** 3 * pull_r
    moved = max(np.linalg.norm(pull_l), np.linalg.norm(pull_r)) / person["px_per_cm"]
    return dst, scale, {"turned_deg": round(float(np.degrees(turn)), 1), "end_moved_cm": round(float(moved), 2)}


def build(test, name, kind, length, necklaces, people, comps):
    person, spec = people[name], necklaces[kind]
    comp = comps[3 if kind == "pendant" else 1]
    photo = server.IMAGES / comp["necklace"]
    necklace = cv2.imread(str(photo))
    ppc, side = person["px_per_cm"], person["crop_px"]
    info = {}
    if kind == "pendant":
        worn = length or spec["worn_length_cm"]
        visible = (worn - BEHIND_NECK_CM) * ppc
        photo_ppc = arc(smooth(comp["necklaceCurve"]))[-1] / spec["photo_loop_length_cm"]
        scale = ppc / photo_ppc
        curve = hang(person["hide_left"], person["hide_right"], visible,
                     spec["chain_weight_g"], spec["pendant_weight_g"], bar=pendant_bar(comp, scale))
        info["stretch_pct"] = round(float(abs(arc(curve)[-1] - visible) / visible * 100), 4)
        points = resample(curve, 81)
        source, trace = clean_chain(necklace, comp), comp["necklaceCurve"]
    else:
        worn = spec["worn_width_cm"]
        curve, scale, info = wide_curve(comp, necklace, person, worn)
        points = resample(curve, 41)
        source, trace = turned(necklace, np.array(comp["necklaceCurve"], float), info["turned_deg"])

    tag = f"{test}_{name}_{kind}_{worn:g}"
    work = OUT / "work" / tag
    work.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(work / "source.png"), source)
    cfg = {"portrait": str(ROOT / "next-try" / "stage1" / f"{name}-crop.jpg"), "necklace": str(work / "source.png"),
           "guide": None, "neck_box": [0, 0, side, side], "necklace_curve_size": float(source.shape[1]),
           "necklace_curve": trace, "neck_curve_size": side, "neck_curve": points.tolist(),
           "hidden_areas": [], "hair_limit": round(float(points[:, 1].min() + 0.35 * np.ptp(points[:, 1]))),
           "pixel_scale": float(scale)}
    for key in ("size", "match_guide_colour", "shadow", "hair_darkness", "end_fade", "end_shade",
                "side_narrow", "soften", "grain", "min_brightness", "keep_red"):
        cfg[key] = comp.get(key, 0)
    if comp.get("pendant") and kind == "pendant":
        cfg["pendant"] = comp["pendant"]
    if comp.get("fine_chain"):
        cfg.update(keep_pieces=1500, fill_holes=300)
    settings = work / "settings.json"
    settings.write_text(json.dumps(cfg, indent=1))
    subprocess.run([sys.executable, str(ROOT / "composite" / "place_necklace.py"), str(settings), str(work)],
                   check=True, capture_output=True)
    crop = cv2.imread(cfg["portrait"])
    made = cv2.imread(str(work / "closeup.png"))
    cv2.imwrite(str(OUT / f"{tag}_1a.png"), made)

    # Outline of the piece itself: draw it once more without shadow and see which pixels changed.
    plain = work / "no-shadow"
    plain.mkdir(exist_ok=True)
    (plain / "settings.json").write_text(json.dumps({**cfg, "shadow": 0}))
    subprocess.run([sys.executable, str(ROOT / "composite" / "place_necklace.py"), str(plain / "settings.json"),
                    str(plain)], check=True, capture_output=True)
    changed = (cv2.absdiff(cv2.imread(str(plain / "closeup.png")), crop).max(axis=2) > 25).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed)
    keep = np.isin(labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= (side / 200) ** 2])
    rows, cols = np.nonzero(keep)
    box = [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())]   # top, left, bottom, right
    margin = min(box[0], box[1], side - box[2], side - box[3]) / ppc
    info.update({"test": test, "person": name, "kind": kind, "worn": worn, "tag": tag, "scale": round(float(scale), 4),
                 "box_1000": [round(v * 1000 / side) for v in box], "width_cm": round((box[3] - box[1]) / ppc, 2),
                 "lowest_cm": round(box[2] / ppc, 2), "below_notch_cm": round((box[2] - person["notch"][1]) / ppc, 2),
                 "edge_margin_cm": round(float(margin), 2), "curve": np.round(curve, 1).tolist()})
    return info


def chain_checks(people):
    person = people["p3"]
    ppc = person["px_per_cm"]
    low = lambda length, chain, pendant: hang(person["hide_left"], person["hide_right"], length * ppc, chain, pendant)
    by_length = [round(float(low(v, 12, 10)[:, 1].max() / ppc), 2) for v in (17, 21, 24)]

    def angle(points):   # angle between the two sides at the lowest point; smaller is a sharper V
        i = int(points[:, 1].argmax())
        a, b = points[i - 10] - points[i], points[i + 10] - points[i]
        return round(float(np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))), 1)

    by_pendant = [angle(low(21, 12, w)) for w in (2, 10, 30)]
    doubled = float(np.abs(low(21, 24, 20) - low(21, 12, 10)).max() / ppc)
    return {"lowest_cm_for_34_38_41": by_length, "longer_hangs_lower": by_length == sorted(by_length),
            "v_angle_for_pendant_2_10_30_g": by_pendant,
            "heavier_is_more_v": by_pendant == sorted(by_pendant, reverse=True),
            "doubling_weights_moves_cm": round(doubled, 6)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    necklaces, people = load()
    comps = {c["id"]: c for c in server.all_records()["composites"]}
    checks = chain_checks(people)
    print(json.dumps(checks))
    cases = []
    for case in CASES:
        info = build(*case, necklaces, people, comps)
        cases.append(info)
        print({k: v for k, v in info.items() if k not in ("curve", "test", "person", "kind", "worn", "scale")})
    (OUT / "test-a.json").write_text(json.dumps({"checks": checks, "cases": cases}, indent=1))


if __name__ == "__main__":
    main()
