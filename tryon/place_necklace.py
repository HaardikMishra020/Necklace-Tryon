"""Try-on: place a prepared necklace on a detected person. Nothing is traced or typed in.

    tryon\\.venv\\Scripts\\python tryon\\place_necklace.py PERSON_FOLDER NECKLACE_FOLDER OUT_FOLDER [worn_length_cm]

PERSON_FOLDER comes from read_person.py (the user's photo), NECKLACE_FOLDER from prepare_necklace.py (prepared beforehand).
Writes result.png, mask.png and report.json. The report lists every reason to doubt the result.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import collar3d
import ends
import light
import longer
import stones
from prepare_necklace import Unsure, arc, disc, normals, resample, smooth

cv2.setNumThreads(1)
f32 = np.float32
LENGTH_CM = 38.0        # worn length when the shop gives none: collars, and the older way for chains, which draws them too long
CHAIN_CM = 45.0         # the same for chains and beads laid round the 3D body, where the length is true
BEHIND_CM = 17.0        # the part of a chain that goes round the back of the neck
PAST_CM = 0.3           # the curve runs this far past the neck outline, so the body hides its ends
WIDE = 1.1              # a stiff collar is this much wider than the distance between the neck points
SIDE_TURN, END_BACK, CHEST = 48.0, 25.0, 11.0     # degrees a stiff piece turns at the sides, at its ends, and leans at the front
FRONT_CM = 5.5          # the throat hollow lies this far in front of the neck's middle; 0 switches the body-turn correction off
FREE_LEAN = 45.0        # a body leaning further than this holds the pendant free of the chest
ROUGH_CM = 2.0          # a 3D chest that fits its smooth surface worse than this is not used for stiff pieces
TOO_LONG = 1.3          # a cut-off chain in the photo may be this much longer than what shows in front, before the typed pendant width is doubted
STONE_CM = 0.4          # stones and beads are moved whole if the chain is at least this wide
EVEN = 1.25             # how evenly a stiff piece is stretched to reach its ends: 1 all along, 2 mostly at the tips, which curled them
LOOP = True             # with a 3D body, the whole piece is laid round it (loop3d.py); False: the older way with neck points
LIGHT = 0.7             # how strongly the piece is relit from the direction found in the portrait


def blur(m, s):
    return cv2.GaussianBlur(m.astype(f32), (0, 0), max(s, 0.3))


def hang(left, right, length, pendant_share, bar, links=160):
    """An unstretchable chain between two points (y down). The chain slides round the neck until it hangs lowest."""
    left, right = np.array(left, float), np.array(right, float)
    held = 0 if bar is None else arc(bar)[-1]
    if np.linalg.norm(right - left) >= 0.98 * length:
        raise Unsure("the necklace is too short to reach round this neck")

    def solve(share):
        cut = int(round(share * links))
        node = np.full(links - 1, 1.0 / (links - 1))
        node[cut - 1] += pendant_share
        above = np.r_[0, np.cumsum(node)]

        def path(q):
            d = np.c_[np.full(links, np.exp(q[0]) * above[-1]), q[1] * above[-1] - above]
            d *= (length - held) / links / np.linalg.norm(d, axis=1, keepdims=True)
            if bar is not None:
                d = np.vstack([d[:cut], np.diff(bar, axis=0), d[cut:]])
            return left + np.vstack([[0, 0], np.cumsum(d, axis=0)])

        q = np.array([np.log(0.3), 0.5])
        for _ in range(80):
            miss = path(q)[-1] - right
            if np.linalg.norm(miss) < 1e-4:
                break
            jac = np.column_stack([(path(q + e)[-1] - right - miss) / 1e-6 for e in np.eye(2) * 1e-6])
            step, t = np.linalg.lstsq(jac, -miss, rcond=None)[0], 1.0
            while np.linalg.norm(path(q + t * step)[-1] - right) > np.linalg.norm(miss) and t > 1e-4:
                t /= 2
            q = q + t * step
        p = path(q)
        if np.linalg.norm(p[-1] - right) > 1:
            return -np.inf, None
        middle = p[1:cut + 1], p[len(p) - 1 - (links - cut):-1]
        low = (np.r_[middle[0][:, 1], middle[1][:, 1]].mean() + pendant_share * p[cut:cut + (0 if bar is None else len(bar)) + 1, 1].mean())
        return low, p

    tries = [0.5] if pendant_share == 0 else np.linspace(0.32, 0.68, 37)
    low, best = max((solve(f) for f in tries), key=lambda r: r[0])
    if best is None:
        raise Unsure("the hanging curve could not be calculated")
    return best


def size_doubt(info, length_cm=CHAIN_CM):
    """The typed pendant width and the chain in the photo can contradict each other. Says so, with a width that would fit, or returns None."""
    if not info.get("pendant_cm") or not info["pendant"]:
        return None
    line, band = np.array(info["line"], float), info["band_px"]
    chain, front = arc(line)[-1] * info["pendant_cm"] / info["pendant_px"], length_cm - BEHIND_CM
    cut = not info["closed_loop"] and min(line[0, 1], line[-1, 1]) < band           # the photo ends before the chain does: it shows the front only
    if chain <= (TOO_LONG * front if cut else 1.1 * length_cm):
        return None
    fits = info["pendant_cm"] * 10 * (front if cut else length_cm) / chain
    return (f"the size looks wrong: with a pendant {info['pendant_cm'] * 10:.0f} mm wide, the chain in the photo is {chain:.0f} cm long, but "
            + (f"only about {front:.0f} cm of a {length_cm:.0f} cm necklace shows in front" if cut else f"the whole necklace is {length_cm:.0f} cm")
            + f"; about {fits:.0f} mm would fit. Was the pendant's height typed instead of its width, or is the chain longer")


def rest(person, y):
    """Where across the photo a chain rests at height y, from the 3D body: on the middle of the chest, or straight down when the body leans far forward."""
    line = np.array(person["chest_line"], float)
    if person["lean_deg"] > FREE_LEAN:
        return line[:3, 0].mean()
    near = np.abs(line[:, 1] - y) < 1.2 * person["px_per_cm"]
    return line[near, 0].mean() if near.any() else np.interp(y, line[:, 1], line[:, 0])


def past(person):
    """How far each end runs on behind the neck, in cm. Ends from the older search lie lower on the neck and are hidden by hair: they run further."""
    return [0.9 if "older search" in h else PAST_CM for h in person["hide_how"]]


def place(info, person, length_cm):
    """Where the necklace's line goes on the photo, the matching source line, and the scale."""
    ppc = person["px_per_cm"]
    left, right = np.array(person["hide_left"], float), np.array(person["hide_right"], float)
    on = past(person)
    a, b = left + (-0.3 * ppc, -on[0] * ppc), right + (0.3 * ppc, -on[1] * ppc)
    line = np.array(info["line"], float)
    if info["kind"] == "stiff":
        if info["closed_loop"]:              # a full ring: only its front shows
            top, low = line[:, 1].min(), line[:, 1].max()
            line = line[np.flatnonzero(line[:, 1] > top + 0.3 * (low - top))[0]:np.flatnonzero(line[:, 1] > top + 0.3 * (low - top))[-1] + 1]
        level = lambda p, q: np.arctan2(*(q - p)[::-1])
        turn = level(left, right) - level(line[0], line[-1])
        spin = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        scale = WIDE * np.linalg.norm(right - left) / np.ptp((line @ spin.T)[:, 0])
        curve = resample(line @ spin.T * scale, 201)
        curve += (a + b) / 2 - (curve[0] + curve[-1]) / 2
        u = np.linspace(0, 1, 201)
        curve += np.clip(1 - 2 * u, 0, 1)[:, None] ** 3 * (a - curve[0]) + np.clip(2 * u - 1, 0, 1)[:, None] ** 3 * (b - curve[-1])
        return line, curve, scale
    whole = arc(line)[-1]
    cropped = any("runs out of the photo" in w for w in info["warnings"])
    seen_cm = length_cm - BEHIND_CM + sum(on)
    scale = (seen_cm if cropped else length_cm) * ppc / whole
    if info.get("pendant_cm") and info["pendant"]:         # its real width is known: the chain's length no longer changes the pendant
        scale = info["pendant_cm"] * ppc / info["pendant_px"]
    bar, share = None, 0.0
    if info["pendant"]:
        fine = resample(line, 300)
        i, j = (int(round(v * 299)) for v in info["pendant"])
        p, q = fine[i], fine[j]
        width = np.linalg.norm(q - p) * scale
        bar, share = np.array([[0, 0], [width / 2, 0], [width, 0]], float), 0.8
    # on a turned or tilted body the chain's lowest part rests to one side; its ends stay put
    known, use = "chest_line" in person, 1.0
    for _ in range(12):
        curve = hang(a, b, seen_cm * ppc * use, share, bar)
        top, low = (curve[0, 1] + curve[-1, 1]) / 2, curve[:, 1].max()
        if known:
            aside = rest(person, low) - np.median(curve[curve[:, 1] > low - 1][:, 0])
        else:                                    # without the 3D body: from the turn of the shoulders
            aside = FRONT_CM * ppc * np.sin(np.radians(person.get("body_turn_deg", 0.0)))
        curve[:, 0] += aside * np.clip((curve[:, 1] - top) / max(low - top, 1.0), 0, 1)
        longer = arc(curve)[-1] / (seen_cm * ppc)
        if not known or abs(longer - 1) < 0.002:
            break
        use /= longer                            # pulled to the side, the chain must not become longer
    return line, curve, scale


KNOWN = {}               # the last chest and piece: the same ones are asked for several times


def settle(info, person, person_folder, necklace_folder, length_cm, crop, layers):
    """Picks both neck ends for this piece and says how the piece goes on behind them (ends.py). Returns the person, the laid piece, the tails and doubts."""
    alpha = cv2.imread(str(Path(necklace_folder) / "product.png"), cv2.IMREAD_UNCHANGED)[..., 3]
    stiff, ppc = info["kind"] == "stiff", person["px_per_cm"]
    hidden = ends.hides(*in_front(crop, layers, ppc))
    thick = info["band_px"] / 2
    real = ends.real_ends(info, alpha) if stiff else [{"share": 0.0, "reach": [-thick, thick]} for _ in (0, 1)]      # a chain's curve is only what shows
    laid_out = {}

    def lay_out(now, moves):
        laid = on_chest(info, now, person_folder, necklace_folder, moves)
        laid_out["laid"] = laid
        if laid:
            return laid["curve"], laid["scale"], laid["alone"], laid["ends"]
        moved = {**now, "hide_left": (np.array(now["hide_left"]) + moves[0]).tolist(), "hide_right": (np.array(now["hide_right"]) + moves[1]).tolist()}
        laid_out["person"] = moved
        line, curve, scale = place(info, moved, length_cm)
        return resample(curve, 201), scale, [False, False], real
    person, moves, wrong, ways = ends.choose(person, lay_out, hidden, not stiff)
    curve, scale, alone, real = lay_out(person, moves)
    laid = laid_out["laid"]
    if not laid:
        person = laid_out["person"]
    return person, laid, ends.tails(hidden, curve, real, scale, ppc, alone), {"wrong": wrong, "ways": ways, "moved_cm": [round(float(np.linalg.norm(m)) / ppc, 1) for m in moves]}, hidden


def layers_of(folder):
    with np.load(Path(folder) / "layers.npz") as saved:
        return {k: saved[k].astype(f32) / 255 for k in saved.files}


def usual_length(info, person_folder):
    """The length used when none is typed."""
    return CHAIN_CM if LOOP and info["kind"] == "flexible" and (Path(person_folder) / "body.npz").exists() else LENGTH_CM


def round_body(person_folder, necklace_folder, length_cm=None):
    """The piece laid all the way round the 3D body (loop3d.py). None without a 3D body, or with LOOP = False: then the older way below is used."""
    import loop3d                            # it uses this file too
    length_cm = length_cm or usual_length(json.loads((Path(necklace_folder) / "necklace.json").read_text()), person_folder)
    return loop3d.lay(person_folder, necklace_folder, length_cm) if LOOP else None


def room(person_folder, necklace_folder, length_cm=None):
    """How many pixels down the working area must reach to hold the whole necklace and its shadow."""
    person = json.loads((Path(person_folder) / "person.json").read_text())
    info = json.loads((Path(necklace_folder) / "necklace.json").read_text())
    length_cm = length_cm or usual_length(info, person_folder)
    worn = round_body(person_folder, necklace_folder, length_cm)
    if worn:
        return int(np.ceil(worn[4]["lowest"] + person["px_per_cm"]))
    person, laid, *_ = settle(info, person, person_folder, necklace_folder, length_cm, cv2.imread(str(Path(person_folder) / "crop.png")), layers_of(person_folder))
    if laid:
        curve, scale = laid["curve"], laid["scale"]
    else:
        _, curve, scale = place(info, person, length_cm)
    opaque = cv2.imread(str(Path(necklace_folder) / "product.png"), cv2.IMREAD_UNCHANGED)[..., 3] > 110
    below = np.flatnonzero(opaque.any(1))[-1] - np.array(info["line"])[:, 1].max()
    return int(np.ceil(curve[:, 1].max() + max(below, 0) * scale + person["px_per_cm"]))


def on_chest(info, person, person_folder, necklace_folder, moves=(0, 0)):
    """For a stiff piece and a person with a 3D body: the chest, and how the piece lies on it. None otherwise."""
    file = Path(person_folder) / "body.npz"
    if info["kind"] != "stiff" or info["closed_loop"] or not file.exists() or person.get("photo_width") is None or person.get("lean_deg", 0) > FREE_LEAN:
        return None
    with np.load(file, allow_pickle=False) as z:
        key = z["pred_cam_t"].tobytes() + str(necklace_folder).encode() + (Path(necklace_folder) / "product.png").read_bytes()      # a new necklace may have an old name
        if KNOWN.get("key") != key:
            KNOWN.clear()
            KNOWN.update(key=key, chest=collar3d.Chest({k: z[k] for k in z.files}, np.load(Path(collar3d.__file__).parent / "body_faces.npy")))
    chest = KNOWN["chest"]
    if chest.miss > ROUGH_CM / 100:
        return None
    alpha = cv2.imread(str(Path(necklace_folder) / "product.png"), cv2.IMREAD_UNCHANGED)[..., 3]
    line = resample(np.array(info["line"], float), 201)
    if "laid" not in KNOWN:
        KNOWN["laid"] = collar3d.lay(info, line, alpha, chest, WIDE)
    onto, size, said = KNOWN["laid"]
    share = arc(line) / arc(line)[-1]
    flat = lambda x, y, lift=0.0: chest.picture(chest.point(x, y, lift)[0], person["photo_width"], person["crop_at"])
    curve = flat(*onto(line, share))
    # the ends seen in the photo are more exact than the 3D body's; on a turned body only the near one is in view
    turn, pull = np.degrees(np.arctan2(chest.x[2], chest.x[0])), []
    alone = [bool(turn < -15), bool(turn > 15)]
    # the piece's end is where it goes over the shoulder; what follows is behind it and must not be pulled into view
    if "real" not in KNOWN:
        KNOWN["real"] = ends.real_ends(info, alpha)
    real = [e if alone[k] else ends.over(curve, e, k) for k, e in enumerate(KNOWN["real"])]
    first = [0.0 if alone[k] else e["share"] for k, e in enumerate(real)]
    at_end = [np.array([np.interp(u, share, curve[:, 0]), np.interp(u, share, curve[:, 1])]) for u in (first[0], 1 - first[1])]
    for end, seen, far, how in ((at_end[0], "hide_left", turn < 0, person["hide_how"][0]), (at_end[1], "hide_right", turn > 0, person["hide_how"][1])):
        gap = np.array(person[seen], float) - (0, PAST_CM * person["px_per_cm"]) - end
        gap *= min(1.0, 2.5 * person["px_per_cm"] / max(np.linalg.norm(gap), 1e-6))
        pull.append(gap * (np.clip((15 - abs(turn)) / 10, 0, 1) if far and not how.startswith(("beside hair", "model")) else 1.0))      # a bare corner is in view, also on the far side
    pull = [p + m for p, m in zip(pull, moves)]
    bend = lambda u: np.clip((0.5 - u) / (0.5 - first[0]), 0, 1)[:, None] ** EVEN * pull[0] + np.clip((u - 0.5) / (0.5 - first[1]), 0, 1)[:, None] ** EVEN * pull[1]
    return {"chest": chest, "onto": onto, "size": size, "said": {**said, "turn": round(float(turn))}, "line": line, "curve": curve + bend(share), "bend": bend, "alone": alone, "ends": real,
            "scale": size * chest.focal / chest.o[2] * person["photo_width"] / chest.size[0]}


def draw(info, folder, person, length_cm, relit=True, laid=None, tails=(None, None)):
    """The necklace turned to follow the neck: colour, opacity (crop size) and its line."""
    product = cv2.imread(str(folder / "product.png"), cv2.IMREAD_UNCHANGED)
    height = cv2.imread(str(folder / "height.png"), cv2.IMREAD_UNCHANGED).astype(f32) * info["height_unit"]
    side, tall = person["crop_px"], person.get("crop_height", person["crop_px"])
    if laid:
        line, curve, scale = laid["line"], laid["curve"], laid["scale"]
    else:
        line, curve, scale = place(info, person, length_cm)
    # work at about twice the size it is drawn at, so every drawn point has a source point
    k = min(1.0, scale * 2.6)
    if k < 1:
        product = cv2.resize(product, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        height = cv2.resize(height, product.shape[1::-1], interpolation=cv2.INTER_AREA) * k
    elif scale * 2.6 > 1.0 and scale > 0.45:       # small product photo: enlarge it so no holes appear
        k = scale * 2.2
        product = cv2.resize(product, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        height = cv2.resize(height, product.shape[1::-1], interpolation=cv2.INTER_LINEAR) * k
    grow = max(scale, 1e-6)
    scale /= k
    line = line * k
    round_parts = None
    if info["kind"] == "flexible" and info["band_px"] * k * scale >= STONE_CM * person["px_per_cm"]:
        round_parts = stones.made_of(product[..., 3], resample(line, 600), info["pendant"], info["band_px"] * k)[0]
    if info.get("pendant_cm") and info["pendant"] and round_parts is None:
        i, j = info["pendant"]
        have = arc(line)[-1] * scale
        short = max(arc(curve)[-1] / 2 - have * min((i + j) / 2, 1 - (i + j) / 2), 0) / scale       # what the shorter side lacks
        if short > 0:
            more = longer.lengthen(product, height, line, info["pendant"], info["band_px"] * k, short + 1.5 * person["px_per_cm"] / scale)
            if more is None:
                raise Unsure("the photo shows too little of the chain to continue it")
            product, height, line, share, moved = more
            info = {**info, "pendant": share, "centre": ((np.array(info["centre"]) * k + moved) / k).tolist()}
    colour, alpha = product[..., :3].astype(f32), product[..., 3]
    # bleed the piece's own colour under its soft edge, so no background shows
    core = (alpha > 235).astype(f32)
    trust = core + 0.01 * (alpha / f32(255)) ** 4        # tiny beads may have no fully solid point: then their own best points count
    around = np.maximum(blur(trust, 3), 1e-6)
    colour = np.where(core[..., None] > 0, colour, np.dstack([blur(colour[..., c] * trust, 3) / around for c in range(3)]))
    ys, xs = np.nonzero(alpha > 110)
    pix = np.c_[xs, ys].astype(f32)
    src = smooth(line, 14 if info["kind"] == "stiff" else 5, 900).astype(f32)     # corners in the line would tear the picture
    src_s = arc(src)
    centre = np.array(info["centre"]) * k
    src_n = normals(src, centre)
    src_t = np.gradient(src, axis=0)
    src_t /= np.linalg.norm(src_t, axis=1, keepdims=True)
    near = np.empty(len(pix), int)
    for i in range(0, len(pix), 20000):      # first roughly, then exactly around that spot
        part = pix[i:i + 20000]
        rough = ((part[:, None] - src[None, ::12]) ** 2).sum(-1).argmin(1) * 12
        around_it = np.clip(rough[:, None] + np.arange(-12, 13), 0, len(src) - 1)
        near[i:i + 20000] = around_it[np.arange(len(part)), ((part[:, None] - src[around_it]) ** 2).sum(-1).argmin(1)]
    rel = pix - src[near]
    s, d = src_s[near] + (rel * src_t[near]).sum(1), (rel * src_n[near]).sum(1)
    dst = smooth(curve, 14 if info["kind"] == "stiff" else 1.2, 700)
    dst_s, dst_n = arc(dst), normals(dst, np.array([dst[:, 0].mean(), dst[:, 1].min()]))
    dst_t = np.gradient(dst, axis=0)
    dst_t /= np.linalg.norm(dst_t, axis=1, keepdims=True)
    if info["pendant"]:
        i, j = (v * src_s[-1] for v in info["pendant"])
        anchor_s, anchor_d = (i + j) / 2, dst_s[np.argmax(dst[:, 1])]
        flat = np.flatnonzero(dst[:, 1] > dst[:, 1].max() - 1.0)
        anchor_d = dst_s[flat].mean()
    else:
        anchor_s, anchor_d = src_s[src[:, 1].argmax()], dst_s[dst[:, 1].argmax()]
        if info["kind"] == "stiff":
            anchor_s, anchor_d = src_s[-1] / 2, dst_s[-1] / 2
    at = anchor_d + (s - anchor_s) * scale
    pick = lambda m: np.c_[np.interp(at, dst_s, m[:, 0]), np.interp(at, dst_s, m[:, 1])]
    p, v, out = pick(dst), pick(dst_t), pick(dst_n)
    p = p + v * (at - np.clip(at, 0, dst_s[-1]))[:, None]
    h = height[ys, xs]
    tilt, back = np.zeros(len(pix)), np.zeros(len(pix))
    if info["kind"] == "stiff":
        w = np.clip((p[:, 0] - dst[:, 0].mean()) / (np.ptp(dst[:, 0]) / 2), -1, 1)
        tilt = np.radians(SIDE_TURN) * np.abs(w * out[:, 0]) - np.radians(CHEST) * np.clip(out[:, 1], 0, 1) ** 2
        back = np.radians(END_BACK) * w * np.abs(w)
    base = p + out * (d * np.cos(tilt) * scale)[:, None]
    lift = out * (np.sin(tilt) * scale)[:, None] + v * (np.sin(back) * scale)[:, None]
    solid = np.zeros(len(pix), bool)
    if info["pendant"]:                      # a pendant is rigid: it hangs upright, unbent
        inside = (s > i) & (s < j)
        solid = inside & (np.abs(d) > 0) | ((np.abs(s - anchor_s) < 1.6 * (j - i)) & (d > 1.2 * info["band_px"] * k))
        low = np.array([np.interp(anchor_d, dst_s, dst[:, 0]), dst[:, 1].max()])
        hold = np.array([np.interp(anchor_s, src_s, src[:, 0]), np.interp(anchor_s, src_s, src[:, 1])])
        base[solid] = low + (pix[solid] - hold) * scale
    whose, far = np.full(len(pix), -1), np.zeros(0)
    if round_parts is not None:              # stones and beads stay whole: each is moved and turned in one piece
        band = info["band_px"] * k
        mine = stones.owner(pix, round_parts)
        size = np.maximum(np.bincount(mine, minlength=len(round_parts)), 1)
        fixed = np.bincount(mine, solid | (np.abs(d) > 1.2 * band), len(round_parts)) > 0.5 * size if info["pendant"] else np.zeros(len(round_parts), bool)
        edge = (xs == 0) | (ys == 0) | (xs == alpha.shape[1] - 1) | (ys == alpha.shape[0] - 1)
        torn = np.bincount(mine, edge, len(round_parts)) > 0.2 * band
        even = smooth(line, 900 * band / arc(line)[-1], 900)                 # the traced line zigzags from stone to stone
        even_s = arc(even)
        start = even_s[((src[np.abs(src_s - anchor_s).argmin()] - even) ** 2).sum(-1).argmin()]
        def to(t):
            t = anchor_d + np.asarray(t)
            m = [np.c_[np.interp(t, dst_s, c[:, 0]), np.interp(t, dst_s, c[:, 1])] for c in (dst, dst_t, dst_n)]
            return m[0] + m[1] * (t - np.clip(t, 0, dst_s[-1]))[:, None], m[1], m[2]
        which, put, turn, far = stones.lay(round_parts, fixed, torn, even, even_s, normals(even, centre), start, to, (anchor_d, dst_s[-1] - anchor_d), scale,
                                           (lambda c: low + (c - hold) * scale) if info["pendant"] else None)
        order = np.argsort(mine, kind="stable")
        first = np.searchsorted(mine[order], np.arange(len(round_parts) + 1))
        own = [order[first[w]:first[w + 1]] for w in which]
        rest_of_it = np.flatnonzero(fixed[mine])
        take = np.r_[rest_of_it, np.concatenate(own)].astype(int)
        whose = np.r_[np.full(len(rest_of_it), -1), np.repeat(np.arange(len(which)), [len(o) for o in own])]
        q, a = (pix[take] - round_parts[mine[take], :2]) * scale, turn[whose]
        rigid = put[whose] + np.c_[q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)]
        base = np.where((whose >= 0)[:, None], rigid, low + (pix[take] - hold) * scale if info["pendant"] else rigid)
        pix, ys, xs, near, s, d, h, tilt, back, v, out, lift, solid = (m[take] for m in (pix, ys, xs, near, s, d, h, tilt, back, v, out, lift, solid))
    away = np.zeros(len(pix), bool)
    if laid:                                 # every point goes to its place on the 3D chest, and through the camera
        chest = laid["chest"]
        share = np.clip(s / src_s[-1], 0, 1)
        x, y = laid["onto"](pix / k, share)
        spot, face = chest.point(x, y, np.full(len(pix), collar3d.CLEAR / 100))
        tip = spot + face * (h * laid["size"] / k)[:, None]
        see = lambda q: chest.picture(q, person["photo_width"], person["crop_at"])
        base, lift = see(spot), (see(tip) - see(spot)) / np.maximum(h * scale, 1e-6)[:, None] * scale
        px = laid["size"] / k                # metres per point of the working copy
        at_body = np.clip(np.round(base).astype(int), 0, (side - 1, tall - 1))
        base = base + laid["bend"](share)
        away = (spot[:, 2] > chest.distance(person["photo_width"], person["crop_at"], side, tall)[at_body[:, 1], at_body[:, 0]] + 0.012) | (face[:, 2] > 0)
    joint = np.zeros(len(pix), bool)
    if info["kind"] == "stiff":              # the piece goes on, made of its own last part, until it is hidden
        ppc_ = person["px_per_cm"]
        share, keep, add, by = s / src_s[-1], np.ones(len(s), bool), [], []
        for side_, t in enumerate(tails):
            if t is None:
                continue
            inside = (share if side_ == 0 else 1 - share) - t["share"]
            keep &= inside >= 0
            strip = np.clip(np.round((d / k - t["reach"][0]) / max(t["reach"][1] - t["reach"][0], 1e-6) * (ends.STRIPS - 1)), 0, ends.STRIPS - 1).astype(int)
            keep &= (share if side_ == 0 else 1 - share) >= t["cut"][strip]            # already behind the neck: nothing comes out on the other side
            part = np.clip(info["band_px"] * k * 0.8 / src_s[-1], 0.04, 0.12)
            copy = np.flatnonzero((inside >= 0) & (inside < part))
            long = part * src_s[-1] * scale
            wide = (d[copy] / k - t["reach"][0]) / max(t["reach"][1] - t["reach"][0], 1e-6)
            straight = t["end"] + t["across"][0] + wide[:, None] * (t["across"][-1] - t["across"][0]) - t["way"] * (inside[copy] * src_s[-1] * scale)[:, None]      # laid out straight, whatever bend it comes from
            for n in range(1, int(np.ceil(t["more"] / max(long - 0.1 * ppc_, 1))) + 1):
                to = straight + t["way"] * (long - 0.1 * ppc_) * n      # laid a little over each other, so no seam shows
                fits = ends.within(t, to, ppc_)
                add.append(copy[fits]); by.append(to[fits])
            away[(inside >= -1) & (inside < 0.2)] = False      # here the outline of the body hides it, not the rougher 3D one
        if add or not keep.all():
            take = np.concatenate([np.flatnonzero(keep), *add]).astype(int)
            placed = np.vstack([base[keep], *by])
            joint = np.zeros(len(take), bool)
            pix, ys, xs, near, s, d, h, tilt, back, v, out, lift, solid, base, away, whose = (m[take] for m in (pix, ys, xs, near, s, d, h, tilt, back, v, out, lift, solid, base, away, whose))
            base = placed
            whose[int(keep.sum()):] = -2       # the added part
            share = s / src_s[-1]
            for side_, e in enumerate(tails):  # its dark sides would show as a fold where it is joined on
                if e is not None and e["more"] > 0:
                    joint |= (share if side_ == 0 else 1 - share) < e["share"] + 0.05
            joint |= whose == -2
            if laid:
                spot, face = spot[take], face[take]
    rgb = colour[ys, xs]
    lamp = np.array(person["light_from"], float)
    lamp[2] = max(lamp[2], 0.6 * np.hypot(*lamp[:2]), 1e-3)
    lamp /= np.linalg.norm(lamp)
    # relight: each point brightens or darkens by the way its surface faces
    gy, gx = np.gradient(height)
    nx, ny = -gx[ys, xs], -gy[ys, xs]
    size = np.sqrt(nx ** 2 + ny ** 2 + 1)
    t_s, n_s = src_t[near], src_n[near]
    m_s, m_d, m_z = (nx * t_s[:, 0] + ny * t_s[:, 1]) / size, (nx * n_s[:, 0] + ny * n_s[:, 1]) / size, 1 / size
    m_d, m_z = m_d * np.cos(tilt) + m_z * np.sin(tilt), m_z * np.cos(tilt) - m_d * np.sin(tilt)
    m_s, m_z = m_s * np.cos(back) + m_z * np.sin(back), m_z * np.cos(back) - m_s * np.sin(back)
    facing = np.clip(m_s * (v @ lamp[:2]) + m_d * (out @ lamp[:2]) + m_z * lamp[2], 0, 1)
    shade = np.clip((0.35 + 0.65 * facing) / (0.35 + 0.65 * lamp[2]), 0.45, 1.25)
    band = info["band_px"] * k
    dip = np.clip((blur(height, 0.12 * band) - height) / (0.12 * band), 0, 1)[ys, xs]
    shade = shade ** LIGHT * (1 - 0.35 * dip)
    if relit:
        rgb = np.clip(rgb * (shade / shade.mean())[:, None], 0, 255)      # moves the light about, does not dim the piece
    # nearest surface wins; sides that the photo never saw are filled with the piece's own darkened colour
    big, high = side * 2, tall * 2
    nearest = np.full(high * big, -1e9, f32)
    canvas, cover, stone = np.zeros((high * big, 3), f32), np.zeros(high * big, f32), np.full(high * big, -1)
    turned = info["kind"] == "stiff"
    for level in ((1.0, 0.75, 0.5, 0.25, 0.0) if turned else (1.0,)):
        q = (base + lift * (h * level)[:, None]) * 2
        depth = (h * level * np.cos(tilt) - d * np.sin(tilt)).astype(f32) - (0 if level == 1 else 0.6)
        if laid:
            depth = ((spot[:, 2].mean() - (spot[:, 2] + face[:, 2] * h * level * px)) / px).astype(f32) - (0 if level == 1 else 4)      # fills holes only
            depth[away] = -1e10              # behind the neck or turned away
        if level < 1:
            depth[joint] = -1e10
        elif joint.any():
            depth[whose == -2] = -1e5        # the added part lies under the necklace itself
        order = np.argsort(depth)
        dim = 1.0 if level == 1 else 0.35 + 0.25 * level
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cx, cy = np.floor(q[:, 0]).astype(int) + dx, np.floor(q[:, 1]).astype(int) + dy
            ok = order[((cx >= 0) & (cx < big) & (cy >= 0) & (cy < high))[order]]
            cell = cy[ok] * big + cx[ok]
            win = depth[ok] - 0.01 * (dx + dy) >= nearest[cell]
            ok, cell = ok[win], cell[win]
            nearest[cell] = depth[ok] - 0.01 * (dx + dy)
            canvas[cell], cover[cell], stone[cell] = rgb[ok] * dim, 1.0, whose[ok]
    canvas, cover = canvas.reshape(high, big, 3), cover.reshape(high, big)
    small = lambda m: cv2.resize(m, (side, tall), interpolation=cv2.INTER_AREA)
    a = small(cover)
    return small(canvas * cover[..., None]) / np.maximum(a, 1e-3)[..., None], a, curve, grow, (stone.reshape(high, big)[1::2, 1::2], far)


def in_front(crop, layers, ppc):
    """How much hair covers each pixel (with single dark strands), and where there is a body to rest on."""
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    k = disc(0.25 * ppc)
    around = cv2.morphologyEx(grey, cv2.MORPH_CLOSE, k).astype(f32)
    strand = np.clip(((around - grey) / np.maximum(around, 1) - 0.10) / 0.30, 0, 1)
    near = blur(cv2.dilate((layers["hair"] > 0.5).astype(np.uint8), k), 0.1 * ppc)
    hair = np.maximum(np.clip((layers["hair"] - 0.35) / 0.4, 0, 1), 0.9 * strand * near)
    body = ((layers["skin"] + layers["clothes"]) > 0.5).astype(np.uint8)
    # jewellery already worn is neither skin nor clothes: a small gap with body all round it, and no hair in it, is body too
    count, gaps, stats, _ = cv2.connectedComponentsWithStats(1 - body, connectivity=4)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if x > 0 and y > 0 and x + w < body.shape[1] and y + h < body.shape[0] and area < 9 * ppc ** 2 and layers["hair"][gaps == i].mean() < 0.5:
            body[gaps == i] = 1
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k)
    return hair, blur(cv2.dilate(body, disc(0.15 * ppc)), 1.2)


def exposure(crop):
    """How bright the photo is, from its lightest parts, so dark skin is not mistaken for a dark photo."""
    lab = cv2.cvtColor(crop.astype(f32) / 255, cv2.COLOR_BGR2LAB)
    return float(np.clip(np.percentile(lab[..., 0], 99) / 90, 0.72, 1.05))


def wear(person_folder, necklace_folder, out, length_cm=None, finish="model"):
    """finish: "model" lights the piece with PCT-Net, "own" with the older calculations here, None only places it (no light, no shadow)."""
    person_folder, necklace_folder, out = Path(person_folder), Path(necklace_folder), Path(out)
    person = json.loads((person_folder / "person.json").read_text())
    info = json.loads((necklace_folder / "necklace.json").read_text())
    length_cm = length_cm or usual_length(info, person_folder)
    crop = cv2.imread(str(person_folder / "crop.png")).astype(f32)
    layers = {k: v.astype(f32) / 255 for k, v in np.load(person_folder / "layers.npz").items()}
    ppc, side, tall = person["px_per_cm"], person["crop_px"], crop.shape[0]
    hair, body = in_front(crop.astype(np.uint8), layers, ppc)
    worn = round_body(person_folder, necklace_folder, length_cm)
    if worn:                                 # what is behind the neck is hidden already, so nothing is cut at neck points
        colour, alpha, grow, line, said = worn
        curve = np.vstack([[0, -9999], line[np.argsort(line[:, 0])], [side, -9999]])
        laid, tails, hidden, whose, far = None, [None, None], None, np.full(alpha.shape, -1), np.zeros(0)
        chosen = {"wrong": [False, False], "ways": ["3D body"] * 2, "moved_cm": [0, 0]}
        body = np.maximum(body, (alpha > 0.02).astype(body.dtype))      # it may stand out above the shoulder's outline
    else:
        person, laid, tails, chosen, hidden = settle(info, person, person_folder, necklace_folder, length_cm, crop.astype(np.uint8), layers)
        colour, alpha, curve, grow, (whose, far) = draw(info, necklace_folder, person, length_cm, finish == "own", laid, tails)
    # past the neck points the necklace has gone round the back
    row = np.interp(np.arange(side), [curve[0][0], curve[-1][0]], [curve[0][1], curve[-1][1]])
    above = np.clip((np.arange(tall)[:, None] - row[None] + 0.35 * ppc) / (0.15 * ppc), 0, 1)
    if info["kind"] == "stiff":              # its ends run on until the body or hair hides them; a straight cut through both would show on the skin
        for side_, t in enumerate(tails):
            if t is not None:
                half = np.arange(side) < curve[:, 0].mean() if side_ == 0 else np.arange(side) >= curve[:, 0].mean()
                above[:, half] = 1
    split = 0
    if len(far):
        above, split = stones.whole(above, (1 - hair) * body, alpha, whose, far)
    seen = (alpha * (1 - hair) * body * above).astype(f32)
    link = cv2.dilate((seen > 0.4).astype(np.uint8), disc(0.12 * ppc))
    cv2.polylines(link, [curve.astype(np.int32)], False, 1, int(0.2 * ppc))    # what touches the necklace's line belongs to it
    count, labels, stats, _ = cv2.connectedComponentsWithStats(link)
    seen *= blur(np.isin(labels, 1 + np.flatnonzero(stats[1:, 4] > 0.35 * ppc ** 2)).astype(f32), 0.8)
    if (whose == -2).any():                  # an added part that is cut off from the necklace itself is not shown
        count, labels = cv2.connectedComponents((seen > 0.3).astype(np.uint8))
        size, added = np.bincount(labels.ravel(), minlength=count), np.bincount(labels.ravel(), (whose == -2).ravel(), count)
        lone = 1 + np.flatnonzero(added[1:] > 0.5 * size[1:])
        seen *= 1 - cv2.dilate(np.isin(labels, lone).astype(np.uint8), disc(0.05 * ppc)).astype(f32)
    solid = seen > 0.6
    if solid.sum() < 0.3 * ppc ** 2:
        raise Unsure("the necklace is not visible on this photo")
    if finish is None:
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "result.png"), np.clip(crop * (1 - seen[..., None]) + colour * seen[..., None], 0, 255).astype(np.uint8))
        cv2.imwrite(str(out / "mask.png"), (seen * 255).astype(np.uint8))
        return {"warnings": info["warnings"] + person["notes"]}

    before = float(cv2.cvtColor(np.clip(colour, 0, 255).astype(f32) / 255, cv2.COLOR_BGR2LAB)[..., 0][solid].mean())
    if finish == "model":
        colour = light.shade(light.match(colour, crop, seen, solid), crop, layers["skin"] * (1 - hair), solid, ppc)
    else:
        # colour: keep the piece's own colour, only match its brightness to the photo
        lab = cv2.cvtColor(np.clip(colour, 0, 255) / 255, cv2.COLOR_BGR2LAB)
        scene = exposure(crop[:side])
        shine = float(np.percentile(lab[solid][:, 0], 95))
        gain = float(np.clip(88 * scene / max(shine, 1), 0.95, 1.12))
        lab *= f32(gain)
        if "gold" in info["material"] or "metal" in info["material"]:
            # polished metal mirrors the bright skin around it: lift its middle tones, leave its highlights
            middle = float(np.clip(np.median(lab[solid][:, 0]) / 100, 0.05, 0.95))
            bend = float(np.clip(np.log(np.clip(0.49 * scene, 0.05, 0.95)) / np.log(middle), 0.7, 1.0))
            lifted = 100 * (np.clip(lab[..., 0], 0.01, 100) / 100) ** bend
            lab[..., 1:] *= np.clip(lifted / np.maximum(lab[..., 0], 1), 1, 1.35)[..., None] ** 0.2
            lab[..., 0] = lifted
        colour = np.clip(cv2.cvtColor(lab.clip(-127, 127), cv2.COLOR_LAB2BGR) * 255, 0, 255)
        shade = blur(cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_BGR2GRAY), 0.75 * ppc)
        colour *= np.clip((shade / np.median(shade[solid])) ** 0.8, 0.62, 1.1)[..., None]
        skin = layers["skin"] > 0.8
        ring = cv2.dilate(solid.astype(np.uint8), disc(ppc)) > 0
        noise = np.abs((crop - blur(crop, 2))[ring & skin & ~solid])
        grain = float(np.median(noise) * 1.48) if len(noise) else 0
        colour = blur(colour, 0.45) + np.random.default_rng(0).normal(0, min(grain, 4), (tall, side, 1)).astype(f32)
    after = float(cv2.cvtColor(colour.astype(f32) / 255, cv2.COLOR_BGR2LAB)[..., 0][solid].mean())

    # the shadow falls away from the light, always at least a little downwards
    x, y, z = person["light_from"]
    size = max(np.linalg.norm([x, y, z]), 1)
    fall = f32([-x / size, max(-y / size, 0.45)])
    fall /= max(np.linalg.norm(fall), 1e-3)
    hard = np.clip(np.hypot(x, y) / size, 0.35, 1)
    thick = float(np.clip(info["band_px"] * grow / ppc / 1.4, 0.35, 1))      # thin chains sit closer to the skin

    def cast(cm, soft):
        dx, dy = fall * cm * ppc * thick
        return blur(cv2.warpAffine(seen, f32([[1, 0, dx], [0, 1, dy]]), (side, tall)), soft * ppc)

    dark = 1 - (1 - 0.62 * cast(0.08, 0.037)) * (1 - 0.42 * hard * cast(0.24, 0.1)) * (1 - 0.16 * cast(0.36, 0.4))
    dark *= blur((layers["skin"] + layers["clothes"]).clip(0, 1), 1.5) * (1 - hair)
    under = crop * np.power(np.clip(1 - dark, 0, 1)[..., None], f32([1.25, 1.08, 0.85]))
    result = np.clip(under * (1 - seen[..., None]) + colour * seen[..., None], 0, 255).astype(np.uint8)

    ys, xs = np.nonzero(solid)
    middle = (person["hide_left"][0] + person["hide_right"][0]) / 2
    report = {"kind": info["kind"], "material": info["material"], "scale": round(float(grow), 3), "body_turn_deg": person.get("body_turn_deg"), "on_3d_chest": laid and laid["said"], "round_3d_body": worn and said, "finish": finish, "stones": len(far), "stones_at_the_edge": split,
              "brightness": [round(before, 1), round(after, 1)],
              "length_cm": length_cm,
              "width_cm": round(float(np.ptp(xs) / ppc), 1),
              "drop_cm": round(float((ys.max() - (person["hide_left"][1] + person["hide_right"][1]) / 2) / ppc), 1),
              "lowest_off_centre_cm": round(float((np.median(xs[ys > ys.max() - 0.3 * ppc]) - middle) / ppc), 1),
              "warnings": info["warnings"] + person["notes"]}
    # does the finished picture show an end in the open, or at a place that cannot be right?
    open_ = [0.0 if t is None else round(float(ends.left_open(seen, hidden, t, ppc)), 2) for t in tails]
    report["ends"] = {"from": chosen["ways"], "moved_cm": chosen["moved_cm"], "longer_cm": [None if t is None else round(t["more"] / ppc, 1) for t in tails], "open": open_}
    bad = [w for w, o, x in zip(("left", "right"), open_, chosen["wrong"]) if o > ends.OPEN or x]
    if bad:
        report["warnings"].append(f"the {' and '.join(bad)} end of the necklace may not look right: please check where it goes behind the neck, or use a photo that shows the neck more clearly")
    if size_doubt(info, length_cm):
        report["warnings"].append(size_doubt(info, length_cm))
    if grow > 1.15:
        report["warnings"].append("the product photo is too small for this portrait; it will look soft")
    if ys.max() > tall - 3:
        report["warnings"].append("the necklace runs out of the bottom of the photo; use a photo that shows more of the chest")
    clear = (alpha * above * body > 0.5).sum()
    if solid.sum() < 0.6 * clear:
        report["warnings"].append("hair hides more than 40% of the necklace")
    if not 3 < report["width_cm"] < (24 if worn else 19):      # a tall collar on wide shoulders is up to 22 cm
        report["warnings"].append(f"unlikely width: {report['width_cm']} cm")
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "result.png"), result)
    cv2.imwrite(str(out / "mask.png"), (seen * 255).astype(np.uint8))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    print(json.dumps(wear(*sys.argv[1:4], *(float(v) for v in sys.argv[4:5]))))
