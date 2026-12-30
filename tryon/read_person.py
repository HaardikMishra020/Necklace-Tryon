"""Find the crop, scale, neck points, light direction and hair/skin outlines in a portrait. No hand-set points.

    tryon\\.venv\\Scripts\\python tryon\\read_person.py PHOTO OUT_FOLDER

Writes person.json, crop.png and layers.npz (hair, skin, clothes; 0-1, crop size) into OUT_FOLDER.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import neck_ends
import neck_model
from prepare_necklace import load

MODELS = Path(__file__).resolve().parent / "models"
CROP_CM = 22.0          # crop side = 3.46 x eye distance; assumes 6.36 cm between the pupils
OUT_CM = 1.0            # the neck has turned into the shoulder once its edge has moved out this far
READING = 7             # raise this when the reading changes: people saved with an older number are read again
WIDE_CM, ABOVE_CM = 33.0, 8.0      # the view the chain ends are looked for in, and how much of it lies above the chin
LIMIT_CM = 5.5          # look for that turn at most this far below the narrowest part
IRIS = (468, 473)
SHOULDERS, SURE, MOST_TURN, UNSTEADY = (11, 12), 0.7, 40.0, 20.0     # pose points (left, right); how clearly both must show; largest turn believed; largest gap between two readings


def base(name):
    return BaseOptions(model_asset_buffer=(MODELS / name).read_bytes())


def picture(bgr):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy())


def faces(photo):
    """How many real faces a photo shows."""
    options = vision.FaceLandmarkerOptions(base_options=base("face_landmarker.task"), num_faces=2)
    with vision.FaceLandmarker.create_from_options(options) as model:
        return len(model.detect(picture(photo)).face_landmarks)


def find_face(photo):
    options = vision.FaceLandmarkerOptions(base_options=base("face_landmarker.task"), num_faces=2,
                                           output_facial_transformation_matrixes=True)
    with vision.FaceLandmarker.create_from_options(options) as model:
        found = model.detect(picture(photo))
    if len(found.face_landmarks) != 1:
        sys.exit("this photo shows more than one person; use a photo of one person" if found.face_landmarks else "no face was found; use a clear photo of one person facing the camera")
    h, w = photo.shape[:2]
    points = np.array([[p.x * w, p.y * h, p.z * w] for p in found.face_landmarks[0]])
    turn = np.array(found.facial_transformation_matrixes[0])[:3, :3]
    yaw = float(np.degrees(np.arctan2(turn[0, 2], turn[2, 2])))
    eyes = float(np.linalg.norm(points[IRIS[0], :2] - points[IRIS[1], :2]) / np.cos(np.radians(yaw)))
    return points, yaw, eyes


def segment(model, crop):
    """Soft hair, skin (body and face) and clothes maps at crop size, edges snapped to the photo."""
    found = model.segment(picture(crop))
    maps = np.dstack([m.numpy_view().squeeze() for m in found.confidence_masks]).astype(np.float32)
    maps = cv2.resize(maps, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
    return {"hair": maps[..., 1], "skin": maps[..., 2] + maps[..., 3], "clothes": maps[..., 4]}


def cut(photo, cx, top, side):
    h, w = photo.shape[:2]
    side = int(min(side, h, w))
    x, y = int(np.clip(cx - side / 2, 0, w - side)), int(np.clip(top, 0, h - side))
    return photo[y:y + side, x:x + side], x, y, side


def chain_ends(model, photo, chin, ppc):
    """Both chain ends on the photo, from a wide view round the neck, or None."""
    crop, x, y, _ = cut(photo, chin[0], chin[1] - ABOVE_CM * ppc, WIDE_CM * ppc)
    maps = [cv2.resize(np.array(m.numpy_view().squeeze(), np.float32), crop.shape[1::-1], interpolation=cv2.INTER_LINEAR)
            for m in model.segment(picture(crop)).confidence_masks]
    # body: all that is neither background nor hair, so jewellery already worn counts too
    found = neck_ends.ends({"hair": maps[1], "body": 1 - maps[0] - maps[1]}, chin - (x, y), ppc)
    return found and ([[p[0] + x, p[1] + y] for p in found[0]], found[1])


def neck_points(layers, chin, ppc):
    """The older search, used when no corner between neck and shoulder is found. Follow the skin outline down from the chin. Returns both hide points and the narrowest part."""
    hair, skin = layers["hair"] > 0.5, layers["skin"] + layers["clothes"] > 0.5   # straps do not end the body
    side = skin.shape[0]
    x, rows = float(chin[0]), []
    first = int(np.clip(chin[1] + 0.2 * ppc, 0, side - 2))
    for y in range(first, min(side, first + int(7 * ppc)), 2):
        line = skin[y].copy()
        # thin locks lying over the neck do not end it
        edge = np.flatnonzero(np.diff(np.r_[0, line, 0]))
        for a, b in zip(edge[1::2], edge[2::2]):
            if b - a < 1.6 * ppc and hair[y, a:b].mean() > 0.5:
                line[a:b] = True
        edge = np.flatnonzero(np.diff(np.r_[0, line, 0]))
        runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a > 3 * ppc]
        if not runs:
            continue
        a, b = min(runs, key=lambda r: 0 if r[0] <= x < r[1] else min(abs(r[0] - x), abs(r[1] - x)))
        rows.append((y, a, b))
        x = (a + b) / 2
    if len(rows) < 20:
        sys.exit("the neck could not be found; use a photo that shows the neck and shoulders")
    rows = np.array(rows, float)
    for i in (1, 2):
        rows[:, i] = np.convolve(np.pad(rows[:, i], 7, "edge"), np.ones(15) / 15, "valid")
    width = rows[:, 2] - rows[:, 1]
    near = rows[:, 0] < rows[0, 0] + 3.5 * ppc
    n = int(np.argmin(np.where(near, width, np.inf)))
    down = (rows[n:, 0] - rows[n, 0]) / ppc
    hits = []
    for i, sign in ((1, -1), (2, 1)):
        out = (rows[n:, i] - rows[n, i]) * sign / ppc
        hit = np.flatnonzero((out >= OUT_CM) & (down <= LIMIT_CM))
        hits.append(n + hit[0] if len(hit) else None)
    seen = [k for k in hits if k is not None]
    points, how = [], []
    for k, (i, sign) in zip(hits, ((1, -1), (2, 1))):
        # hair hides this side: use the height of the side that shows, else a typical 2.4 cm
        row = k if k is not None else (seen[0] if seen else n + int(np.argmin(np.abs(down - 2.4))))
        # where hair ends, the outline jumps out to the shoulder: use the neck's edge just above that
        # (a small jump is only a loose lock of hair ending, so then keep the usual 1 cm)
        above, below = max(n, row - int(0.3 * ppc / 2)), min(len(rows) - 1, row + int(1.0 * ppc / 2))
        jump = (rows[below, i] - rows[n, i]) * sign > 2.5 * ppc
        move = np.clip((rows[above, i] - rows[n, i]) * sign, 0.2 * ppc, OUT_CM * ppc) if jump else OUT_CM * ppc
        points.append([float(rows[n, i] + sign * move), float(rows[row, 0])])
        how.append("seen" if k is not None else "level with the other side" if seen else "estimated")
    return under_clothes(layers, chin, ppc, points, how), how, rows[n].tolist()


def under_clothes(layers, chin, ppc, points, how):
    """Where clothes reach up to the neck, the chain goes under them: the end moves to the skin's edge at the height the clothes start."""
    skin, clothes, side, reach = layers["skin"] > 0.5, layers["clothes"], layers["skin"].shape[0], int(0.5 * ppc)
    x, rims = float(chin[0]), []
    for y in range(int(np.clip(chin[1] + 0.2 * ppc, 0, side - 2)), int(min(side, chin[1] + 7 * ppc)), 2):
        line = skin[y].copy()
        edge = np.flatnonzero(np.diff(np.r_[0, line, 0]))
        for a, b in zip(edge[1::2], edge[2::2]):        # straps, chains and thin locks have skin on both sides
            if b - a < 1.6 * ppc:
                line[a:b] = True
        edge = np.flatnonzero(np.diff(np.r_[0, line, 0]))
        runs = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a > 3 * ppc]
        if not runs:
            continue
        a, b = min(runs, key=lambda r: 0 if r[0] <= x < r[1] else min(abs(r[0] - x), abs(r[1] - x)))
        x = (a + b) / 2
        rims.append((y, a, b, *(z.size > 0 and z.mean() > 0.6 for z in (clothes[y, max(a - reach, 0):a], clothes[y, b:b + reach]))))
    if not rims:
        return points
    rims, first = np.array(rims, float), []
    for n in (0, 1):
        at = np.flatnonzero(rims[:, 3 + n] > 0)
        first.append(at[0] if len(at) and rims[at[0], 0] < points[n][1] + ppc else None)
    start = min((v for v in first if v is not None), default=None)
    if start is not None:
        for n in (0, 1):
            if first[n] is not None or how[n] != "seen":        # hair may hide where the clothes start: then level with the other side
                points[n], how[n] = [float(rims[start, 1 + n]), float(rims[start, 0])], "where the clothes meet the neck"
    return points


def light(photo, points):
    """Direction the light comes from (x right, y down), from how brightness changes over the face."""
    p = points[:468]
    grey = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32), (0, 0), 4)
    box = cv2.boundingRect(p[:, :2].astype(np.float32))
    grid = cv2.Subdiv2D((box[0] - 5, box[1] - 5, box[2] + 10, box[3] + 10))
    for q in p[:, :2]:
        grid.insert((float(q[0]), float(q[1])))
    normal, value = [], []
    for t in grid.getTriangleList().reshape(-1, 3, 2):
        ids = [int(np.argmin(((p[:, :2] - q) ** 2).sum(1))) for q in t]
        if max(np.linalg.norm(p[i, :2] - q) for i, q in zip(ids, t)) > 1:
            continue
        a, b, c = p[ids]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1:
            continue
        n = n / np.linalg.norm(n) * (-1 if n[2] > 0 else 1)      # towards the camera
        x, y = np.mean([a, b, c], axis=0)[:2].astype(int)
        if 0 <= y < grey.shape[0] and 0 <= x < grey.shape[1]:
            normal.append(n)
            value.append(grey[y, x])
    fit = np.linalg.lstsq(np.c_[np.array(normal), np.ones(len(normal))], np.array(value), rcond=None)[0]
    # people are lit from above; a reading from below means soft, even light
    return [float(fit[0]), float(min(fit[1], 0)), float(-fit[2])]


def body_turn(photo):
    """How far the body is turned, in degrees: + when the chest faces the right of the photo. 0 with a reason when it cannot be told.

    One reading can be 5-10 degrees off, so the photo is read as it is and mirrored, and the two are averaged."""
    h, w = photo.shape[:2]
    k = min(1.0, 1400 / max(h, w))
    small, turns = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), []
    options = vision.PoseLandmarkerOptions(base_options=base("pose_landmarker_full.task"))
    with vision.PoseLandmarker.create_from_options(options) as model:
        for view, sign in ((small, 1), (small[:, ::-1].copy(), -1)):
            found = model.detect(picture(view))
            if not found.pose_landmarks:
                return 0.0, "no body found"
            seen = [found.pose_landmarks[0][i] for i in SHOULDERS]
            if min(p.visibility for p in seen) < SURE or not all(-0.05 < p.x < 1.05 and 0 < p.y < 1 for p in seen):
                return 0.0, "shoulders not clearly in the photo"
            left, right = (found.pose_world_landmarks[0][i] for i in SHOULDERS)
            turns.append(sign * float(np.degrees(np.arctan2(left.z - right.z, left.x - right.x))))
    turn = sum(turns) / 2
    if abs(turns[0] - turns[1]) > UNSTEADY or max(map(abs, turns)) > MOST_TURN:
        return 0.0, f"readings of {turns[0]:.0f} and {turns[1]:.0f} degrees are not believed"
    return round(turn, 1), f"readings of {turns[0]:.0f} and {turns[1]:.0f} degrees"


def rules(model, photo, face, side, ppc):
    """The neck ends by the older rules: corners first, then the search near hair. Also the working area they were found in."""
    cx, top = face[152, 0], face[152, 1] - 0.25 * side
    found = chain_ends(model, photo, face[152, :2], ppc)
    if found:
        (left, right), how = found
        crop, x, y, size = cut(photo, (left[0] + right[0]) / 2, (left[1] + right[1]) / 2 - 0.275 * side, side)
        layers = segment(model, crop)
        left, right = ([p[0] - x, p[1] - y] for p in (left, right))
        if "under hair" in how or "beside hair" in how:             # the corner search stops at the tip of hair lying over the shoulder: the older search looks behind it
            try:
                older = neck_points(layers, face[152, :2] - (x, y), ppc)[0]
            except SystemExit:
                older = (left, right)
            ends = [left, right]
            for k in (0, 1):
                if how[k] == "under hair":
                    higher = ends[k][1] - older[k][1] > 0.5 * ppc
                    ends[k], how[k] = (older[k], "under hair, older search") if higher else (ends[k], "corner")
                elif how[k] == "beside hair":
                    aside, down = (older[k][0] - ends[k][0]) * (-1, 1)[k] / ppc, (older[k][1] - ends[k][1]) / ppc
                    ends[k], how[k] = (older[k], "beside hair, older search") if 0 < aside < 1.2 and 0 < down < 1.2 else (ends[k], "corner")
            left, right = ends
    for _ in range(0 if found else 3):      # first look under the chin, then re-centre on the neck itself
        crop, x, y, size = cut(photo, cx, top, side)
        layers = segment(model, crop)
        (left, right), how, _ = neck_points(layers, face[152, :2] - (x, y), ppc)
        cx, top = x + (left[0] + right[0]) / 2, y + (left[1] + right[1]) / 2 - 0.275 * side
    return [np.add(p, (x, y)) for p in (left, right)], list(how) if not isinstance(how, str) else [how] * 2, (crop, layers, x, y, size)


def neck_covered(area, ends, ppc):
    """Whether clothes, such as a turtleneck, cover the throat, 4 cm below the middle of the two ends. The model learned from bare necks and
    then marks the top of the cloth (R236). Seen on one such photo: cloth 0.92 there, 0.02 on 14 bare necks (R237)."""
    _, layers, x, y, _ = area
    cx, cy = np.mean(ends, 0) - (x, y) + (0, 4 * ppc)
    down, across = np.ogrid[:layers["clothes"].shape[0], :layers["clothes"].shape[1]]
    near = (across - cx) ** 2 + (down - cy) ** 2 < (0.5 * ppc) ** 2
    return bool(near.any() and layers["clothes"][near].mean() > 0.5)


def detect(path, out):
    photo = load(path)
    if photo is None:
        sys.exit(f"cannot read {path}")
    face, yaw, eyes = find_face(photo)
    side = 3.46 * eyes
    options = vision.ImageSegmenterOptions(base_options=base("selfie_multiclass_256x256.tflite"),
                                           output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(options) as model:
        notes, ppc = [], side / CROP_CM
        def around(ends):
            crop, x, y, size = cut(photo, (ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2 - 0.275 * side, side)
            return crop, segment(model, crop), x, y, size

        def around(ends):
            crop, x, y, size = cut(photo, (ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2 - 0.275 * side, side)
            return crop, segment(model, crop), x, y, size

        found, area = {}, None                   # every place found for the ends; ends.py picks per necklace
        try:
            ends, how, area = rules(model, photo, face, side, ppc)
            found["rules"] = {"ends": ends, "how": how, "sure": [1.0, 1.0]}
        except SystemExit:
            if not neck_model.FILE.exists():
                raise
        if neck_model.FILE.exists():
            seen, sure = neck_model.points(photo, face)
            seen_area = around(seen)
            if "rules" not in found or not neck_covered(seen_area, seen, ppc):
                found["model"] = {"ends": list(seen), "how": ["model", "model"], "sure": [float(v) for v in sure]}
                if "rules" not in found or min(sure) >= neck_model.SURE:
                    ends, how, area = list(seen), ["model", "model"], seen_area
        if len(found) == 1 and "model" in found and min(sure) < neck_model.SURE:
            notes.append("the neck is hard to see in this photo; please check where the necklace goes behind the neck")
        crop, layers, x, y, size = area
        left, right = (np.subtract(p, (x, y)) for p in ends)
    if size < 0.99 * side:
        notes.append("photo too small around the neck; crop is tighter than 22 cm")
    source = light(photo, face)
    turn, turn_how = body_turn(photo)
    person = {"reading": READING, "crop_px": size, "crop_at": [x, y], "px_per_cm": round(ppc, 2), "hide_left": [round(v) for v in left],
              "hide_right": [round(v) for v in right], "hide_how": how, "neck_width_px": round(right[0] - left[0]),
              "head_yaw_deg": round(yaw, 1), "body_turn_deg": turn, "body_turn_how": turn_how,
              "light_from": [round(v, 1) for v in source],
              "found": {k: {"left": (np.array(v["ends"][0]) - (x, y)).round(1).tolist(), "right": (np.array(v["ends"][1]) - (x, y)).round(1).tolist(), "how": list(v["how"]),
                              "sure": [round(s, 2) for s in v["sure"]]} for k, v in found.items()}, "notes": notes}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "person.json").write_text(json.dumps(person, indent=1))
    cv2.imwrite(str(out / "crop.png"), crop)
    np.savez_compressed(out / "layers.npz", **{k: (np.clip(v, 0, 1) * 255).astype(np.uint8) for k, v in layers.items()})
    return person


def extend(path, folder, out, height):
    """The same person with the working area reaching further down, for long necklaces. Nothing above changes."""
    photo, folder, out = load(path), Path(folder), Path(out)
    person = json.loads((folder / "person.json").read_text())
    (x, y), side = person["crop_at"], person["crop_px"]
    height = min(height, photo.shape[0] - y)
    if height <= side:
        return folder
    wide = min(height, photo.shape[1])           # hair and skin are found on a larger piece that still shows the head
    left = int(np.clip(x + side / 2 - wide / 2, 0, photo.shape[1] - wide))
    options = vision.ImageSegmenterOptions(base_options=base("selfie_multiclass_256x256.tflite"),
                                           output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(options) as model:
        more = segment(model, np.ascontiguousarray(photo[y:y + height, left:left + wide]))
    known = np.load(folder / "layers.npz")
    mix = np.clip((side - np.arange(height, dtype=np.float32)) / (0.1 * side), 0, 1)[:, None]    # no visible join
    layers = {}
    for k in known.files:
        old = np.pad(known[k].astype(np.float32), ((0, height - side), (0, 0)))
        new = np.clip(more[k][:, x - left:x - left + side], 0, 1) * 255
        layers[k] = (old * mix + new * (1 - mix)).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    (out / "person.json").write_text(json.dumps({**person, "crop_height": height}, indent=1))
    cv2.imwrite(str(out / "crop.png"), photo[y:y + height, x:x + side])
    np.savez_compressed(out / "layers.npz", **layers)
    if (folder / "body.npz").exists():
        shutil.copy(folder / "body.npz", out)
    return out


if __name__ == "__main__":
    print(json.dumps(detect(*sys.argv[1:3])))
