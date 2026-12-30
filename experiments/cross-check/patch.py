"""Adds the cross-check to a copy of the app: patch.py FOLDER"""
import sys; from pathlib import Path
D=Path(sys.argv[1])
def swap(name,*pairs):
    t=(D/name).read_text(encoding="utf-8")
    for a,b in pairs: assert t.count(a)==1,(name,a,t.count(a)); t=t.replace(a,b)
    (D/name).write_text(t,encoding="utf-8",newline="\n")
swap("body3d.py",
 ('BIGGEST = 2000 ','NECK = (3343, 1596)          # the neck-shoulder corners, picture left and right: the same surface points on every body\nAPART_CM = 3.25              # further apart than this, the photo search has gone wrong: good ends were at most 3.0 apart, 8 of 9 wrong readings more (R219)\nSLIDE_CM = 2.0               # a 3D corner on bare skin is moved outward at most this far\nBIGGEST = 2000 '),
 ('def add(photo, folder):\n    """Put a saved 3D body into person.json, for place_necklace."""','''def corners(body, width, at):
    """The 3D body's two neck corners in the working area's pixels, picture left first."""
    w, h = body["size"]
    points = body["pred_vertices"][list(NECK)] + body["pred_cam_t"]
    return (points[:, :2] / points[:, 2:] * body["focal"] + (w / 2, h / 2)) * width / w - at


def reframe(photo, folder, person, body):
    """When a neck corner lies outside the working area, the photo search had the neck in the wrong place: cut the area out again round the 3D corners."""
    seen, size, ppc = corners(body, photo.shape[1], person["crop_at"]), person["crop_px"], person["px_per_cm"]
    if not np.isfinite(seen).all() or (seen.min() >= 0 and seen.max() <= size):
        return
    middle = seen.mean(0) + person["crop_at"]
    crop, x, y, size = read_person.cut(photo, middle[0], middle[1] - 0.275 * size, read_person.CROP_CM * ppc)
    options = vision.ImageSegmenterOptions(base_options=read_person.base("selfie_multiclass_256x256.tflite"),
                                           output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(options) as model:
        layers = read_person.segment(model, np.ascontiguousarray(crop))
    move = np.subtract(person["crop_at"], (x, y))
    for ends in [person] + ([person["ends_in_photo"]] if "ends_in_photo" in person else []):
        for side in ("hide_left", "hide_right"):
            ends[side] = [int(v) for v in ends[side] + move]
    person.update(crop_at=[x, y], crop_px=size)
    cv2.imwrite(str(folder / "crop.png"), crop)
    np.savez_compressed(folder / "layers.npz", **{k: (np.clip(v, 0, 1) * 255).astype(np.uint8) for k, v in layers.items()})


def to_edge(point, side, skin, ppc):
    """A chain leaves the picture at the edge of the neck or under hair, never on bare skin: move a corner outward to where the skin ends."""
    x, y = (int(round(v)) for v in point)
    row, step, start = skin[y] > 0.5, (-1, 1)[side], x
    while 0 <= x < len(row) and row[x] and abs(x - start) <= SLIDE_CM * ppc:
        x += step
    return np.array([x, y], float) if 0 <= x < len(row) and not row[x] else np.array(point, float)


def check_ends(person, body, width, layers=None):
    """Compare the neck ends found in the photo with the 3D body's neck corners. Where they are far apart the 3D corner is used. Returns notes.

    The 3D corner is less exact than a good photo reading, but never far off, so it only steps in for a reading that has gone wrong.
    Under clothes it says nothing about where a chain lies on top of them, so there the photo's reading stays."""
    found = person.setdefault("ends_in_photo", {k: person[k] for k in ("hide_left", "hide_right", "hide_how")})      # always start from the photo's own reading
    person.update(found, hide_how=list(found["hide_how"]))
    spots, ppc, size = corners(body, width, person["crop_at"]), person["px_per_cm"], person["crop_px"]
    if not np.isfinite(spots).all() or spots.min() < 0 or spots.max() > size - 1:
        person["ends_apart_cm"] = None
        return []
    apart, wrong = [], []
    for k, name in enumerate(("hide_left", "hide_right")):
        covered = False
        if layers is not None:
            down, across = np.ogrid[:layers["skin"].shape[0], :layers["skin"].shape[1]]
            near = (across - spots[k][0]) ** 2 + (down - spots[k][1]) ** 2 <= max(0.4 * ppc, 2) ** 2
            covered = layers["clothes"][near].mean() > 0.5
            spots[k] = to_edge(spots[k], k, layers["skin"], ppc)
        apart.append(float(np.linalg.norm(spots[k] - person[name])) / ppc)
        if apart[k] > APART_CM and not covered:
            wrong.append(k)
            person[name] = [round(float(v)) for v in spots[k]]
            person["hide_how"][k] = "3D body"
    person["ends_apart_cm"] = [round(v, 1) for v in apart]
    if not wrong:
        return []
    return [f"the {'left and right ends' if len(wrong) == 2 else ('left', 'right')[wrong[0]] + ' end'} of the neck in the picture could not be read clearly, so the 3D body was used there; please check where the necklace goes behind the neck"]


def add(photo, folder):
    """Put a saved 3D body into person.json, for place_necklace. Returns notes."""'''),
 ('        line, lean = chest(body, photo.shape[1], person["crop_at"])\n','        body = {k: body[k] for k in body.files}\n    reframe(photo, folder, person, body)\n    line, lean = chest(body, photo.shape[1], person["crop_at"])\n    with np.load(folder / "layers.npz") as saved:\n        layers = {k: saved[k].astype(np.float32) / 255 for k in ("skin", "clothes")}\n    notes = check_ends(person, body, photo.shape[1], layers)\n'),
 ('    (folder / "person.json").write_text(json.dumps(person, indent=1))','    (folder / "person.json").write_text(json.dumps(person, indent=1))\n    return notes'))
swap("pipeline.py",
 ('        body3d.add(image, person)\n        return "Kaggle", []','        return "Kaggle", body3d.add(image, person)'),
 ('    where, notes = body(person_photo, person)\n','    where, notes = body(person_photo, person)\n    notes += read_person.scale_doubt(json.loads(saved.read_text()))\n'))
swap("read_person.py",
 ('READING = 4 ','READING = 5 '),
 ('IRIS = (468, 473)\n','IRIS = (468, 473)\nIRIS_CM, CLEAR_PX, CLEAR_YAW = 1.17, 20, 25     # the width of an iris; it is only measured when at least this wide, on a head turned less than this\nIRIS_USUAL = (0.90, 1.26)                       # iris scale against eye-distance scale: 1.02 to 1.15 on 7 clear photos, with room to spare (R219)\n'),
 ('def segment(model, crop):','''def iris_scale(points, yaw, ppc):
    """The scale from the width of the irises, as a share of the scale from the eye distance. None when they show too small or from the side."""
    wide = [max(np.linalg.norm(points[c + a, :2] - points[c + b, :2]) for a, b in ((1, 3), (2, 4))) for c in IRIS]
    return None if min(wide) < CLEAR_PX or abs(yaw) > CLEAR_YAW else round(float(np.mean(wide)) / IRIS_CM / ppc, 2)


def scale_doubt(person):
    """A note when the two rulers in the face disagree, for example on a child, whose eyes are closer together. The size itself is not changed."""
    share = person.get("iris_scale")
    if share is None or IRIS_USUAL[0] <= share <= IRIS_USUAL[1]:
        return []
    return [f"the necklace may be drawn too {'large' if share < IRIS_USUAL[0] else 'small'}: this person's eyes give two different sizes"]


def segment(model, crop):'''),
 ('"light_from": [round(v, 1) for v in source],\n','"light_from": [round(v, 1) for v in source], "iris_scale": iris_scale(face, yaw, ppc),\n'))
