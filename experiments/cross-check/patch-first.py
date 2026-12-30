"""Adds the cross-check to a copy of the app: patch.py FOLDER"""
import sys; from pathlib import Path
D=Path(sys.argv[1])
def swap(name,*pairs):
    t=(D/name).read_text(encoding="utf-8")
    for a,b in pairs: assert t.count(a)==1,(name,a,t.count(a)); t=t.replace(a,b)
    (D/name).write_text(t,encoding="utf-8",newline="\n")
swap("body3d.py",
 ('BIGGEST = 2000 ','NECK = (3343, 1596)          # the neck-shoulder corners, picture left and right: the same surface points on every body\nAPART_CM = 3.25              # further apart than this, the photo search has gone wrong: good ends were at most 3.0 apart, 8 of 9 wrong readings more (R219)\nBIGGEST = 2000 '),
 ('def add(photo, folder):\n    """Put a saved 3D body into person.json, for place_necklace."""','''def check_ends(person, body, width):
    """Compare the neck ends found in the photo with the 3D body's neck corners. Where they are far apart the 3D corner is used. Returns notes.

    The 3D corner is less exact than a good photo reading, but never far off, so it only steps in for a reading that has gone wrong."""
    found = person.setdefault("ends_in_photo", {k: person[k] for k in ("hide_left", "hide_right", "hide_how")})      # always start from the photo's own reading
    person.update(found, hide_how=list(found["hide_how"]))
    w, h = body["size"]
    points = body["pred_vertices"][list(NECK)] + body["pred_cam_t"]
    corners = (points[:, :2] / points[:, 2:] * body["focal"] + (w / 2, h / 2)) * width / w - person["crop_at"]
    if not np.isfinite(corners).all() or corners.min() < 0 or corners.max() > person["crop_px"]:
        person["ends_apart_cm"] = None
        return []
    apart = [float(np.linalg.norm(corners[k] - person[side])) / person["px_per_cm"] for k, side in enumerate(("hide_left", "hide_right"))]
    person["ends_apart_cm"] = [round(v, 1) for v in apart]
    wrong = [k for k in (0, 1) if apart[k] > APART_CM]
    for k in wrong:
        person[("hide_left", "hide_right")[k]] = [round(float(v)) for v in corners[k]]
        person["hide_how"][k] = "3D body"
    if not wrong:
        return []
    return [f"the {'left and right ends' if len(wrong) == 2 else ('left', 'right')[wrong[0]] + ' end'} of the neck in the picture could not be read clearly, so the 3D body was used there; please check where the necklace goes behind the neck"]


def add(photo, folder):
    """Put a saved 3D body into person.json, for place_necklace. Returns notes."""'''),
 ('        line, lean = chest(body, photo.shape[1], person["crop_at"])\n','        line, lean = chest(body, photo.shape[1], person["crop_at"])\n        notes = check_ends(person, body, photo.shape[1])\n'),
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
