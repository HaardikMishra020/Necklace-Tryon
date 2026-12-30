"""The whole try-on in two actions. A UI only needs these two functions.

    prepare(photo, name)            once per necklace, beforehand
    try_on(person_photo, name)      when a user uploads a photo; returns the finished picture

From the command line, in the project folder:
    tryon\\.venv\\Scripts\\python tryon\\pipeline.py prepare NECKLACE_PHOTO NAME
    tryon\\.venv\\Scripts\\python tryon\\pipeline.py try PERSON_PHOTO NAME [worn_length_cm]
"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_link  # noqa: E402
import place_necklace  # noqa: E402
import prepare_necklace  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "tryon-data"
NECKLACES, PEOPLE, RESULTS = DATA / "necklaces", DATA / "people", DATA / "results"


class CannotUse(Exception):
    """A photo could not be used. The message says why, in words fit for the user."""


def run(step, *args):
    try:
        return step(*args)
    except SystemExit as reason:             # the steps stop this way when a photo is not good enough
        raise CannotUse(str(reason)) from None


def short_name(text):
    name = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    if not name:
        raise CannotUse("give the necklace a name with letters or numbers")
    return name


def prepared():
    """Names of the necklaces that are ready to try on."""
    return sorted(p.parent.name for p in NECKLACES.glob("*/necklace.json"))


def delete(name):
    """Remove a saved necklace for good. Pictures already made with it stay."""
    if name not in prepared():               # only names from the list itself, so nothing outside the necklaces folder can be reached
        raise CannotUse("this necklace is not saved here any more")
    folder = NECKLACES / name
    (folder / "necklace.json").unlink()      # first, so that a half deleted necklace is never offered
    shutil.rmtree(folder)


def prepare(photo, name, pendant_mm=None):
    """Cut out (on Kaggle), trace, classify and give depth to a necklace. Replaces an earlier one only if this one succeeds.

    A photo that already has a transparent background keeps its own cut-out and needs no Kaggle.
    """
    began, name = time.time(), short_name(name)
    image = prepare_necklace.load(photo)
    if image is None:
        raise CannotUse("this file is not a picture that can be read")
    import read_person
    if read_person.faces(image):
        raise CannotUse("this photo shows a person; use a photo of the necklace on its own")
    fresh = NECKLACES / f".new-{name}"
    shutil.rmtree(fresh, ignore_errors=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            source, cut = photo, "its own transparency"
            if run(prepare_necklace.read, photo)[1] is None:
                import gpu_cutout
                source, cut = Path(tmp) / "cut.png", "BiRefNet_HR on Kaggle"
                try:
                    gpu_cutout.cut_out(image, source)
                except kaggle_link.NoAnswer as reason:      # no weaker cut-out in its place: a necklace is prepared once and used often
                    raise CannotUse(f"not added, because {reason}") from None
            info = run(prepare_necklace.analyse, source, fresh, pendant_mm / 10 if pendant_mm else None)
        info["cut_out"] = cut
        doubt = run(place_necklace.size_doubt, info)
        (fresh / "necklace.json").write_text(json.dumps(info, indent=1))
        final = NECKLACES / name
        shutil.rmtree(final, ignore_errors=True)
        fresh.rename(final)
    finally:
        shutil.rmtree(fresh, ignore_errors=True)
    return {"name": name, "folder": str(final), "kind": info["kind"], "material": info["material"], "pendant": bool(info["pendant"]),
            "cut_out": cut, "warnings": info["warnings"] + ([doubt] if doubt else []), "seconds": round(time.time() - began, 1)}


def body(photo, person):
    """Add the 3D body, read on Kaggle, to a person. Without Kaggle the laptop's own reading stays. Returns who read the body, and notes."""
    if not (person / "body.npz").exists() and kaggle_link.current() is None:
        return "laptop", []
    import body3d
    image = prepare_necklace.load(photo)
    try:
        if not (person / "body.npz").exists():
            body3d.ask(image, person)
        body3d.add(image, person)
        return "Kaggle", []
    except kaggle_link.NoAnswer as reason:
        return "laptop", [f"placed without Kaggle, because {reason}"]


def try_on(person_photo, name, length_cm=None):
    """Place a prepared necklace on a person's photo. The full picture is saved as full.jpg."""
    import read_person                       # loads the face and hair models, so only when needed
    began, name = time.time(), short_name(name)
    if name not in prepared():
        raise CannotUse(f"the necklace '{name}' has not been prepared yet")
    person_photo = Path(person_photo)
    if not person_photo.is_file():
        raise CannotUse(f"cannot find {person_photo}")
    if prepare_necklace.load(person_photo) is None:
        raise CannotUse("this file is not a picture that can be read")
    key = hashlib.sha256(person_photo.read_bytes()).hexdigest()[:12]
    way = read_person.by_model(json.loads((NECKLACES / name / "necklace.json").read_text()), length_cm or place_necklace.LENGTH_CM)
    person = PEOPLE / (key + ("-model" if way else "-rules"))        # the two ways of finding the neck ends are kept apart
    saved = person / "person.json"               # the same photo is only analysed once
    if not (person / "layers.npz").exists() or json.loads(saved.read_text()).get("reading") != read_person.READING:
        run(read_person.detect, person_photo, person, way)
    for known in (PEOPLE / key, PEOPLE / f"{key}-model", PEOPLE / f"{key}-rules"):      # a 3D body need not be asked for twice
        if (known / "body.npz").exists() and not (person / "body.npz").exists():
            shutil.copy(known / "body.npz", person)
    where, notes = body(person_photo, person)
    notes = [n for n in json.loads(saved.read_text())["notes"] if n.startswith("the neck is hard")] + notes
    read = time.time()
    out = RESULTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{key[:6]}-{name}"
    length = [length_cm] if length_cm else []
    need = run(place_necklace.room, person, NECKLACES / name, *length)
    with tempfile.TemporaryDirectory() as tmp:       # a long necklace needs more of the photo
        area = run(read_person.extend, person_photo, person, tmp, need)
        report = run(place_necklace.wear, area, NECKLACES / name, out, *length)
    x, y = json.loads((person / "person.json").read_text())["crop_at"]
    full, close = prepare_necklace.load(person_photo), cv2.imread(str(out / "result.png"))
    full = full[..., :3].copy()
    full[y:y + close.shape[0], x:x + close.shape[1]] = close
    cv2.imwrite(str(out / "full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"full": str(out / "full.jpg"), "closeup": str(out / "result.png"), "folder": str(out), "warnings": report["warnings"] + notes, "body": where,
            "seconds_reading_person": round(read - began, 1), "seconds_total": round(time.time() - began, 1)}


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 4 and sys.argv[1] == "prepare":
            answer = prepare(sys.argv[2], sys.argv[3])
        elif len(sys.argv) >= 4 and sys.argv[1] == "try":
            answer = try_on(sys.argv[2], sys.argv[3], *(float(v) for v in sys.argv[4:5]))
        else:
            sys.exit(__doc__)
        print(json.dumps(answer, indent=1))
    except CannotUse as reason:
        sys.exit(f"Cannot use this photo: {reason}")
