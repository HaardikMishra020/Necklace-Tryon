"""The person's body in 3D, read by SAM 3D Body on Kaggle, and where the middle of the chest runs on the photo.

A chain's lowest part rests on the middle of the chest, so this places it on turned and tilted bodies (R191, R193). A body leaning far
forward holds the pendant free: then it hangs straight down from the throat hollow (seen on one person only, R194).
"""
import json
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import vision

import kaggle_link
import read_person

MIDDLE = [*range(2852, 2856), *range(5681, 5715)]        # surface points on the middle line of the chest: the same on every body
NECK = (3343, 1596)                                      # the neck-shoulder corners, picture left and right: the same on every body
SHOULDERS, HIPS = (67, 68), (9, 10)                      # joints
BIGGEST = 2000          # the photo is sent at most this large


def person_box(photo):
    options = vision.ImageSegmenterOptions(base_options=read_person.base("selfie_multiclass_256x256.tflite"),
                                           output_confidence_masks=True, output_category_mask=False)
    with vision.ImageSegmenter.create_from_options(options) as model:
        layers = read_person.segment(model, photo)
    person = ((layers["hair"] + layers["skin"] + layers["clothes"]) > 0.5).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(person)
    if count < 2:
        raise kaggle_link.NoAnswer("no person was found in this photo")
    x, y, w, h, _ = stats[1 + stats[1:, 4].argmax()]
    return [int(x), int(y), int(x + w), int(y + h)]


def ask(photo, folder):
    """Send the photo to Kaggle and keep the answer with the person. Raises kaggle_link.NoAnswer."""
    link = kaggle_link.current()
    if link is None:
        raise kaggle_link.NoAnswer("Kaggle is not connected")
    k = min(1.0, BIGGEST / max(photo.shape[:2]))
    small = np.ascontiguousarray(cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else photo)
    sent = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    body = link.job("body", {"photo.jpg": sent}, {"box": person_box(small)})
    chest(body, 1, (0, 0))                       # an answer that cannot be used is not kept
    np.savez_compressed(Path(folder) / "body.npz", **body)


def chest(body, width, at):
    """The middle line of the chest, top to bottom, in the working area's pixels, and how far the body leans from upright."""
    w, h = body["size"]
    points = body["pred_vertices"][MIDDLE] + body["pred_cam_t"]
    flat = (points[:, :2] / points[:, 2:] * body["focal"] + (w / 2, h / 2)) * width / w - at
    joints = body["pred_keypoints_3d"]
    up = joints[list(SHOULDERS)].sum(0) - joints[list(HIPS)].sum(0)
    if not (np.isfinite(flat).all() and np.isfinite(up).all()):
        raise kaggle_link.NoAnswer("Kaggle sent an answer that cannot be used")
    return flat[np.argsort(flat[:, 1])], float(np.degrees(np.arccos(np.clip(-up[1] / np.linalg.norm(up), -1, 1))))


def corners(body, width, at):
    """The 3D body's two neck corners in the working area's pixels, picture left first."""
    w, h = body["size"]
    points = body["pred_vertices"][list(NECK)] + body["pred_cam_t"]
    return (points[:, :2] / points[:, 2:] * body["focal"] + (w / 2, h / 2)) * width / w - at


def add(photo, folder):
    """Put a saved 3D body into person.json, for place_necklace."""
    folder = Path(folder)
    person = json.loads((folder / "person.json").read_text())
    with np.load(folder / "body.npz", allow_pickle=False) as body:
        line, lean = chest(body, photo.shape[1], person["crop_at"])
        person["corners"] = np.round(corners(body, photo.shape[1], person["crop_at"]), 1).tolist()
    person.update(photo_width=photo.shape[1], chest_line=np.round(line, 1).tolist(), lean_deg=round(lean, 1))
    (folder / "person.json").write_text(json.dumps(person, indent=1))
