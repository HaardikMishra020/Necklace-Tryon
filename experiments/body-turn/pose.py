"""What the body-pose model sees in each portrait: shoulders, hips, turn and lean. One photo at a time."""
import sys, json
sys.path.insert(0, "tryon")
import cv2, numpy as np, mediapipe as mp
from pathlib import Path
from mediapipe.tasks.python import vision
from read_person import base, picture
from prepare_necklace import load
T = Path("tryon-data/test-photos/people"); R = Path("tryon-data/results/20261229-165031-cd31c4-pendant-wood")
out = {}
opt = vision.PoseLandmarkerOptions(base_options=base("pose_landmarker_full.task"))
with vision.PoseLandmarker.create_from_options(opt) as model:
    for n, f in [*((f"p{i}", T / f"p{i}.jpg") for i in range(1, 6)), ("new", R / "full.jpg")]:
        im = load(f)[..., :3]; h, w = im.shape[:2]; k = min(1, 1400 / max(h, w)); r = model.detect(picture(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)))
        if not r.pose_landmarks: print(n, "no body found"); continue
        P = np.array([[p.x * w, p.y * h, p.visibility] for p in r.pose_landmarks[0]]); W = np.array([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]]) * 100
        sh = W[11] - W[12]; up = (W[11] + W[12] - W[23] - W[24]) / 2                       # person's left minus right shoulder, cm
        yaw = np.degrees(np.arctan2(sh[2], sh[0])); roll = np.degrees(np.arctan2(sh[1], sh[0])); lean = np.degrees(np.arctan2(up[2], -up[1])); side = np.degrees(np.arctan2(up[0], -up[1]))
        out[n] = dict(photo=[w, h], points=P[:25].round(3).tolist(), world=W[:25].round(2).tolist(), yaw=yaw, roll=roll, lean=lean, side=side)
        print(f"{n}: {w}x{h} shoulders ({P[12][0]:.0f},{P[12][1]:.0f}) ({P[11][0]:.0f},{P[11][1]:.0f}) seen {P[12][2]:.2f} {P[11][2]:.2f} hips seen {P[23][2]:.2f} | body turned {yaw:.0f}, shoulders sloped {roll:.0f}, lean fwd/back {lean:.0f}, sideways {side:.0f}", flush=True)
Path("experiments/body-turn/pose.json").write_text(json.dumps(out))
