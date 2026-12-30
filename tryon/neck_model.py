"""Where a necklace goes behind the neck, read by a small trained model (DINOv2-Small, trained on Kaggle; R232, R233).

Non-commercial use only: trained on CelebAMask-HQ and DeepFashion-MultiModal, both for non-commercial research, so the model must not go into a
product. How it was made: experiments/neck-points/README.md.
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

FILE = Path(__file__).resolve().parent / "models" / "neck_points.onnx"
EYES, MOUTH = (468, 473), (61, 291)      # face points
SIZE, SPAN, AT, CM = 448, 640, (-64, 130), 20.1      # the picture it looks at: 32 cm wide, in the lined-up frame where 1 cm is 20.1 pixels
SURE = 0.7                               # below this it was wrong by 2 cm or more on 3 of 3 unseen ends, above it on 2 of 92
HIDES = ("edge", "hair", "clothes")


def frame(face):
    """The face lined up as in the training photos, by eyes and mouth: from photo pixels to a 512 x 512 picture."""
    a, b = sorted((face[i, :2] for i in EYES), key=lambda p: p[0])
    eye, across = (a + b) / 2, b - a
    down = (face[MOUTH[0], :2] + face[MOUTH[1], :2]) / 2 - eye
    x = across - np.array([-down[1], down[0]])
    x *= max(np.hypot(*across) * 2, np.hypot(*down) * 1.8) / np.hypot(*x)
    y, c = np.array([-x[1], x[0]]), eye + down * 0.1
    return cv2.getAffineTransform(np.float32([c - x - y, c + x - y, c - x + y]), np.float32([[0, 0], [512, 0], [0, 512]]))


def points(photo, face):
    """Left and right in photo pixels, and how sure it is of each (0 to 1). It looks twice, once mirrored, and the answers are averaged."""
    to = frame(face)
    to[:, 2] -= AT
    to *= SIZE / SPAN
    view = cv2.warpAffine(photo, to, (SIZE, SIZE), flags=cv2.INTER_AREA if np.hypot(*to[:, 0]) < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    both = np.stack([view, view[:, ::-1]])[..., ::-1].astype(np.float32) / 255
    both = ((both - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).transpose(0, 3, 1, 2).astype(np.float32)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    model = onnxruntime.InferenceSession(str(FILE), options, providers=["CPUExecutionProvider"])
    maps = model.run(None, {model.get_inputs()[0].name: both})[0]
    n = maps.shape[-1]
    maps = maps.reshape(2, 3, 2, -1)[:, 1]                   # the resting spot; the choker spot came out the same (R234)
    maps = np.exp(maps - maps.max(-1, keepdims=True))
    maps /= maps.sum(-1, keepdims=True)
    spots = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2) + 0.5
    near = ((spots - spots[maps.argmax(-1)][..., None, :]) ** 2).sum(-1) < 3.5 ** 2
    sure = (maps * near).sum(-1)
    seen = ((maps * near)[..., None] * spots).sum(-2) / sure[..., None] / n
    seen[1], sure[1] = (seen[1] * (-1, 1) + (1, 0))[::-1], sure[1][::-1].copy()
    spot = (seen * sure[..., None]).sum(0) / sure.sum(0)[:, None] * SIZE
    return (spot - to[:, 2]) @ np.linalg.inv(to[:, :2]).T, sure.mean(0)
