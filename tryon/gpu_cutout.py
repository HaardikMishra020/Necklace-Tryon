"""Cuts a necklace out of its photo with BiRefNet_HR on Kaggle, the best cut-out so far (R147, R150-R155)."""
import cv2
import numpy as np
from PIL import Image

import kaggle_link

BIGGEST = 2400          # the photo is sent at most this large


def cut_out(photo, file):
    """Save the photo as a PNG with the outline as transparency. The background colours stay underneath: the shadow clean-up needs them.

    Raises kaggle_link.NoAnswer.
    """
    link = kaggle_link.current()
    if link is None:
        raise kaggle_link.NoAnswer("Kaggle is not connected")
    k = min(1.0, BIGGEST / max(photo.shape[:2]))
    photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else photo
    sent = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tobytes()
    mask = link.job("cutout", {"photo.jpg": sent}, {}).get("mask")
    if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
        raise kaggle_link.NoAnswer("Kaggle sent an answer that cannot be used")
    share = float((mask > 128).mean())
    if share < 0.002:
        raise kaggle_link.NoAnswer("no necklace was found in this photo")
    if share > 0.9:
        raise kaggle_link.NoAnswer("the necklace could not be told from the background")
    alpha = np.asarray(Image.fromarray(mask).resize(photo.shape[1::-1], Image.BILINEAR))
    cv2.imwrite(str(file), np.dstack([photo, alpha]))
