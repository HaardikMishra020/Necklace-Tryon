"""Paste the necklace from a cropped-photo result back into the full portrait.

    python paste_back.py FULL CROP RESULT OUT

FULL   the original full photo
CROP   the crop of FULL that was given to the model (found in FULL automatically)
RESULT the model's output for that crop
Only the necklace and its shadow are taken from RESULT; every other pixel stays FULL's own.
"""
import sys
import cv2
import numpy as np


def locate(full, crop):
    """Top-left corner of the crop inside the full photo (the crop is at the photo's own scale)."""
    _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(full, crop, cv2.TM_CCOEFF_NORMED))
    if score < 0.95:
        sys.exit(f"crop not found in the full photo (match {score:.2f})")
    return loc


def align(result, crop):
    """Undo the small shift or zoom the model adds, judged on everything except what it painted."""
    a = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    unchanged = (cv2.GaussianBlur(cv2.absdiff(a, b), (0, 0), 5) < 18).astype(np.uint8)
    warp = np.eye(2, 3, dtype=np.float32)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE, stop, unchanged, 5)
    print("alignment", np.round(warp, 4).tolist())
    if np.abs(warp[:, :2] - np.eye(2)).max() > 0.03:  # a reframed result would smear the photo
        sys.exit("the model reframed the photo (zoom or tilt over 3%); not pasted")
    size = (crop.shape[1], crop.shape[0])
    return cv2.warpAffine(result, warp, size, flags=cv2.INTER_LANCZOS4 + cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def necklace_mask(result, crop):
    diff = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32) - cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    change = np.sqrt((cv2.GaussianBlur(diff, (0, 0), 1.5) ** 2).sum(axis=2))
    core = (change > 30).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # the necklace is the biggest changed region; also keep pieces near it, such as
    # loose balls, or a stretch of chain that hair has cut off from the rest
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(core, np.ones((15, 15), np.uint8)))
    main = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    distance = cv2.distanceTransform((labels != main).astype(np.uint8), cv2.DIST_L2, 5)
    near = [i for i in range(1, n)
            if distance[labels == i].min() <= 90 and core[labels == i].sum() >= 60]
    core &= np.isin(labels, [main] + near).astype(np.uint8)
    # widen to take in the contact shadow, then fade out so there is no hard edge
    wide = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    return core, cv2.GaussianBlur(wide.astype(np.float32), (0, 0), 7)


def match_skin(result, crop, core):
    """Shift the result's colours so its skin around the necklace matches the photo's."""
    ring = cv2.dilate(core, np.ones((91, 91), np.uint8)) - cv2.dilate(core, np.ones((45, 45), np.uint8))
    offset = np.median(crop[ring > 0].astype(np.float32) - result[ring > 0], axis=0)
    print("colour offset (BGR)", offset.tolist())
    return np.clip(result + offset, 0, 255)


def main(full_path, crop_path, result_path, out_path):
    full, crop, result = (cv2.imread(p) for p in (full_path, crop_path, result_path))
    x, y = locate(full, crop)
    h, w = crop.shape[:2]
    result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LANCZOS4)
    result = align(result, crop)
    core, mask = necklace_mask(result, crop)
    result = match_skin(result, crop, core)
    patch = full[y:y + h, x:x + w]
    patch[:] = np.clip(result * mask[..., None] + patch * (1 - mask[..., None]), 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, full)
    cv2.imwrite(out_path.rsplit(".", 1)[0] + "-mask.png", (mask * 255).astype(np.uint8))
    print("crop at", (x, y), "->", out_path)


if __name__ == "__main__":
    main(*sys.argv[1:5])
