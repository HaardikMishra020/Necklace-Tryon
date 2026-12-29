import sys, cv2, numpy as np
cv2.setNumThreads(1)
sys.path.insert(0, "tryon")
from collar3d import upright
import prepare_necklace as pn
N = "tryon-data/necklaces/diamond-necklace-02/"
p = cv2.imread(N + "product.png", -1); print(p.shape)
back = np.rot90(p, 1).copy()                       # undo the app's 270
for name, q in (("as stored", p), ("as uploaded", back)):
    a = q[..., 3]; _, _, t, hit = upright(a)
    i = pn.understand(q[..., :3].copy(), a); l = np.array(i["line"]); 
    print(name, "mirror", round(hit, 3), "tilt", t, "| line ends", l[0], l[-1], "lowest at", round(l[:, 1].argmax() / len(l), 2), i["warnings"])
def show(q):
    a = q[..., 3:] / 255.; return (q[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
def h(im): return cv2.resize(im, (int(im.shape[1] * 800 / im.shape[0]), 800), interpolation=cv2.INTER_AREA)
i = pn.understand(back[..., :3].copy(), back[..., 3])
one = show(back); cv2.polylines(one, [np.int32(i["line"])], False, (0, 0, 255), 6)
import glob
cv2.imwrite("experiments/sideways/sideways.jpg", np.hstack([h(one), h(show(p)), h(cv2.imread(glob.glob("tryon-data/results/20261229-221615*/result.png")[0]))]))
