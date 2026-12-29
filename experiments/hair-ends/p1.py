import sys, json, tempfile, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True; cv2.setNumThreads(1)
import read_person as rp
real = rp.neck_points
def spy(l, c, ppc): r = real(l, c, ppc); print("older search in this crop", np.round(r[0]), r[1]); return r
rp.neck_points = spy; ph = "tryon-data/tests/people/p1/photo.jpg"
with tempfile.TemporaryDirectory() as t: q = rp.detect(ph, Path(t) / "a")
o = np.array(q["crop_at"]); pts = [np.array(q[k]) + o for k in ("hide_left", "hide_right")]; print("crop at", o, "ends", pts, q["hide_how"], "| approved run:", [1007, 1357], [1624, 1435])
im = cv2.imread(ph); r = 190; T = []
for new, old in zip(pts, ([1007, 1357], [1624, 1435])):
    m = im.copy(); cv2.circle(m, tuple(int(v) for v in new), 5, (0, 0, 255), -1); cv2.circle(m, tuple(old), 5, (0, 255, 0), -1); c = (new + old) // 2; T.append(cv2.resize(m[int(c[1]) - r:int(c[1]) + r, int(c[0]) - r:int(c[0]) + r], (760, 760), interpolation=cv2.INTER_CUBIC))
cv2.imwrite("experiments/hair-ends/p1.jpg", np.hstack(T))
