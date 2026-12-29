import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0]); C = Path(sys.argv[1])
sub(C / "read_person.py", [
 ("            left, right = ([p[0] - x, p[1] - y] for p in (left, right))\n", '''            left, right = ([p[0] - x, p[1] - y] for p in (left, right))
            if "under hair" in how:             # the corner search stops at the tip of hair lying over the shoulder: the older search looks behind it
                try:
                    older = neck_points(layers, face[152, :2] - (x, y), ppc)[0]
                except SystemExit:
                    older = (left, right)
                ends = [left, right]
                for k in (0, 1):
                    if how[k] == "under hair":
                        higher = ends[k][1] - older[k][1] > 0.5 * ppc
                        ends[k], how[k] = (older[k], "under hair, older search") if higher else (ends[k], "corner")
                left, right = ends
'''),
 ("READING = 3 ", "READING = 4 ")])
sub(C / "collar3d.py", [("    slide = cv2.GaussianBlur(slide", '''    slide *= np.clip(np.median(slide[80:121]) / 0.005, 0, 1)           # a low collar's front lies on the chest: nothing to slide
    slide = cv2.GaussianBlur(slide''')])
