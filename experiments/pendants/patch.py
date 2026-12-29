import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
for a, b in [
 ("    solid = cv2.copyMakeBorder(solid, 6, 6, 6, 6, cv2.BORDER_CONSTANT)\n", "    solid = cv2.copyMakeBorder(solid, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT)\n"),
 ("GRID = 1800, 360          # longest side for the colour work, and for finding the path\n", "GRID = 1800, 360          # longest side for the colour work, and for finding the path\nPAD = 20                        # empty margin on that grid: wide enough that closing small breaks cannot seal it where the necklace touches the photo's edge\n"),
 ("        inner = [i for i in range(1, count) if i != outside and stats[i, 4] > 0.12 * box]\n", "        # the loop's opening starts near the top of the piece; one that starts lower is a hole in the pendant\n        inner = [i for i in range(1, count) if i != outside and stats[i, 4] > 0.12 * box and stats[i, 1] - ys.min() < 0.3 * np.ptp(ys)]\n"),
 ("    return (path - 6) / k, (centre - 6) / k, hole is not None\n", "    return (path - PAD) / k, (centre - PAD) / k, hole is not None\n"),
 ("np.stack([(x - 6) / k, (y - 6) / k], -1)", "np.stack([(x - PAD) / k, (y - PAD) / k], -1)"),
 ("    return bad\n\n\ndef find_balls", '''    ends = line[[0, -1]]
    if info["kind"] == "flexible" and not info["closed_loop"] and (np.minimum(ends, (w, h) - ends).min(1) < 0.03 * max(h, w)).all() and np.ptp(line[:, 0]) < 0.75 * info["width_px"]:
        bad.append(CUT_OFF)
    return bad


def find_balls'''),
 ('if "covers" in w or "leaves" in w]\n', 'if "covers" in w or "leaves" in w or w == CUT_OFF]\n'),
 ("def check(info, alpha, line, image):\n", 'CUT_OFF = "the photo shows only the lowest part of the chain, so the pendant\'s real size cannot be told; use a photo that shows the whole chain"\n\n\ndef check(info, alpha, line, image):\n')]:
    assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
