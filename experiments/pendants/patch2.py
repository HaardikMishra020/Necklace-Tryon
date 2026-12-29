import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
for a, b in [
 ("    path = walk(cost, a, b)\n    if arc(path)", '''    path = walk(cost, a, b)
    if hole is None and (shut[path[:, 1].astype(int), path[:, 0].astype(int)] == 0).sum() > 0.05 * GRID:
        # the way jumped the gap between the two ends: look again, keeping to the piece itself
        count, labels, stats, _ = cv2.connectedComponentsWithStats(shut)
        biggest = 1 + int(np.argmax(stats[1:, 4]))
        if solid[labels == biggest].sum() > 0.95 * solid.sum():
            shut = (labels == biggest).astype(np.uint8)
            cost = np.where(shut > 0, cost, 1e5)
            rows, cols = np.nonzero(shut)
            start = int(np.argmin(rows + 0.001 * cols))
            a = np.unravel_index(np.argmax(reach((rows[start], cols[start]))), shut.shape)
            b = np.unravel_index(np.argmax(reach(a)), shut.shape)
            path = walk(cost, a, b)
    if arc(path)''')]:
    assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
