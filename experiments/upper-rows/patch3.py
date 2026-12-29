import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
a = t.index("    inner = (r[np.abs(r[:, 0]"); b = t.index("    def onto(p, share):\n")
t = t[:a] + '''    along = np.linspace(0, 1, len(q)); r = r[np.argsort(r[:, 0])]
    cut = np.searchsorted(r[:, 0], np.c_[q[:, 0] - 0.003 / size, q[:, 0] + 0.003 / size])
    inner = np.array([r[i:j, 1].min() if j > i else top for i, j in cut])                 # the piece's upper edge above each point of the line
    x, y = (q[:, 0] - middle) * size, (inner - top) * size + chest.top - PAST / 100
    slide = np.zeros(len(q))
    for _ in range(20):
        slide += 0.5 * (chest.raise_by(x, y + slide) * chest.rise - slide)
    slide = cv2.GaussianBlur(slide.reshape(-1, 1).astype(np.float32), (0, 0), 0.04 * len(q)).ravel() * np.clip(4 * np.minimum(along, 1 - along) / 0.4, 0, 1)

''' + t[b:]
for a, b in [("y + slide * (1 - (2 * share - 1) ** 2)", "y + np.interp(share, along, slide)"), ("round(slide * 100, 1)", "round(float(slide.max()) * 100, 1)")]:
    assert t.count(a) == 1, a; t = t.replace(a, b)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
