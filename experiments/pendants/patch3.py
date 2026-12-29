import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
for a, b in [
 ("    if solid[0].any() or solid[-1].any() or solid[:, 0].any() or solid[:, -1].any():\n", '''    ends = line[[0, -1]]
    cut = (np.minimum(ends, (w, h) - ends).min(1) < 0.03 * max(h, w)).all()          # a chain that only touches the edge on its way round is still whole
    if (solid[0].any() or solid[-1].any() or solid[:, 0].any() or solid[:, -1].any()) and (cut or info["closed_loop"]):
'''),
 ('''    ends = line[[0, -1]]
    if info["kind"] == "flexible" and not info["closed_loop"] and (np.minimum(ends, (w, h) - ends).min(1) < 0.03 * max(h, w)).all() and''', '''    if info["kind"] == "flexible" and not info["closed_loop"] and cut and''')]:
    assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
