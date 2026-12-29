def sub(path, pairs):
    t = open(path, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
    for a, b in pairs:
        assert t.count(a) == 1, (path, t.count(a), a[:60]); t = t.replace(a, b)
    open(path, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
sub("tryon/collar3d.py", [
 ("def upright(alpha):\n", "def upright(alpha, reach=21):\n"),
 ("the turn at which it best matches its own mirror image.\"\"\"", "the turn at which it best matches its own mirror image.\n\n    reach: how far from upright to look, in degrees; 90 looks everywhere, but cannot tell upright from upside down.\"\"\""),
 ("((3.0, 21), (1.0, 3), (0.25, 1))", "((3.0, reach), (1.0, 3), (0.25, 1))")])
sub("tryon/prepare_necklace.py", [
 ("def follow(alpha):\n", '''def even_ends(alpha, shut, cost, a, b, k):
    """The ends of a piece whose halves mirror each other: on each side, the point farthest from the middle along the piece.

    The two points farthest apart can lie on a stone hanging in the middle; then the line would run down through it.
    a and b are returned unchanged when they already mirror each other, or when the piece is not even enough to tell.
    """
    spin, middle, _, match = upright(alpha, 90)
    if match < EVEN:
        return a, b
    rows, cols = np.indices(shut.shape)
    place = lambda y, x: np.stack([(x - 6) / k, (y - 6) / k], -1) @ spin.T - (middle, 0)
    p, q = place(*a), place(*b)
    if np.hypot(p[0] + q[0], p[1] - q[1]) * k < 0.15 * GRID:
        return a, b
    across = place(rows, cols)[..., 0] * k
    cheap = np.where(np.abs(across) < 1, 1e-6, cost)      # free along the middle: distances then count from it
    far = walk(cheap, np.unravel_index(np.argmin(np.abs(across)), shut.shape))
    return tuple(np.unravel_index(np.argmax(np.where((shut > 0) & side, far, -1)), shut.shape) for side in (across < 0, across > 0))


def follow(alpha):
'''),
 ("        b = np.unravel_index(np.argmax(reach(a)), shut.shape)\n", "        b = np.unravel_index(np.argmax(reach(a)), shut.shape)\n        a, b = even_ends(alpha, shut, cost, a, b, k)\n"),
 ('''    serious = [w for w in info["warnings"] if "covers" in w or "leaves" in w]
''', '''    serious = [w for w in info["warnings"] if "covers" in w or "leaves" in w]
    if not info["closed_loop"] and any("lowest point" in w for w in info["warnings"]):
        serious.append("it is not clear which way up this necklace goes; use a photo of it from the front, with its opening at the top")
'''),
])
