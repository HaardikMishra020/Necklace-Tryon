import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
for a, b in [
 ("        self.low = F[near].min()\n", "        self.low = F[near].min()\n        self.rise = float(max(-(self.out @ self.down(body)), 0) / (self.y @ self.down(body)))      # standing out from the chest by 1 also lifts by this\n"),
 ("    def onto(p, share):\n", '''    # a collar resting on the front of the neck stands out from the chest; it goes round the neck level, so its front slides down as far as that lifts it
    r = np.argwhere(alpha > 110)[:, ::-1] @ spin.T
    inner = (r[np.abs(r[:, 0] - middle) * size < 0.005, 1].min() - top) * size + chest.top - PAST / 100
    slide = 0.0
    for _ in range(20):
        slide += 0.5 * (float(chest.raise_by(np.zeros(1), np.array([inner + slide]))[0]) * chest.rise - slide)

    def onto(p, share):
'''),
 ("        return x, y\n    return onto, size, {", "        return x, y + slide * (1 - (2 * share - 1) ** 2)\n    return onto, size, {\"slid_down_cm\": round(slide * 100, 1), ")]:
    assert t.count(a) == 1, a; t = t.replace(a, b)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
