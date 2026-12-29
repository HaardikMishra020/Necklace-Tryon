import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
for a, b in [
 ("        self.low = F[near].min()\n", "        self.low = F[near].min()\n        self.neck_front(X, Y, F)\n"),
 ("    @staticmethod\n    def down(body):", '''    def neck_front(self, X, Y, F):
        """How far the front of the neck stands out from the chest's smooth surface, on a 1 mm grid: a tall collar rests against it.

        The chest's surface alone runs on behind the neck, and rows above the throat hollow would then count as hidden by it."""
        n = 200; put = np.stack([X * 1000 + n / 2, (Y - self.top) * 1000 + 15], -1)          # 20 cm across, from 1.5 cm above the corners down
        tri = put[self.faces]; F3 = F[self.faces]
        ok = np.flatnonzero((tri.max(1) > 0).all(1) & (tri.min(1) < n).all(1) & (F3.min(1) > self.low - 0.05))
        front = np.full((n, n), -1.0, np.float32)
        for i in ok[np.argsort(F3[ok].mean(1))]:
            cv2.fillConvexPoly(front, np.round(tri[i] * 8).astype(np.int32), float(F3[i].mean()), shift=3)
        gy, gx = np.mgrid[:n, :n] / 1000.0
        x, y = gx - n / 2000, gy + self.top - 0.015
        out = np.clip(front - np.maximum(self.terms(x, y) @ self.fit, self.low - 0.02), 0, 0.12) * np.clip((0.01 - y) / 0.02, 0, 1)      # fades out just below the throat hollow
        self.raised = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 6)

    def raise_by(self, x, y):
        at = [np.asarray(v, np.float32).reshape(-1, 1) for v in (x * 1000 + 100, np.maximum((y - self.top) * 1000 + 15, 0))]
        got = [cv2.remap(self.raised, a, b, cv2.INTER_LINEAR, borderValue=0).ravel() for a, b in zip(*(np.array_split(v, len(v) // 30000 + 1) for v in at))]
        return np.concatenate(got).reshape(np.shape(x))

    @staticmethod
    def down(body):'''),
 ("        f = lambda a, b: np.maximum(self.terms(a, b) @ self.fit, self.low - 0.02)\n", "        f = lambda a, b: np.maximum(self.terms(a, b) @ self.fit, self.low - 0.02) + self.raise_by(a, b)\n")]:
    assert t.count(a) == 1, a; t = t.replace(a, b)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
