import sys
from pathlib import Path
def sub(f, pairs):
    t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
    for a, b in pairs:
        assert t.count(a) == 1, (f, t.count(a), a); t = t.replace(a, b)
    open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
C = Path(sys.argv[1])
sub(C / "collar3d.py", [
 ("        self.neck_front(X, Y, F)\n", '''        # the jaw is not neck: near the neck's own axis only, or a low chin would push a collar far out
        ears = v0[[3, 4]].mean(0) + body["pred_cam_t"]; base = (left + right) / 2; axis = (ears - base) / np.linalg.norm(ears - base)
        from_axis = v - base; from_axis = np.linalg.norm(from_axis - (from_axis @ axis)[:, None] * axis, axis=1)
        self.neck_front(X, Y, F, from_axis < NECK_RADIUS)
'''),
 ("        self.v, self.faces, self.focal, self.size = v,", "        v0 = body[\"pred_keypoints_3d\"].astype(float)\n        self.v, self.faces, self.focal, self.size = v,"),
 ("    def neck_front(self, X, Y, F):", "    def neck_front(self, X, Y, F, neck):"),
 ("& (F3.min(1) > self.low - 0.05))", "& (F3.min(1) > self.low - 0.05) & neck[self.faces].all(1))"),
 ("PAST, CLEAR = 0.3, 0.2", "NECK_RADIUS = 0.085                                      # m: the front of the neck lies this near its axis, the chin does not\nPAST, CLEAR = 0.3, 0.2")])
sub(C / "neck_ends.py", [
 ("def ends(layers, chin, ppc):\n", '''def hair_over_shoulder(layers, body, chin, end, sign, ppc):
    """Whether hair lies over the shoulder just above this end: going outwards there, hair is followed by skin again. The real corner is then higher, under the hair."""
    skin, hair, rows = layers["body"] > 0.5, layers["hair"] > 0.5, []
    for y in range(int(max(end[1] - ppc, 0)), int(end[1] - 0.1 * ppc)):
        x = int(chin[0])
        while 0 < x < body.shape[1] - 1 and body[y, x]:
            x += sign
        line = np.arange(x, np.clip(x + sign * int(3 * ppc), 0, body.shape[1] - 1), sign)
        over = hair[y, line]
        rows.append(over[:max(int(0.2 * ppc), 1)].mean() > 0.5 and (skin[y, line] & ~over)[int(np.argmax(over)):].sum() > 0.3 * ppc if len(line) else False)
    return len(rows) > 0 and np.mean(rows) > 0.7


def ends(layers, chin, ppc):
'''),
 ('''    how = ["corner" if c else "level with the other side" for c in found]
''', '''    how = ["corner" if c else "level with the other side" for c in found]
    body = solid_body(layers, ppc)
    for k, sign in ((0, -1), (1, 1)):
        if found[k] is not None and hair_over_shoulder(layers, body, chin, found[k], sign, ppc):
            how[k] = "under hair"                # the older search may know better
''')])
