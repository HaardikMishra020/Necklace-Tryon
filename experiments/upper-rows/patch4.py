import sys
f = sys.argv[1]; t = open(f, encoding="utf-8", newline="").read(); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
a = "        self.raised = cv2.GaussianBlur(out.astype(np.float32), (0, 0), 6)\n"; assert t.count(a) == 1
t = t.replace(a, '''        out[:35] = out[35]                                     # higher up the chin would stand out
        aside = np.clip((np.abs(x - (self.neck[0][0] + self.neck[1][0]) / 2) / self.half - 0.5) / 0.4, 0, 1)
        out *= 1 - aside * np.clip(1 - (y - self.top) / 0.03, 0, 1)         # the ends turn back round the side of the neck
''' + a)
open(f, "w", encoding="utf-8", newline="").write(t.replace("\n", "\r\n") if crlf else t)
