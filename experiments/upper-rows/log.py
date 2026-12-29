import sys, shutil, uuid, json, cv2, numpy as np
sys.path.insert(0, "trials-app"); import server
E = "experiments/upper-rows/"; a, b, red = (cv2.imread(E + f) for f in ("a.jpg", "b.jpg", "red.jpg"))
cv2.imwrite(E + "before-after.jpg", np.vstack([np.hstack([red, a[1120:1680]]), np.hstack([b[:560], b[560:1120]])]))
name = uuid.uuid4().hex[:12] + ".jpg"; shutil.copy(E + "before-after.jpg", server.IMAGES / name)
con = server.db(); last = json.loads(con.execute("select body from records where kind='runs' order by id desc limit 1").fetchone()[0]); con.close(); last.pop("id", None)
last.update(output=name, test="Tall collar rests on the front of the neck", tested="Red-stone collar on the user's portrait, p1, p3, p4: app now (left of each pair) against the test copy (right)",
  outcome="Upper rows are back on all 4 people, smooth top edge; low collars look the same as before", verdict="Worked", tags="placement,collar,sam-3d-body",
  notes="Cause: the smooth chest surface runs up to 5 cm behind the front of the neck above the throat hollow, so those rows counted as hidden. Now the surface is raised to the neck, the front slides down 1.4-2.0 cm to stay level, and the ends turn back round the neck. Tries that failed: no slide (top edge arched up), one slide for the whole piece, and letting the hooks reach the chin (spike on the far side). Checked unchanged: diamond necklace on the portrait, gold collar on the portrait and p4. Left: small step at the far end on p4; lumpy diamonds. By eye. NOT in the app yet.")
n = server.save("runs", last); print("R%d" % n)
f = open("FINDINGS.md", encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in f else "\n"; L = f.split(nl)
i = [k for k, l in enumerate(L) if l.startswith("| Mirror symmetry finds the true ends")]; assert len(i) == 1
L.insert(i[0] + 1, f"| The upper rows of a tall collar vanished because the smooth chest surface runs behind the neck above the throat hollow. Raising that surface to the front of the neck, and letting the collar's front slide down 1.4-2.0 cm so it stays level, brings them back; low collars do not change. Test copy only, not in the app yet | R{n}; experiments/upper-rows/collar3d.py | Good (4 people, 1 tall collar, by eye) |")
j = [k for k, l in enumerate(L) if l.startswith("- Why do the upper rows of a tall collar")]; assert len(j) == 1; L[j[0]] = "- Why do small diamonds turn into lumps? (R203)"
open("FINDINGS.md", "w", encoding="utf-8", newline="").write(nl.join(L))
