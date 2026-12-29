import sys, shutil, uuid, json
sys.path.insert(0, "trials-app"); import server
name = uuid.uuid4().hex[:12] + ".jpg"; shutil.copy("experiments/collar-ends/versions.jpg", server.IMAGES / name)
con = server.db(); last = json.loads(con.execute("select body from records where kind='runs' order by id desc limit 1").fetchone()[0]); con.close(); last.pop("id", None)
last.update(output=name, test="Why the wide collar's ends got worse on p1", tested="Silver collar on p1 through four versions: earlier, new end finder, plus 3D chest (app now), plus tall-collar fix (test copy). Reported by the user on their own try-on (22:32)",
  outcome="Worse than before, two causes: the new end finder puts the left end 1 cm lower, at the tip of a lock of hair; the 3D chest hides the end beads as 'behind the neck'", verdict="Failed", tags="placement,neck-ends,collar,regression",
  notes="Left end 0.3 cm outward and 1.0 cm down, so it sits on bare skin instead of under the hair; the outline just above it is 92% hair. Right end 0.7 cm inward and 0.6 cm up. The 3D version also keeps the side strands wide, where the flat one narrowed them. The tall-collar fix brings the end beads back but does not move the left end. R196 called p1 'as good as before': wrong. Not fixed yet.")
n = server.save("runs", last); print("R%d" % n)
f = open("FINDINGS.md", encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in f else "\n"; L = f.split(nl)
i = [k for k, l in enumerate(L) if l.startswith("| The new chain ends also suit stiff collars")]; assert len(i) == 1; i = i[0]
L[i] = L[i].replace("same on 6 people, better on 2 | R196 |", f"same on 5 people, better on 2, WORSE on p1 (corrected, see R{n}) | R196, R{n} |"); assert f"R{n}" in L[i]
L.insert(i + 1, f"| FAILED: the wide collar's ends on p1 are worse than in the earlier version. (1) The new end finder takes the tip of a lock of hair for the neck corner: left end 1.0 cm too low, on bare skin. (2) The 3D chest hides the end beads as 'behind the neck'; the tall-collar fix (R204) brings them back. Not fixed yet. Lesson: compare every change with the earlier good pictures, ends close up | R{n}; experiments/collar-ends/versions.jpg | Solid cause (1 photo) |")
open("FINDINGS.md", "w", encoding="utf-8", newline="").write(nl.join(L))
