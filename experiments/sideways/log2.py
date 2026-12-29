import sys, shutil, uuid, json
sys.path.insert(0, "trials-app"); import server
p = "tryon-data/necklaces/diamond-necklace-02/necklace.json"; d = json.load(open(p)); d["cut_out"] = "BiRefNet_HR on Kaggle"; open(p, "w").write(json.dumps(d, indent=1))
name = uuid.uuid4().hex[:12] + ".jpg"; shutil.copy("experiments/sideways/before-after.jpg", server.IMAGES / name)
con = server.db(); last = json.loads(con.execute("select body from records where kind='runs' order by id desc limit 1").fetchone()[0]); con.close()
last.pop("id", None)
last.update(output=name, test="Which way up a necklace goes, found by mirroring", tested="Same necklace and portrait as R202, before (left) and after (right) the fix",
  outcome="Upright and centred, both stones in place. Still wrong: the collar's upper rows are missing at the front, the top edge is ragged, and the small diamonds look like lumps", verdict="Partly", tags="placement,collar,orientation,in-app",
  notes="Chain ends now come from mirror symmetry when the old ends do not mirror each other. All 6 open necklaces come out upright when fed in at 0, 90, 180 and 270 degrees. The 7 other necklaces keep exactly the same line. If the direction stays unclear the photo is refused with a reason. Closed-loop necklaces are still never turned. In the app.")
n = server.save("runs", last); print("R%d" % n)
f = open("FINDINGS.md", encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in f else "\n"
L = f.split(nl); i = [k for k, l in enumerate(L) if l.startswith("| FAILED: a wide collar with a stone")]; assert len(i) == 1; i = i[0]
L[i] = L[i].replace("Not fixed yet |", f"Fixed the same day, see R{n} |")
L.insert(i + 1, f"| Mirror symmetry finds the true ends of a necklace with a stone hanging in the middle, so it is turned the right way up: 6 of 6 open necklaces right from all four directions, the other 7 necklaces unchanged. Unclear direction is now refused. In the app since 2026-12-29 | R{n}; tryon/prepare_necklace.py (even_ends), experiments/sideways/ | Good (8 necklaces, only 1 with a hanging stone on a collar) |")
j = max(k for k, l in enumerate(L) if l.startswith("- How should a stiff necklace lie on a body leaning far"))
L.insert(j + 1, f"- Why do the upper rows of a tall collar go missing at the front of the neck, and why do small diamonds turn into lumps? (R{n})")
open("FINDINGS.md", "w", encoding="utf-8", newline="").write(nl.join(L))
r = open("tryon/README.md", encoding="utf-8", newline="").read(); m = "- **Turned bodies:**"; assert r.count(m) == 1; e = "\r\n" if "\r\n" in r else "\n"
open("tryon/README.md", "w", encoding="utf-8", newline="").write(r.replace(m, "- **Which way up:** `prepare_necklace.py` turns a sideways or upside-down photo so the opening is at the top. On an even piece the ends are found by mirroring its halves, so a hanging stone cannot mislead it. If it is still unclear, the photo is refused. Closed-loop necklaces are not turned. The older files are in `old-versions/2026-12-29-before-direction-fix`." + e + m))
