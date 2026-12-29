import sys, shutil, uuid, json
sys.path.insert(0, "trials-app"); import server
name = uuid.uuid4().hex[:12] + ".jpg"; shutil.copy("experiments/sideways/sideways.jpg", server.IMAGES / name)
con = server.db(); last = json.loads(con.execute("select body from records where kind='runs' order by id desc limit 1").fetchone()[0]); con.close()
n = server.save("runs", dict(prompt_id="", seed="", steps="", time_sec="", rewritten="", keep="", next="", s_product="", s_face="", s_body="", s_real="", case_id=25, output=name, date="2026-12-29", model=last["model"], where=last["where"], resolution=last["resolution"],
  test="Wide collar with a hanging stone, added on the page", tested="User's own try-on (22:16). Pictures: photo as uploaded with the line the app traced; as the app stored it; result",
  outcome="Failed: the app turned an upright photo onto its side, so the piece lies sideways and distorted on the chest", verdict="Failed", tags="placement,collar,orientation,in-app",
  notes="The traced line runs down through the hanging stone instead of along the collar, so the 'opening' seemed to be at the side and the photo was turned 270 degrees. Cut-out is good. Mirror match 1.00 as uploaded, 0.87 as stored. A warning was recorded but the app carried on. Not fixed yet."))
print("R%d" % n)
f = open("FINDINGS.md", encoding="utf-8", newline="").read()
mark = "| Fixed points on the 3D body find the chain ends"
assert f.count(mark) == 1
nl = "\r\n" if "\r\n" in f else "\n"
row = f"| FAILED: a wide collar with a stone hanging below it is turned onto its side when added. The traced line goes down through the stone, so the app misjudges where the opening is. Mirror symmetry tells it apart: 1.00 upright, 0.87 sideways. The app noticed ('may be sideways') but carried on. Not fixed yet | R{n}; experiments/sideways/check.py | Solid cause (1 necklace) |{nl}"
open("FINDINGS.md", "w", encoding="utf-8", newline="").write(f.replace(mark, row + mark))
