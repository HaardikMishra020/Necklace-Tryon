import sys, shutil, uuid, json, cv2, numpy as np
C = sys.argv[1]
old = cv2.imread("experiments/hair-ends/result.jpg"); drops = old[2100:]
a = [cv2.imread(f"{C}/{p}") for p in ("next4/collar-beside-hair.jpg", "next3/pendant-front.jpg")]
cv2.imwrite("experiments/hair-ends/result.jpg", np.vstack([*a, drops]))
sys.path.insert(0, "trials-app"); import server
con = server.db(); base = json.loads(con.execute("select body from records where kind='runs' order by id desc limit 1").fetchone()[0]); con.close(); base.pop("id", None)
name = uuid.uuid4().hex[:12] + ".jpg"; shutil.copy("experiments/hair-ends/result.jpg", server.IMAGES / name)
n = server.save("runs", {**base, "output": name, "test": "Neck ends under hair, and the kink in the diamond drops",
 "tested": "Test copy with the pendant, tall-collar, hair and kink fixes on the 10 approved cases. Pictures: approved left, new right",
 "outcome": "8 of 10 cases pass. Kink gone. On p1 both ends go under the hair again, but the collar and the pendant still fail the numbers",
 "verdict": "Partly", "tags": "tests,neck ends,hair,collar",
 "notes": "Kink: the chin was taken for the front of the neck and pushed the collar out. Hair: the corner search stopped at the tip of a hair lock; the older search is used when hair lies over the shoulder or touches it beside a bare corner. Both hair rules were made on ONE person (p1); no other test person triggers them. Still failing on p1: pendant lowest point 0.7 cm sideways (3D chest centre, R190); collar lowest point 0.4 cm, ends 0.7 cm (mostly the hidden overshoot). Tried and dropped: longer overshoot for collars (a silver spike beside the hair). Eight passing cases were drawn in full one copy earlier; their positions were checked again on the final copy. NOT in the app."})
print("R%d" % n)
f = open("FINDINGS.md", encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in f else "\n"; L = f.split(nl)
i = [k for k, l in enumerate(L) if l.startswith("| Ten fixed cases with approved pictures")]; assert len(i) == 1
L[i[0]+1:i[0]+1] = [f"| The tall-collar fix kinked low collars because the chin was taken for the front of the neck; counting only points within 8.5 cm of the neck's axis, and not sliding a low collar, removes the kink | R{n}; experiments/hair-ends/ | Good (all 4 collar cases on other people pass) |",
 f"| Where hair lies over the shoulder, or touches it beside a bare corner, the corner search stops too early and the older search is better: both ends go under the hair again. Test copy only | R{n}; experiments/hair-ends/ | Early (1 person; 6 others unaffected) |",
 f"| Two approved p1 pictures predate the 3D chest, so they fail on the resting place (pendant 0.7 cm, collar 0.4 cm) even with the ends right. The user decides which resting place is the reference | R{n} | Open |"]
open("FINDINGS.md", "w", encoding="utf-8", newline="").write(nl.join(L))
