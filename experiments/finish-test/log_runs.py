"""Log the cut-out, light and shadow tests of 2026-12-29, and earlier code-only tests, in the trials app. Runs once."""
import sys, uuid, shutil
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, "trials-app")
import server
E, C, O = Path("experiments/finish-test"), Path("experiments/cutout-test"), Path("experiments/composite/output")
T1, T2, T3, T4, T0 = ("Cut-out: ready-made models against ours", "Light and shadow: ready-made models against ours", "PCT-Net light: how much of its colour to keep",
                      "In the app: new light, old against new cut-outs", "Code-only trials, logged later")
have = server.all_records()
assert not {T0, T1, T2, T3, T4} & {r.get("test") for r in have["runs"]}, "already logged"
plan = []
def run(test, model, case, picture, tested, outcome, verdict, tags, notes, where="Other", **more):
    assert Path(picture).is_file(), picture
    plan.append((picture, {"case_id": case, "prompt_id": "", "date": "2026-12-29", "model": model, "where": where, "seed": "", "resolution": "original", "steps": "", "time_sec": "",
        "rewritten": "", "keep": "", "next": "", "s_product": "", "s_face": "", "s_body": "", "s_real": "", "test": test, "tested": tested, "outcome": outcome,
        "verdict": verdict, "tags": tags, "notes": notes, **more}))
mine = " Verdict is Claude's, not yet judged by the user."

# 1. cut-outs: one sheet per model
for folder, model, verdict, text, name in (
    ("ours", "Composite (real photo)", "Partly", "72% average overlap with the exact outlines. Good on calm backgrounds, loses every second bead of the thin chain, and fails on busy ones (half the beads lost on wood, picks up the marble)", "Our own cut-out (code)"),
    ("kaggle/lite", "BiRefNet", "Partly", "80% average overlap. Good on calm backgrounds, but keeps background round the thin chain and does badly on it on marble. Too big for the laptop", "BiRefNet lite"),
    ("kaggle/hr-matting", "BiRefNet", "Did not work", "86% average overlap and the best outline, but makes solid gold partly see-through: 39% of the inside of the real pendant, 12% of the gold collar", "BiRefNet HR matting"),
    ("kaggle/hr", "BiRefNet", "Worked", "96% average overlap, the best of the four, and the only one that handles the thin chain on marble (93%). Gold stays solid. Left: dark shadow bits beside the real pendant's chain and balls", "BiRefNet HR (solid)")):
    tiles = []
    for p in sorted((C / "kaggle/hr").glob("*.png")):
        im = cv2.imread(str(next((C / "inputs").glob(p.stem + ".*")))); a = cv2.imread(str(C / folder / p.name), 0)
        a = cv2.resize(a, im.shape[1::-1])[..., None] / 255.; im = im * a + np.array([200, 60, 200]) * (1 - a)
        s = 480 / max(im.shape[:2]); im = cv2.resize(im.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t = np.full((480, 480, 3), (200, 60, 200), np.uint8); t[:im.shape[0], :im.shape[1]] = im; tiles.append(t)
    sheet = E / f"log-cutout-{Path(folder).name}.jpg"; cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))
    run(T1, model, "", sheet, f"{name} on the same 10 necklace photos, shown on pink", text, verdict, "cutout," + ("own-code" if folder == "ours" else "birefnet,kaggle"),
        "Overlap measured on the drawn necklaces only (experiments/cutout-test/score.py, solid.py).", "Other")

NAMES = {"collar": ("p1", "collar", 3), "pendant-wood": ("p2", "pendant", 8), "pearls-white": ("p2", "pearls", "new:pearls"), "collar-silver-white": ("p3", "silver", "new:silver"),
         "silver-blue-pendant": ("p4", "blue-pendant", 18), "black-beads-cream": ("p4", "black-beads", "new:beads")}
def each(test, model, where_is, tested, says, tags, notes):
    for n, (verdict, text) in says.items():
        who, tag, case = NAMES[n]; run(test, model, case, where_is(n), tested, text, verdict, f"{tags},{who},{tag}", notes)
hr = "BiRefNet HR cut-out, fully automatic placement."
# 2. light and shadow
each(T2, "Composite (real photo)", lambda n: E / "a" / n / "result.png", "Our own lighting and shadow", {
    "collar": ("Partly", "Yellow gold kept and pieces readable, but a little flat and a touch lighter than the product photo (+2)"),
    "pendant-wood": ("Partly", "Design kept, but darker and duller than the product photo (-6)"),
    "pearls-white": ("Did not work", "Pearls become flat grey discs, darker than the product photo (-10), and one looks broken"),
    "collar-silver-white": ("Partly", "Right brightness, but a cold bluish grey against warm skin"),
    "silver-blue-pendant": ("Did not work", "Blue stone far too light (+15) and one chain bead turns black"),
    "black-beads-cream": ("Worked", "Beads stay black and glossy, gold beads good; brightness right")},
    "composite,lighting,own-code", hr + " Numbers are lightness against the product photo (0-100)." + mine)
user = " The user found this look the most real at first sight, but the colour too far from the product."
for n, verdict, text, note in (
    ("collar", "Partly", "Keeps detail better than ours and sits well with the skin, but yellow gold turns rosy", user),
    ("pendant-wood", "Partly", "Detail good and lively, but the gold turns more orange than the product", user),
    ("pearls-white", "Did not work", "White pearls turn pink and dark (lightness 59, product 71)", " The user found the pearls washed out."),
    ("collar-silver-white", "Did not work", "Silver turns bronze", mine),
    ("silver-blue-pendant", "Did not work", "Silver frame turns brown and the stone darkens; the black bead is from our placement", mine),
    ("black-beads-cream", "Partly", "Black beads turn brown, gold beads turn skin-coloured; shapes kept", mine)):
    who, tag, case = NAMES[n]
    run(T2, "PCT-Net", case, E / "kaggle" / n / "light.png", "PCT-Net light matching as it comes, no shadow", text, verdict, f"composite,lighting,pct-net,kaggle,{who},{tag}", hr + note)
run(T2, "GPSDiffusion", 3, E / "kaggle/collar/shadow-1.png", "GPSDiffusion shadow in half precision, 3 seeds on 3 necklaces", "No shadow at all: every try only turned the whole photo the same even grey. Not a fair test, probably our half-precision change", "Did not work",
    "composite,shadow,gpsdiffusion,kaggle,p1,collar", "All 9 pictures look alike (experiments/finish-test/raw-look.jpg).", next="Run again in full precision with experiments/finish-test/kaggle_finish_cell.py", seed="1")
# 3. colour rule
for n, verdict, text in (("collar", "Worked", "Gold is yellow again, average colour within about 1 of the product photo, detail kept"), ("pendant-wood", "Worked", "Gold and red as in the product photo, detail kept"),
                         ("pearls-white", "Partly", "The pink is gone, but the pearls are still too dark and look washed out")):
    who, tag, case = NAMES[n]
    run(T3, "PCT-Net", case, E / "b" / f"{n}-own-colour.png", "PCT-Net's light and dark only, all of the piece's own colour", text, verdict, f"composite,lighting,pct-net,colour,{who},{tag}",
        hr + " The user preferred this over PCT-Net as it comes, for its accurate colour, then chose to keep 25% of the warmth.")
run(T3, "PCT-Net", NAMES["black-beads-cream"][2], E / "new/black-beads-cream.png", "25% warmth, piece may be lightened but never darkened", "Black beads come out slightly grey, so brightness has to be matched in both directions", "Partly",
    "composite,lighting,pct-net,colour,p4,black-beads", hr + mine)
# 4. in the app
light = "25% of PCT-Net's warmth, brightness matched to the product."
each(T4, "PCT-Net", lambda n: E / "cut-old" / n / "result.png", "New light with our old cut-out", {
    "collar": ("Worked", "Clean gold and detail"), "pendant-wood": ("Worked", "Clean edges and small balls; better here than the new cut-out"),
    "pearls-white": ("Partly", "Round white pearls, but white background bits left between them"), "collar-silver-white": ("Partly", "Neutral silver, but light background spots between the parts"),
    "silver-blue-pendant": ("Did not work", "Every second bead of the chain is missing"), "black-beads-cream": ("Worked", "Black and gold kept, round and glossy")},
    "composite,lighting,pct-net,cutout,own-code", light + mine)
each(T4, "PCT-Net", lambda n: E / "app" / n / "result.png", "New light with the BiRefNet HR cut-out (what the app uses now)", {
    "collar": ("Worked", "Gold as in the product photo, detail kept; about the same as with the old cut-out"), "pendant-wood": ("Partly", "Colour and detail good, but dark bits beside the chain and under the small balls"),
    "pearls-white": ("Worked", "Round white pearls with clean gaps"), "collar-silver-white": ("Partly", "Neutral silver with clean gaps; hair still looks see-through over the end"),
    "silver-blue-pendant": ("Partly", "All beads back, no black bead, right blue; the tiny chain still looks rough and dull"), "black-beads-cream": ("Worked", "Black and gold kept, round and glossy; same as with the old cut-out")},
    "composite,lighting,pct-net,cutout,birefnet,in-app", light + " The user approved this look and asked for all six new cut-outs in the app. Verdict per picture is Claude's.")
# 5. earlier trials that were only in FINDINGS.md
late = " Made earlier, logged on 2026-12-29."
CM = "Composite (real photo)"
run(T0, CM, 3, O / "compositing-test/new-composite.png", "Layered composite in code: open gaps, ends behind neck and hair, shadow with a direction", "Clearly better than the old composite; small leftovers at the right hair tip, gold too dark and flat", "Partly", "composite,own-code,p1,collar", "Used for R97-R99." + late + mine)
run(T0, CM, 3, O / "compositing-test/failed-borrowed-shadow.png", "Klein's shadow reused on a slightly different necklace position", "Leaves a halo round the necklace", "Did not work", "composite,shadow,own-code,p1,collar", late.strip() + mine)
run(T0, CM, 3, O / "depth/p1/wide.png", "Flat product photo given depth, each piece turned by its angle on the neck, no new light", "Side pieces get narrower as they should, but beads still look like flat circles", "Partly", "composite,depth,own-code,p1,collar", "The user judged the beads flat; relighting followed in R115 and R116." + late)
run(T0, CM, 6, O / "paste-back-pendant-standin/result.png", "Paste-back of a thin chain with pendant, on a stand-in made from the R9 composite", "Chain and pendant stay whole and a 1 px offset is corrected. Easier than a real Klein result", "Worked", "composite,paste-back,pendant", late.strip() + mine, date="2026-12-26")
run(T0, CM, "", O / "general/all-40-pairs.jpg", "Fully automatic preparation and placement: 5 people x 8 necklace photos", "40 of 40 placed with nothing marked by hand; 4 of the 8 necklace photos were drawn or recoloured by us", "Worked", "composite,general,automatic,own-code", "Older lighting and cut-outs." + late + mine)

NEW = {"new:pearls": ("p2 (black top, head turned) with pearls (drawn test necklace)", "Smooth white beads, turned head", "4e0f8ffa5d55.jpg", "09742bab1a43.jpg"),
       "new:silver": ("p3 (white background, straight hair) with silver collar (recoloured gold collar)", "Silver, hair over the ends", "834a82624692.jpg", "483db88e7bb0.jpg"),
       "new:beads": ("p4 (brown background, wavy hair) with black and gold beads (drawn test necklace)", "Black beads, two materials", "bf88cb5d140c.jpg", "41a8eef0daab.jpg")}
print(len(plan), "runs ready")
if "write" in sys.argv:
    ids = {k: server.save("cases", dict(name=a, product_type="Necklace", hard=b, person=c, product=d)) for k, (a, b, c, d) in NEW.items()}
    for picture, r in plan:
        name = uuid.uuid4().hex[:12] + Path(picture).suffix; shutil.copyfile(picture, server.IMAGES / name)
        r["output"], r["case_id"] = name, ids.get(r["case_id"], r["case_id"]); print("R%d" % server.save("runs", r), r["test"][:34], "|", picture)
