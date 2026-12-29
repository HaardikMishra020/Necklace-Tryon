"""Makes a drawn case the reference that later code is compared with.

    python tests/approve.py propose FOLDER case,case    keeps these pictures as references that still wait for the user
    python tests/approve.py yes case,case               the user has looked at them and said yes

Only run "yes" after the user has seen the pictures and agreed: otherwise a test could be passed by changing its answer.
"""
import json, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; APPROVED, FILE = ROOT / "tryon-data/tests/approved", ROOT / "tests/expected.json"
expected = json.loads(FILE.read_text()) if FILE.exists() else {}
if len(sys.argv) == 4 and sys.argv[1] == "propose":
    for n in sys.argv[3].split(","):
        new = Path(sys.argv[2]) / n
        if (APPROVED / n).exists():                      # the earlier reference is kept, not lost
            shutil.move(APPROVED / n, APPROVED.parent / "older-references" / f"{time.strftime('%Y%m%d-%H%M%S')}-{n}")
        (APPROVED / n).mkdir(parents=True)
        for f in ("full.png", "seen.png"): shutil.copy(new / f, APPROVED / n / f)
        expected[n] = {**json.loads((new / "positions.json").read_text()), "approved": ""}
elif len(sys.argv) == 3 and sys.argv[1] == "yes":
    for n in sys.argv[2].split(","): expected[n]["approved"] = time.strftime("%Y-%m-%d")
else:
    sys.exit(__doc__)
FILE.write_text(json.dumps(expected, indent=1)); print({n: v["approved"] or "waiting" for n, v in expected.items()})
