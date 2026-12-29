import sys, json, runpy, cv2, numpy as np
from pathlib import Path
g = runpy.run_path("tests/run.py", run_name="x"); [f.__globals__.update(cv2=cv2, np=np) for f in (g["compare"], g["compare_pictures"], g["side_by_side"])]
E = json.load(open("tests/expected.json")); C = Path(sys.argv[1]); rd = lambda p, m=1: cv2.imread(str(p), m)
for v in sys.argv[2:]:
    print("==", v)
    for n, was in E.items():
        d = C / v / n
        if not (d / "full.png").exists(): continue
        new = json.load(open(d / "positions.json")); ref = g["BOX"] / "approved" / n; a, m, b, k = rd(d / "full.png"), rd(d / "seen.png", 0), rd(ref / "full.png"), rd(ref / "seen.png", 0)
        off = {**g["compare"](new, was), **g["compare_pictures"](a, m, b, k, was["px_per_cm"])}; bad = [f"{q} {x:.1f}" for q, x in off.items() if x > g["LIMITS"][q]]
        print("FAIL" if bad else "pass", n, bad or {q: round(x, 2) for q, x in off.items()}, flush=True)
        if bad: g["side_by_side"](a, b, was, new, n, Path(f"experiments/pendants/{v}-{n}.jpg"))
