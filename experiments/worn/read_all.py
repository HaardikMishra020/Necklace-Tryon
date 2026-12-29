"""Reads every worn photo with the app's own code and marks what it found on a gridded view, for tracing the real chain by eye."""
import json, sys
sys.path.insert(0, "tryon")
import cv2, numpy as np
from pathlib import Path
import read_person as rp
H = Path("experiments/worn")
for n in sys.argv[1:] or [f"w{i}" for i in range(1, 11)]:
    f = H / "photos" / f"{n}.jpg"
    try: d = rp.detect(f, H / "read" / n)
    except (SystemExit, Exception) as e: print(n, "REFUSED:", e, flush=True); continue
    print(n, f"px/cm {d['px_per_cm']}, ends {(d['hide_right'][0]-d['hide_left'][0])/d['px_per_cm']:.1f} cm apart {d['hide_how']}, head {d['head_yaw_deg']}, body {d['body_turn_deg']} ({d['body_turn_how']}) {d['notes']}", flush=True)
