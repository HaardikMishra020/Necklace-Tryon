"""Prepare the app's six necklaces again from the BiRefNet_HR cut-outs, through the app's own prepare()."""
import json, sys
sys.path.insert(0, "tryon")
from make_inputs import CASES, E
import pipeline
OLD = pipeline.DATA / "necklaces-old-cutouts-2026-12-29"
for n in CASES:
    d = pipeline.prepare(E / "prepared" / n / "cutout.png", n)
    o, w = (json.loads((f / n / "necklace.json").read_text()) for f in (OLD, pipeline.NECKLACES))
    print(f"{n:20s} {d['seconds']} s {d['warnings']} | " + ", ".join(f"{k}: {o[k]} -> {w[k]}" for k in ("kind", "material", "closed_loop") if o[k] != w[k]) + f" | band {o['band_px']:.0f} -> {w['band_px']:.0f}, pendant {o['pendant']} -> {w['pendant']}", flush=True)
