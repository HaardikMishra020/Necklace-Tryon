# Real necklace placement

Bends the actual product photo onto a portrait. No AI redraws the necklace.

Run from this folder:

    .venv\Scripts\python place_necklace.py

- `inputs/`  portrait, necklace photo, guide image (R3)
- `output/`  full portrait, close-up, comparison with R3
- `work/`    necklace cut-out mask and previews (safe to delete)
- `settings.json`  crop area, the two traced curves, shadow, colour, hidden areas

The curves were traced by hand for this portrait and necklace. A new photo needs a new
`neck_box`, `neck_curve` and `hidden_areas`; a new necklace needs a new `necklace_curve`.
The cut-out assumes gold jewellery on a plain grey background.

If the libraries are missing: `python -m venv .venv`, then
`.venv\Scripts\python -m pip install -r requirements.txt`
