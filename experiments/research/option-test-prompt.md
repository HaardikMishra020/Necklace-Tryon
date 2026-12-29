# Task: test two ways of turning necklace measurements into a correctly placed necklace

Work in this project folder. Read `FINDINGS.md`, `composite/README.md` and `next-try/stage1/make_crops.py`
first. Build and run the test below, then report which option is better and why.

## The problem

We have a flat product photo of a necklace, a portrait, and the necklace's measurements in JSON.
Image models do not reliably turn numbers such as "38 cm" into the right size and drape. So something
between the JSON and the image model must turn the numbers into a position. We are testing two ways.
This is 2D only: no body mesh and no 3D necklace model.

## The two options

**Option 1: calculate, bend the photo, AI finishes**

JSON → code calculates the curve → the real product photo is bent along it → Klein adds light and shadow
→ paste back into the full portrait.

- Expected strength: size, drape and design come from code and the real photo.
- Known risk: it can look pasted on. Earlier blends (R18-R20) looked less real than Klein drawing alone.

**Option 3: a language model plans the box, AI draws**

JSON → a language model works out a box → Klein draws the necklace inside that box → paste back.

- Expected strength: realism. Klein already draws the pendant well with a box.
- Known risk: a box sets size and position, not the curve, and Klein can change the design.

**Baseline (already done, do not run again):** one fixed box per necklace, no measurements used.

| Runs | Person and necklace |
|---|---|
| R41-R42, R45-R46, R49-R50, R53-R54 | pendant on p2, p3, p4, p5 (seeds 1, 2) |
| R43-R44, R47-R48, R51-R52 | wide necklace on p3, p4, p5 (seeds 1, 2) |
| R55-R56 | wide necklace on p2, box moved by hand (seeds 1, 2) |

An option is only useful if it beats this baseline on something that matters.

## Inputs

**People:** `next-try/stage1/p2..p5-full.jpg` and `-crop.jpg`. p3, p4 and p5 are the main set. p2 has a
turned head and is the hard case. Use the existing crops.

**Scale:** each crop side is 3.46 x the eye distance. With an assumed 6.36 cm between the pupils, a crop is
about 22 cm wide, so `px_per_cm = crop side / 22`. State this assumption in the report. It is weaker on
p2 (turned head) and ignores that the neck sits further from the camera than the eyes.

**Necklace photos:** use the files and traced curves (`necklaceCurve`, `pendant`) saved in
`data/trials.db`, kind `composites`: id 3 for the pendant (`data/images/edafcd69580f.jpg`), id 1 for the
wide necklace (`data/images/6260b98bfb9b.jpg`).

**Measurements:** the values below are PLACEHOLDERS, chosen to fit the photo's proportions and the crop.
Ask me once for the real ones. If I don't have them, continue with these and say so in the report.

```json
{
  "pendant": {
    "type": "flexible chain with pendant",
    "worn_length_cm": 38,
    "photo_loop_length_cm": 38,
    "chain_width_mm": 4,
    "chain_weight_g": 12,
    "stiffness_0_to_1": 0.05,
    "pendant_height_cm": 3.8,
    "pendant_width_cm": 3.8,
    "pendant_weight_g": 10
  },
  "wide": {
    "type": "wide collar",
    "worn_width_cm": 12,
    "stiffness_0_to_1": 0.9
  }
}
```

- `worn_length_cm` is the closed loop as worn and does not include the pendant's height.
- `photo_loop_length_cm` sets the photo's scale and never changes. Only `worn_length_cm` changes in Test C.

**Person facts:** make one JSON per person, in crop pixels, and give the SAME file to both options:
`px_per_cm`, the collarbone notch, the left and right points where a necklace should disappear behind the
neck or hair, neck width, and head turn (front or turned). Mark points by eye if needed, draw them on the
crop, and show me before using them.

## What to build

Put new code in `composite/option_test/` and results in `composite/output/option-test/`. Do not change the
existing scripts, `settings.json` or old outputs.

### Shared step
Load the necklace JSON and the person JSON, check units, and stop on missing or impossible values.

### Option 1
1. **Curve for the pendant chain.** Visible length = worn length minus the part behind the neck. Start with
   17 cm behind the neck as an assumption, use one value for everyone, and don't tune it per image. Hang
   that length between the two side points, with the chain and pendant weights. Use a simple fixed-length
   chain solver in NumPy, or Pymunk in the project's own environment. The lengths must not stretch by more
   than 1%.
2. **Curve for the wide necklace.** Do not treat it as a loose chain. Take its own curve from the photo,
   scale it to `worn_width_cm`, and bend it only slightly to meet the side points.
3. **Bend the photo.** Reuse `place_necklace.py` with a separate settings file per case. Replace the
   hand-traced `neck_curve` with the calculated one. For the pendant use `pixel_scale`, so its size stays
   true and spare chain goes behind the neck, and hang the pendant upright as one solid piece.
4. **Save this as output 1a** (no AI).
5. **Blend with Klein.** Reference 0 is the product crop, reference 1 is the 1a crop. Start from saved
   prompt 6, and match the design words to the necklace. Then use `paste_back.py` against the ORIGINAL bare
   crop, so its mask covers the whole necklace. **Save this as output 1b.**

### Option 3
1. Give a language model only the necklace JSON, the person JSON and the crop size. Ask it to reply with
   JSON only: `tgt_bbox` as `[top, left, bottom, right]`, whole numbers 0-1000 of the crop, covering the
   whole visible necklace including the pendant, plus one short reason.
2. **Keep it independent.** Use a fresh session or subagent that has not seen Option 1's curve, the
   baseline boxes or this file. Do not correct its answer. Record the model name and the exact prompt.
3. Ask three separate times per case. Use the first valid reply for the images. Use the other two only to
   measure how consistent it is. If a reply is invalid, ask again and record it.
4. Generate with the baseline prompts, changing ONLY `tgt_bbox`: saved prompt 13 for the pendant, and saved
   prompt 12 for the wide necklace. Then use `paste_back.py`. **Save this as output 3.**

### Settings for every Klein run
FLUX.3 Image Klein distilled INT8, 1024x1024, 16 steps, same seeds for both options. No retries and no
picking the best seed: every result counts.

## Test cases

| Test | Question | Cases | Klein images |
|---|---|---|---|
| **A. Numbers only (no GPU)** | Are the curve and boxes sensible before spending GPU time? | Every case below | 0 |
| **B. Main comparison** | Which option is better on front-facing people? | p3, p4, p5 x 2 necklaces x 2 options x seeds 1, 2 | 24 |
| **C. Does the JSON matter?** | If only the length changes, does the necklace move by the right amount? | p3, pendant, `worn_length_cm` 34 and 41 x 2 options x seeds 1, 2 (38 comes from B) | 8 |
| **D. Hard case** | What breaks on a turned head? | p2 x 2 necklaces x 2 options x seed 1 | 4 |

Total: 36 images, about 90 minutes at 145 s each on a Kaggle T4.

**Extra checks in Test A:**
- A longer chain must hang lower. A heavier pendant must make the shape more like a V.
- Doubling the chain and pendant weights together should leave a fully flexible chain's curve unchanged.
- Convert Option 1's calculated outline to a box and compare it with Option 3's box: difference in width
  and in lowest point, in cm.
- If any planned necklace comes within 1 cm of the crop edge, tell me and propose a larger crop for that
  whole test. Never cut the necklace off or change the numbers to make it fit.

**Stop after Test A.** Show me one sheet per necklace with the marked points, the curve, both boxes and the
1a composites. Wait for my OK before any Klein run.

## Running Klein

Do not control Kaggle yourself. Give me one zip of inputs and notebook cells to paste, following
`kaggle/build_notebook.py`. The cells must save each image as soon as it finishes, skip finished images if
re-run, and zip the results with a file listing prompt, seed, box and time for each. I will send the zip back.

Name files `{test}_{person}_{necklace}_{length}_{option}_seed{n}.png`.

## How to compare

### 1. Measured by script, on the pasted result

Use the necklace mask and convert to cm. Check every mask by eye, fix bad ones, and say which were fixed.

| Measure | How |
|---|---|
| **Width error** | Widest visible necklace width minus the expected width |
| **Lowest-point error** | Lowest necklace pixel minus the expected lowest point |
| **Curve error** | Average distance between the necklace's centreline and the calculated curve |
| **End gaps** | Distance from each necklace end to its marked side point |
| **Response to length (Test C)** | Movement of the lowest point from 34 to 41 cm, divided by the calculated movement. 1.0 is perfect, 0 means the JSON was ignored |
| **Seed spread** | Difference in width and lowest point between seeds 1 and 2 |

Get "expected" from the JSON and the calculated curve. **This favours Option 1, because it draws that same
curve.** So report these as "did it follow the calculation", not "is it physically right". Only a real worn
photo can show the second. If I supply one, compare the calculated curve with it first.

### 2. Checked by eye

Count and score at full size, next to the product photo:

- **Design:** pendant: 7 hanging balls, red stones, clear seated figure. Wide: 11 hanging clusters in the
  middle section only, and the right order of pieces. Note anything added, missing or merged.
- **Ends:** both go behind the neck or hair. Fail if one stops on bare skin or runs onto the shoulder.
- **Paste:** no seam, missing chain pieces or changed skin, hair or clothing.

### 3. Judged by me, without knowing which is which

Make one HTML page or image sheet per person and necklace with 1b, 3 and the baseline in random order,
labelled X, Y and Z. Use seed 1 from Test B, then seed 2. Keep the answer key in a separate file and don't
reveal it until I have answered. For each image I give 1-5 for:

- **Realism:** does it look worn, or pasted on? (contact shadow, light direction, edges, metal shine)
- **Design match:** is it the same necklace?
- **Fit:** do the size and hang look right?

Then I pick the one I would show a customer. Show 1a separately afterwards, to see what the Klein step added.

### 4. Practical cost

For each option, record hand work per new person and per new necklace, time per image, and failures.

## How to decide

Judge the pendant and the wide necklace separately. They may need different options.

An option **passes** for a necklace if, in Test B:
- at least 5 of 6 images have both ends right and no paste fault
- average width and lowest-point errors are each under 1 cm
- the design is right in at least 5 of 6 images
- my average realism score is at least 3.5

It must also score 0.7-1.3 on response to length in Test C (pendant only).

- **Both pass:** choose the one I picked more often. If tied, choose the one with less hand work.
- **Only one passes:** choose it, unless the baseline does as well with less work.
- **Neither passes:** name the first thing that failed for each, and suggest one next test.
- If 1a has the right size and design but 1b looks fake, or Klein moved the necklace, say the blend step is
  the problem, not the calculation.
- If Option 3's box was right but the image was wrong, blame Klein. If the box was wrong, blame the planner.

This is a small test (3 front-facing people, 2 necklaces, 2 seeds). Call the result a direction, not proof.

## What to deliver

1. The Test A sheets (then wait for my OK).
2. The Kaggle inputs and cells.
3. The blind comparison sheets, then the answer key once I have scored.
4. `reports/Option 1 and 3 comparison.md`: result first, then one table with rows for 1a, 1b, 3 and the
   baseline, side-by-side images, what failed and why, assumptions made, and the recommended next step.
5. New runs logged in the app like earlier runs, including `test`, `tested`, `outcome`, `verdict` and
   `tags`. Copy the `data` folder first.
6. `FINDINGS.md` updated, with run numbers and a confidence level.

Report failures plainly. If something was not run or not checked, say so.
