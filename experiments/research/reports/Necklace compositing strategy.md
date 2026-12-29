# Necklace compositing strategy

29 Dec 2026. Goal: exact product detail, ends that finish where asked, and a result that does not look pasted.

## Short answer

**Let code place the real photo, let Klein add only light and shadow, then put the real detail back.**

1. Cut the necklace out cleanly.
2. Bend it to the neck, and run each end behind the neck or hair.
3. Add it as separate layers: skin, shadow, necklace, neck edge, hair.
4. Run Klein once on that composite, for light and shadow only.
5. Keep Klein's shadow and overall tone, and restore the fine detail from the real photo.
6. Put the original hair and untouched photo back on top.

Steps 1-3 and 5 were tried here on one woman with the wide necklace. **Step 4 has not been run on the new
composite yet**, so the full chain is unproven.

## Why the old composite looked pasted

Most of it came from the paste, not from the AI.

| Fault | Cause | Fix |
|---|---|---|
| Right end cut off flat on bare skin | A hand-drawn "hidden area" sliced it straight across | Remove it; carry the curve on until the neck edge or hair hides it |
| Dark, jagged outline | Product background left in the cut-out | Trim the edge slightly and spread the gold's own colour outwards |
| Dark patches between pieces | Same background showing through the gaps | Cut the gaps out so skin and shadow show |
| Gold too orange and a little dark (corrected 29 Dec: not too harsh) | Studio lighting on the product, soft light in the portrait | Make it lighter and paler, keep the bright highlights, and follow the light on the skin |
| Floating | Weak shadow with no direction | Tight contact shadow plus a cast shadow on the side away from the light |
| Side pieces look flat | Pieces keep full width as they turn away | Narrow them towards the ends |

**Klein does not repair these.** In R18-R20 it kept the cut-off end as it was. So the composite must be right
before the AI step.

## Strategies compared

Compare them in `composite/output/compositing-test/compare.jpg` and `compare-zoom.jpg`.

| Strategy | Detail | Ends | Looks worn | Verdict |
|---|---|---|---|---|
| 1. Simple paste (old) | Exact | Bad | No | Do not use |
| 2. Klein draws it alone (R11) | Changes the design | Good | **Best** | Use where the design survives, such as the pendant |
| 3. Paste, then Klein blend (R18) | Fine detail redrawn | Bad, copied from the paste | Better shadow | Not enough alone |
| 4. As 3, then restore detail | **Exact** | Bad, copied from the paste | As 3 | Works; needs a better paste first |
| 5. Better layered paste, no AI | Exact, softer contrast | **Good**; small leftovers at the right hair tip | Clearly better than 1, still a little flat | Best starting image |
| 6. As 5, with R18's shadow moved over | Exact | Bad | No: visible halo | **Failed** |
| **7. 5, then Klein, then restore detail** | Should be exact | Should be good | Should be best | **Recommended, not yet run** |

The "looks worn" ratings are my own judgement, on one image.

**What the numbers say**
- Klein's blend matched the original fine detail by only 0.68-0.71 (1.0 is identical) over three seeds.
- It moved the necklace by about half a pixel at most. That is why detail can be put back without ghosting.
- After restoring, the match is 0.999-1.000. This is expected, since the detail is copied from the same image.
- The new composite matches the product's detail at 0.989, with about 26% less contrast, partly on purpose.

**Lesson from strategy 6:** a shadow only fits the exact necklace position it was made for. Never reuse one.

## The pipeline in detail

**1. Cut-out.** Work at the product photo's full size. Remove background inside the gaps, trim about 3 px, and
replace edge colours with nearby gold. Check it on a skin-coloured background, not white. This is done once per
necklace, so fixing it by hand is worth it.

**2. Shape.** Bend chains along the target curve. Keep a pendant as one solid, upright piece. Narrow the side
pieces by about 30%.

**3. Ends.** Say in the settings how each end must finish:

| Setting | Meaning | How |
|---|---|---|
| `behind_neck` | Disappears round the side | Carry the curve past the neck edge; the neck covers it |
| `under_hair` | Goes under hair | Carry it under; original hair goes back on top |
| `visible_clasp` | The end should show | Stop at the exact point and keep the clasp whole |

Never fade an end out or slice it straight. Reject the image if an end stops on bare skin by mistake.

**4. Layers, bottom to top**

| Layer | Setting that worked in the test |
|---|---|
| Original skin | Unchanged |
| Shadow, multiplied onto skin | Contact: offset 3-4 px, blur 2. Cast: offset 9-11 px, blur 6. Wide: blur 24. Tinted warm, not grey |
| Necklace | Tone moved 35% towards the scene, then dimmed where the skin is dark. **This made the gold too dark** (brightness 39, against 46 when Klein draws it alone), so the next version should be lighter |
| Neck edge | Hides the end that goes behind |
| Original hair | On top, including thin strands |

Pixel values are for a 1332 px crop. The hair mask here used simple darkness rules. It will be weak on light or
wavy hair, so a proper hair-matting model is the next upgrade.

**5. Klein finishing pass.** Same setup as R18: reference 0 is the product, reference 1 is the new composite.

> `<ref_image_0>` is a gold necklace product photo. `<ref_image_1>` shows a person already wearing it.
> Only improve the light: add soft contact shadows on the skin under the necklace, falling to the lower right,
> and match the metal's brightness to the light on the skin.
> Keep the necklace in exactly the same position and size, with the same pieces and the same ends going behind
> the neck. Do not change the skin, hair, face, clothing or background.

Set the shadow direction for each portrait. Run 2-3 seeds.

**6. Restore detail.** Align Klein's result to the composite. Inside the necklace, take the broad light and colour
from Klein and the fine detail from the composite (split at a blur of about 8 px). Outside it, take only the
darkening on the skin, so Klein cannot change the skin tone. If alignment moves more than 2 px, reject the seed.

**7. Finish.** Put the original hair back, match the photo's softness and grain, then paste into the full portrait.

**8. Check:** ends, piece count, outline, shadow direction, and no change away from the necklace.

## What research supports this

- [DreamLight](https://arxiv.org/html/2506.14549v1) restores detail the same way, keeping fine detail from the
  original and broad light from the AI result. On faces, similarity rose from 19.3 to 25.5 dB. Not tested on metal.
- [Intrinsic Harmonization](https://yaksoy.github.io/intrinsicCompositing) separates an object's own colour from
  the light on it, so each can be fixed alone.
- [Paste2Place](https://arxiv.org/abs/2611.09387) goes from a pasted object straight to a lit and shadowed one.
  It redraws the object, is built on a non-commercial model, and I found no code.
- [iPAD](https://arxiv.org/abs/2612.03423) generates shadows well, but warns that reflective objects can mislead it.
- [libcom](https://github.com/bcmi/libcom) has a "keeplight" option meant to add only shadow and reflection. It is a
  backup for step 5. Its code is Apache-2.0, but check the model licences.
- [Virtual Ring Try-On](https://arxiv.org/abs/2606.28792) reuses the real ring pixels, but models no shadow or
  occlusion.

No source tests any of this on necklaces.

## Limits

- One front-facing photo of the necklace cannot show the sides of its pieces, so strong head turns will look flat.
- Restored detail also brings back the product photo's own highlights. If the light clashes, restore less.
- Settings were tuned on one image. The hair and neck areas were still marked by hand.
- The pendant was not tried in this test.

## Next step

Run step 5 on `composite/output/compositing-test/new-composite.png` with 3 seeds (about 8 minutes on Kaggle), then
steps 6-8. If it looks worn and keeps the design, repeat on p3, p4 and p5. If it still looks pasted, train a small
"pasted to natural" LoRA.
