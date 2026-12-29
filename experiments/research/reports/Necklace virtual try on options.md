# Necklace virtual try-on: options and first experiments

26 December 2026. Desk research only: nothing was built or run.

**How to read the evidence**

- **Checked**: opened a second time to confirm the claim.
- **Claimed**: the authors or vendor say so about their own work.
- **Extract**: seen only in a search result, because the page would not open.
- **Our estimate**: arithmetic or judgement made for this report, not from a source.

Links without a label were read once. Licence notes are a reading of the published text, not legal advice. Full notes are in `research_notes/Necklace virtual try on options/`.

## Summary

1. **Calculate size; don't ask the model for it.** A ruler taken from the face plus the necklace's real cm should give about 5-8% error (our estimate, untested). A model trained on 23,662 jewellery examples and told the real size still misses by about 18%.
2. **A box cannot carry a curve.** FLUX.3 Klein documents boxes and reference images only. A curve can go in only as an image, or perhaps as several boxes along the path. No published test of either on a necklace was found.
3. **No method found has been shown to keep exact piece counts on jewellery.** The best-supported route keeps the real product pixels for the design and uses the model for light and shadow. Your R18-R20 show the weak point: the blend still looked less real than Klein drawing alone.
4. **Several paste-back faults can be fixed without a new model.** Put necklace, shadow and hair on separate layers, and check for chain ends that stop on bare skin.
5. **No automatic score is validated for necklaces.** Script the size, position and unwanted-change checks. Count by hand and judge realism with blind human choices.

**Recommended direction:** keep Klein and the crop, generate, paste method. Test it on varied people first, then add calculated size, then a curve guide. Train something only if those fall short.

**Needed first:** real measurements for both necklaces. No tool can recover them from a flat photo without a known size in it.

---

## 1. Physical scale

### Approaches

| Approach | Used by | Evidence | Effort and compute | Commercial use |
|---|---|---|---|---|
| Face ruler (pupil distance, face width, iris) | Eyewear tools; [Fittingbox](https://fittingbox.com/en/glasses-virtual-try-on/advanced-website/size-guarantee) detects the iris and accepts a known pupil distance | 3-6% natural variation between people | Low, CPU | [MediaPipe](https://github.com/google-ai-edge/mediapipe) is Apache 2.0: yes |
| Ask the retailer for dimensions | [Tangiblee](https://www.tangiblee.com/help-center/product-imagery-requirements-for-jewelry-and-watches) (checked): necklace circumference; pendant height and width. [GemFind](https://gemfind.com/virtual-try-on-image-size-reference/): earring and pendant height in mm | Neither publishes a size error | Low | n/a |
| Tell the image model the size | [JewelTry](https://arxiv.org/abs/2609.16626), Sept 2026 (checked) | About 18% typical error, against 30% for the untrained model | Very high: 8 H200 GPUs | No code or weights found |
| Metric depth model | Research | [16-28% average depth error](https://arxiv.org/html/2507.02546) on general scenes; no portrait test found | Medium; should fit 15 GB | Varies, see below |

JewelTry's authors say it ["does not guarantee precise absolute scale control"](https://arxiv.org/html/2609.16626). Their scores appear to pool all jewellery types, and their necklace "size" is pendant height only.

### Which face measurement

| Ruler | Natural variation (1 SD) | Error from 1 px, on a 200 px wide face (our estimate) |
|---|---|---|
| Pupil distance | 5-6% | 1.1% |
| Face width | 4-6% | about 0.5% |
| Iris | 3-4.5% | 5.7% |
| Shoulder width | about 5% | Small, but clothing and pose distort it |

- Variation figures are mainly from the US Army's [ANSUR II survey](https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf).
- **Use Indian averages for Indian wearers.** Women's face width in a [Haryana study](https://www.slideshare.net/ijsrneteditorial/the-study-of-facial-index-among-haryanvi-adults) was 12.35 cm, 7.7% below the US figure. Women's pupil distance in a [South Indian-origin sample](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3482776/fullTextXML) was 6.36 cm, 3% above it. These are small samples.
- **Avoid the iris when the face is under about 300 px wide.** In good conditions it works: a [2023 study](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10447546/fullTextXML) had 2.9% horizontal error on high-resolution, front-facing photos.

### The formula (our estimate)

```
necklace_px = necklace_cm × (ruler_px / ruler_cm) × d / (d + z)
```

`d` is camera distance. `z` is how far the necklace sits behind the eyes, assumed here to be 5 cm; no source gave a measured value.

*Example:* pupils 150 px apart, a 14 cm wide necklace, camera at 150 cm: 14 × 150 / 6.36 × 150 / 155 ≈ **320 px**.

| Camera distance | Necklace looks smaller by |
|---|---|
| 45 cm (selfie) | 10% |
| 1 m | 5% |
| 2.5 m | 2% |

- **Head turn:** pupil distance shrinks 3% at 15° and 13% at 30°. Divide by the cosine of the turn.
- **The body can turn separately from the head,** so a necklace on turned shoulders needs its own correction.
- **Wide collars:** measure width *as worn*. A flexible collar laid flat is wider than it looks on a neck, so its flat width would probably oversize it.

### Licences

- **Commercial use allowed:** [Depth Anything 3 Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE) (Apache 2.0).
- **Not allowed:** [MoGe-2/3 weights](https://github.com/microsoft/MoGe), [UniDepth](https://github.com/lpiccinelli-eth/UniDepth), [Depth Pro's Hugging Face weights](https://huggingface.co/apple/DepthPro/raw/main/LICENSE).
- A depth model is useful only for the neck-to-eye depth *ratio*, not for absolute size.

**Not found:** scaling documentation for CaratLane, Tanishq, mirrAR, Kivisense or Warby Parker. The Perfect Corp necklace documentation timed out on every attempt.

---

## 2. Drape and path on the neck

### Approaches

| Approach | Used by | Evidence | Effort and compute | Commercial use |
|---|---|---|---|---|
| Anchor to a neck point or shoulders, then scale a ready-shaped model | Most AR tools and small repositories | No published placement accuracy found | Low, CPU | Depends on tool |
| Fixed back, simulated front chain | [Snap Lens Studio](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on) (checked) | Documented, no accuracy figure | Needs a 3D model | Snap terms |
| Body mesh from one photo, then a string or band on it | No published necklace example found | Neck and collarbone accuracy unknown | Medium | [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body): custom licence with no non-commercial clause |
| Model draws first, photo follows its path | Your R21 | One image | Already built | Klein terms |
| Learned wearing mask | ["Shining Yourself"](https://arxiv.org/abs/2503.16065), Mar 2025 (checked) | Claimed; its authors call necklaces the hardest type | High | No code found |

**Snap's method is the best template.** Pick the two points where the necklace disappears behind the neck, hold the back fixed, and work out only the front.

**The two necklaces need different treatment (our judgement):**

- **Thin chain with heavy pendant:** a fixed-length string pulled down at the pendant. Two anchor points and a drop length are enough for front-facing portraits.
- **Wide collar:** a slightly bendable band that is tilted and wrapped. A chain simulation is the wrong model.

**3D tools**

- **SAM 3D Body:** one user [reports a 6.5 GB peak on Kaggle T4s](https://github.com/facebookresearch/sam-3d-body/pull/130) (checked). That code is an unmerged pull request. By default it estimates the camera with MoGe-2, whose weights are non-commercial, so a commercial build must supply its own camera values.
- **[Newton](https://github.com/newton-physics/newton)** (Apache 2.0) can simulate rods and cables. Try it only if the simple string fails.
- **[SMPL-X](https://smpl-x.is.tue.mpg.de/modellicense.html) and [NLF](https://github.com/isarandi/nlf)** are non-commercial.

### Giving the shape to the model

- **Shape matters.** "Shining Yourself" compared a box, a rotated box, a convex hull and the exact mask. Results improved at each step (checked). The comparison is visual only, with no numbers.
- **Klein's boxes are hints.** BFL says they ["guide placement and scale; they do not constrain pixels to a hard mask"](https://docs.bfl.ai/flux_3/flux3_image_bounding_boxes) (checked). No depth, edge, pose, sketch or mask input is documented for it.
- **Your box prompts already use the documented format,** so the missing curve is a limit of the method, not a mistake.
- **Untested idea: several boxes along the curve.** The format lets several rows each take a different region of the same reference (checked). Three to five overlapping sections could trace the curve, and might also hold the count. BFL warns that new elements in boxes of about 40 × 25 px often do not appear, so keep sections large.

| Alternative | Shape input | Commercial use | 15 GB GPU |
|---|---|---|---|
| [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) / [2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | 2509 documents depth, edge and keypoint maps; 2511 is its successor | Yes, Apache 2.0 | Compressed only, [9-13 GB files](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/main); tight |
| [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Community [depth](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora) and [sketch](https://huggingface.co/ostris/sketch_to_image_klein_4b) add-ons, example images only | Yes, Apache 2.0 | About 13 GB; tight |
| [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Painted marks and masks | No, research only | Not verified |
| [FLUX.1 Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | Mask | No, without a paid licence | Compressed only |

For marks drawn on the photo, [one benchmark](https://arxiv.org/pdf/2605.25568) scored untrained Qwen 2511 at 63/100 and FLUX.2 dev at 33. It tests *where* an edit lands, not what curve it follows. Klein was not included.

---

## 3. Exact product fidelity

### Why counts drift

- Miscounting is a known weakness. [T2ICountBench](https://arxiv.org/abs/2503.06884v2) reports that better prompts generally do not help, which matches your R4.
- [Another study](https://arxiv.org/abs/2510.11117) (checked) found more training data did not fix it either. Building the layout into the starting noise raised exact counts from 20% to 85%, on simple synthetic objects.
- By analogy, starting from an image that already has the right pieces should help. That fits R18-R20, but nobody has tested it on necklaces.
- No study was found on repeated parts *within* one object, or on models mirroring uneven designs.

### Approaches

| Approach | Evidence | Effort and compute | Verdict |
|---|---|---|---|
| **Composite, blend, then restore the photo's fine detail** | [DreamLight](https://arxiv.org/abs/2506.14549) (checked, claimed): this step raised face-crop similarity (PSNR) from 19.3 to 25.5. Not tested on gold | Low, CPU | **Try first** |
| **Edit LoRA: composite in, natural photo out** | [A Dec 2026 refiner](https://arxiv.org/abs/2612.10368) (checked, claimed) trained partly on lighting-mismatch pairs had the lowest object error of the methods tested. No code; 33 GB to run | Medium: 50-200 pairs | **Second, if the first falls short** |
| Per-product LoRA | [Google's furniture test](https://arxiv.org/html/2503.08729v1): 10% of images passed human review, 17% with synthetic views | Repeats for every product | Weak |
| Necklace LoRA across many products | JewelTry's plain LoRA improved placement and size but *lowered* similarity to the product | Very high: 23,662 examples | Not now |
| Ready-made insertion model | See below | Medium | Not suitable |
| Generic upscaler | Has no knowledge of the real piece, so it may invent detail | Low | Not on the necklace |

In the refiner paper's main test, AnyDoor, Insert Anything, FLUX.1 Kontext and Qwen 2511 all left the object *less* accurate than doing nothing (checked). A second test in the same paper was kinder to Insert Anything.

### Ready-made models

| Model | Jewellery evidence | 15 GB GPU | Commercial use |
|---|---|---|---|
| **FLUX.3 Klein** (current) | None published | Yes, you run it | Yes under US$5M revenue, with conditions |
| Qwen-Image-Edit-2511 | Tested; disturbs the person | Tight, compressed | Yes |
| FLUX.2 Klein 4B | None found | Tight | Yes |
| [OmniTry](https://github.com/Kunbyte-AI/OmniTry) | Tested; loses structure | No, needs 28 GB | No: base model is non-commercial |
| [Insert Anything](https://github.com/song-wensong/insert-anything) | Tested; keeps the object fairly well, integrates poorly | Yes, 10 GB mode | No: same base problem |
| JewelTry | Best published | Unknown | Not released |
| Hosted: [Nano Banana](https://aistudio.google.com/docs/pricing), [FLUX 3 Image](https://bfl.ai/pricing) | None found | n/a | Paid, about $0.03-0.13 per image |

An open licence on an add-on does not remove its base model's restrictions.

### FLUX.3 Klein licence and training (checked)

- **Licence:** [commercial use is allowed](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md) if you and your affiliates have under US$5M annualised revenue. You must filter or review outputs, and disclose AI generation where the law requires it.
- **Conflict to resolve:** BFL's [model page](https://bfl.ai/models/flux-3-image-klein) says running Klein in a product needs a commercial licence. Ask BFL before launch.
- **Training:** use Klein *Base*. BFL recommends [at least 24 GB](https://docs.bfl.ml/flux_3/flux3_image_klein_lora_guide.md). [Unsloth measured](https://unsloth.ai/docs/models/flux-3/fine-tune-flux-3.md) 6.9-13.1 GB, so a T4 is possible but unproven.
- **Prompt upsampler:** BFL says always to use one, or to supply a full caption yourself. Your prompts are detailed, but not in its caption style, so this is worth one side test.

---

## 4. Robustness and compositing

### Occlusion

AR systems use fixed layers instead of looking for differences. From bottom to top:

1. Original photo
2. Contact shadow
3. Necklace
4. Clothing that covers it
5. **Original hair pixels**

`paste_back.py` finds the necklace and its shadow with one difference mask. A piece hidden by hair and a piece the detector missed therefore look the same. Building the whole necklace layer first, then restoring the hair, separates the two.

**Open-end check (our suggestion):** every visible chain end must touch hair, clothing or the edge of the neck. If one stops on bare skin, reject the image.

| Tool | Use | Commercial use |
|---|---|---|
| [MediaPipe multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) | Hair, skin and clothing masks | Yes, Apache 2.0 |
| [SAM 3](https://github.com/facebookresearch/sam3) | Masks from words such as "hair" | Custom licence; no non-commercial clause found |
| [ViTMatte](https://github.com/hustvl/ViTMatte) | Soft hair edges | Yes |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | Whole-person cut-out | Yes, MIT |
| [MatAnyone](https://github.com/pq-yang/MatAnyone), [this face parser](https://huggingface.co/jonathandinu/face-parsing) | Matting, parsing | No |

All look small enough for 15 GB, but none was tested on a T4.

### Skin tone

- An [audit of 5,040 portrait edits](https://arxiv.org/html/2602.16149) (checked) found 62-71% came back with lighter skin: 72-75% for Indian and Black portraits, 44% for White. It tested FLUX.2 dev, Step1X-Edit and Qwen 2511, not Klein. AI judges did the scoring, with some human checks.
- MediaPipe's [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf) shows weaker masks on the darkest skin: about 72 against 82 overlap score.
- Pasting back only the necklace limits the lightening, but the skin inside the shadow area can still carry it.

### Light and shadow: the least solved area

- No model found is proven for a thin chain's shadow on skin, or for highlights on gold.
- [Paste2Place](https://arxiv.org/abs/2611.09387) (Nov 2026, claimed) is closest: it relights pasted objects. It uses a non-commercial model, and no code was found.
- [IC-Light v1](https://github.com/lllyasviel/IC-Light) allows commercial use, but another paper's authors report colour shifts. [LBM](https://huggingface.co/jasperai/LBM_relighting) is non-commercial.
- [PCT-Net](https://github.com/rakutentech/PCT-Net-Image-Harmonization) (MPL 2.0) matches colour only. It cannot add shadows or reflections.

### Blending back

- **Measure the drift.** Ask Klein to change nothing. The difference from the input is that photo's noise level, which can replace the fixed threshold of 30 in `paste_back.py`.
- **Use soft-edge blending for metal.** Poisson blending pulls gold towards skin colour.
- **Paste the shadow as a darkening layer.** It then cannot carry lighter or warmer skin with it.
- **Match grain and blur** on the pasted pixels only.
- **GPL-licensed:** [color-matcher](https://github.com/hahnec/color-matcher) and [Inpaint-CropAndStitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch). This matters if you distribute software that includes them.

---

## 5. Evaluation

### What the usual scores miss

- **Similarity to the product photo misleads.** Real worn photos score only 0.567 against their own product shots. Untrained Qwen scores *higher*, 0.617, while being worse on size and placement ([JewelTry](https://arxiv.org/html/2609.16626), checked).
- **These scores can ignore detail.** In [DreamBench++](https://arxiv.org/html/2406.16855v2), two common ones (DINO and CLIP) had almost no agreement with people for one method: −0.04 and 0.13, against 0.60 between humans.
- **Small AI judges count badly.** In a [Dec 2026 test](https://arxiv.org/abs/2612.21854), a tool built around SAM 3.1 was right 93% of the time and Qwen3-VL-8B 42% (checked). The images were computer-rendered, not jewellery.

### Test sets

| Set | Necklaces | Access |
|---|---|---|
| [OmniTry-Bench](https://huggingface.co/datasets/Kunbyte/OmniTry-Bench) | Some, no size labels | Open, tagged Apache 2.0; includes images from brand sites and social media |
| JVTO-Bench (from JewelTry) | 106 | No release found |
| [Sony FHIBE](https://fairnessbenchmark.ai.sony/data-card) | None; varied, consenting people | Evaluation only, including commercial; read the full terms first |
| [VITON-HD](https://github.com/shadow2496/VITON-HD), [Dress Code](https://github.com/aimagelab/dress-code) | None | Non-commercial |

No benchmark of ornate Indian necklaces was found.

**Useful trick from JewelTry:** take a real photo of someone wearing a known necklace, remove it with an editor, then try it back on. The original photo is the true answer for size, drape and count.

### Score sheet for a small team (our suggestion)

| Check | Method | Pass |
|---|---|---|
| Size | Width and drop against target, by script | Within 10% |
| Drape | Distance from the target curve, by script | Within 5% of neck width |
| Piece count | By hand, on a zoomed crop | Exact |
| Detail | By eye beside the product photo | No changed motif |
| Person unchanged | Difference outside the necklace area, by script | At or below the "change nothing" level |
| Realism | Blind side-by-side choice, product photo hidden | Preferred, or no clear difference |

- The pass marks are starting points. Adjust them after the first round.
- One failed check fails the image; don't average it away.
- **Only large differences will show up.** With 50 independent answers, a true 70% preference is detected about 78% of the time, and a 60% preference only 24%. Repeat answers about the same image are not independent, so add people and necklaces before adding raters.

---

## 6. Jewellery try-on companies

- **Two kinds exist:** live AR overlays (Perfect Corp, mirrAR, Camweara, Banuba, Snap) and generative photo tools (Botika, Claid, FormaNova and others).
- **None found publishes a measured accuracy with its method.** mirrAR's ["30% more sales"](https://www.mirrar.com/products/virtual-jewelry-try-on/virtual-necklace-try-on) and Camweara's ["98% accuracy"](https://camweara.com/blog/tips-to-improve-virtual-try-on-accuracy-for-jewelry/) come with none.
- **Perfect Corp's [necklace API](https://docs.perfectcorp.com/reference/ai_necklace) looks closest to your exact input and output.** Its details here are extracts only. It would make a good outside comparison, if sending photos to a third party is acceptable.
- **Google's [help page](https://support.google.com/googleshopping/answer/16253678?hl=en)** says accessories are not supported.
- **Open-source necklace projects** are mostly small demos that paste an image at face landmarks. None found reports quality.
- **Patents:** [US 11,630,566](https://patents.google.com/patent/US11630566B2/en) covers jewellery try-on sizing, and a [Canadian application](https://brevets-patents.ic.gc.ca/opic-cipo/cpd/eng/patent/3222267/summary.html) (extract) covers iris-based scaling. Get both checked before a commercial launch.

---

## 7. Experiments to try first

Times use your logged 145 s per image on a T4. Costs, sample sizes and pass marks are our estimates.

### Experiment 1. Does the current method hold up?

**Problem:** robustness. It comes first because every later test needs this set.

1. Collect 6 varied portraits with consent: different skin tones, hair up and hair in front, bare and high necklines, one turned head, one hard side light.
2. Run each with both necklaces and 2 seeds, using today's method and hand-set boxes (24 images).
3. Run "change nothing" once per portrait (6 images).
4. Add the hair layer, the shadow layer and the open-end check to the paste step. Compare old and new paste on the *same* generated images.
5. Fill in the score sheet.

**Cost:** about 75 minutes of T4 time, free, plus about a day of work.
**It worked if:** the new paste drops no necklace pieces, every open end is caught, and at least 20 of 24 pass "person unchanged". Whatever fails most sets the next priority.

### Experiment 2. Calculate the box from real cm

**Problem:** physical scale.

1. Measure each necklace: width as worn, drop, pendant height, chain length.
2. Photograph 5 or more people wearing a necklace of known width, at about 1 m and 2 m.
3. Predict its pixel width from pupil distance, from face width, and from their average. Compare with the real photo.
4. Use the best ruler to set the box, then rerun 6 images from Experiment 1.

**Cost:** steps 1-3 need no GPU; step 4 takes about 15 minutes. One day in total.
**It worked if:** typical error is under 8%, none is above 15%, and generated widths land within 10% of target.
**If you don't have the necklaces:** use the seller's listed sizes for the box, and any necklace you can measure for steps 2-3.

### Experiment 3. Can Klein follow a curve?

**Problem:** drape.

1. Draw the target curve by hand on 2 portraits, for both necklaces.
2. Compare four inputs, with 2 seeds each (32 images):
   - A: one box (today's method)
   - B: the curve drawn in a bright colour on the portrait
   - C: three to five boxes along the curve, each taking its own section of the product photo
   - D: a rough composite as the guide, as in R18-R20
3. Measure the distance from the target curve and count the pieces.

**Cost:** about 1.5-2 hours of T4 time, free.
**It worked if:** one input clearly beats A on curve distance, with no worse count and no leftover drawn line. Then replace the hand-drawn curve with the string or band model.
**If all fail:** repeat B on Qwen-Image-Edit-2511 with a rented 24 GB GPU.

### Experiment 4. Put the real detail back after blending

**Problem:** exact design without the pasted-on look.

1. Start with the existing R18-R20 outputs and their composite guide; no new generation is needed.
2. Align each output to its composite. Take fine detail from the real photo, and broad light, colour and shadow from Klein.
3. Try 3 detail levels, with and without softening the photo's own highlights.
4. Blind-compare against the plain blend and against R11.

**Cost:** no GPU, about half a day.
**It worked if:** the count is exact and people prefer it to the plain blend for realism.
**Main risk:** gold highlights *are* fine detail, so restoring them may bring back the pasted look.

### Experiment 5. Train "pasted to natural" (only if 4 falls short)

**Problem:** realism with exact design.

1. Gather 50-200 real photos of people wearing necklaces, with rights to use them for training.
2. Make each "before" image by flattening the light on the necklace and removing its shadow. The real photo is the "after".
3. Train an edit LoRA on FLUX.3 Klein Base.
4. Test on people and necklaces that were not in training.

**Cost:** about $5-20 of GPU time. An AWS g5.xlarge (24 GB) was listed at [about $1.21 an hour in Mumbai](https://www.doit.com/compute/spot/ap-south-1/g5.xlarge) by a third-party tracker. BFL's example run took 4.5 hours, on an unnamed GPU. Collecting photos is the real cost.
**It worked if:** on unseen necklaces, the count stays exact and it beats Experiment 4 in blind choices.

---

## 8. What could not be confirmed

- Any jewellery test of FLUX.2, FLUX.3, Nano Banana, GPT Image or Seedream.
- Any accuracy figure for neck or collarbone shape from one photo.
- The real eye-to-neck depth, and the flat versus worn width of wide collars. Experiment 2 would supply both.
- Reliable Indian averages for shoulder and neck width.
- Speed and memory on a T4 for anything you have not already run.
- Whether any counting tool works on small, touching gold pieces. Try it on your flat product photos first, where the answer is known.
