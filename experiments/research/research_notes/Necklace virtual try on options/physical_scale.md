# Matching a necklace's real size (cm) to a person in one uncalibrated photo

Compiled 26 Dec 2026. Evidence tags:
- **[read]**: I read the figure in the page, PDF or licence text.
- **[snippet]**: seen only in a search extract, because the full page was blocked or timed out.
- **[calc]**: my own arithmetic, not from a source.
- **[vendor claim]**: the vendor's own statement, not independently shown.

"% SD" means SD divided by mean. That is the 1-sigma scale error from assuming everyone has the average value.

## 1. Which face/body landmarks work as scale references, and how wrong is each?

### Takeaway
Iris diameter, interpupillary distance (IPD), face width and shoulder breadth all vary by roughly 3-6% (1 SD) within a sex. No single one is clearly best on population spread. The bigger risk is bias: Indian samples differ from the US reference by several percent, so Indian and sex-specific means should be used.

### Cited Findings

**US reference: ANSUR II (US Army personnel, measured 2010-12; 1,986 women, 4,082 men).** All values [read] from the summary-statistics tables — [ANSUR II report TR-15/007](https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf). % SD is [calc] where the report's table was not cleanly legible.

| Dimension | Women mean ± SD (cm) | % SD | Men mean ± SD (cm) | % SD |
|---|---|---|---|---|
| Interpupillary breadth | 6.17 ± 0.36 | 5.9 | 6.40 ± 0.34 | 5.3 |
| Bizygomatic (face) breadth | 13.38 ± 0.56 | 4.2 | 14.26 ± 0.62 | 4.3 |
| Head breadth | 14.78 ± 0.52 | 3.5 | 15.43 ± 0.55 | 3.6 |
| Menton-sellion (chin to nose bridge) | 11.31 ± 0.61 | 5.4 | 12.26 ± 0.67 | 5.5 |
| Neck circumference (mid-neck) | 32.98 ± 1.92 | 5.8 | 39.76 ± 2.58 | 6.5 |
| Neck circumference, base | 37.12 ± 1.97 | 5.3 | 43.46 ± 2.57 | 5.9 |
| Biacromial (shoulder) breadth | 36.53 ± 1.83 | 5.0 | 41.57 ± 1.92 | 4.6 |
| Stature | 162.85 ± 6.42 | 3.9 | 175.62 ± 6.86 | 3.9 |
| Suprasternale (collar notch) height | 132.97 ± 5.72 | 4.3 | 143.86 ± 6.12 | 4.3 |

- In the female head-breadth measurement, braided or cornrowed hair was included — [ANSUR II report](https://tools.openlab.psu.edu/publicData/ANSURII-TR15-007.pdf) [read]. Visible head width in a photo also includes hair, so it is a weak landmark.

**Iris (horizontal visible iris diameter, HVID; also "white-to-white")**

| Sample | Mean ± SD (mm) | % SD | Source |
|---|---|---|---|
| Google's working constant | 11.7 ± 0.5 "across a wide population" | 4.3 | [Google Research, 6 Aug 2020](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/) [read] |
| Chennai, India; 73 eyes of 37 adults; Orbscan | 11.74 ± 0.32 | 2.7 | [Venkataraman et al., 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2886253) [read] |
| Same eyes, manual caliper on image | 11.92 ± 0.33 | 2.8 | [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC2886253) [read] |
| North-East India; 641 eyes; IOLMaster; cataract patients 2015-17 | 11.92 ± 0.54 | 4.5 | [search record, probably this one](https://search.bvsalud.org/gim/resource/pt/sea-197501) [snippet; URL-to-figure match not confirmed] |
| 35 healthy volunteers, Orbscan vs IOLMaster 700 | 11.77 ± 0.40 vs 12.40 ± 0.43 | 3.4 | [PLOS ONE, Jan 2021](https://doaj.org/article/0840ccb0d3d443789243e436aad55af0) [snippet] |

- The last row matters: the instrument alone moves the mean by about 5% on the same people, so "true" HVID depends on where the iris edge is defined.

**IPD, Indian or Indian-origin adults**
- Malaysian South Indian students, 18-26, 150 men and 150 women: men 68.09 ± 3.14 mm, women 63.6 ± 3.08 mm (4.6% and 4.8% SD) — [photogrammetric study, 2012](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3482776/fullTextXML) [read].
- South Indian adults, 100 men and 100 women: 66.72 ± 3.84 and 62.59 ± 5.24 mm — [likely PMC3562989](https://pmc.ncbi.nlm.nih.gov/articles/PMC3562989) [snippet; page blocked, URL match not confirmed].

**Face width, Indian adults**
- Haryana, 300 men and 300 women: bizygomatic 13.08 ± 0.725 cm and 12.35 ± 0.759 cm (5.5% and 6.1% SD) — [Kumar & Lone, IJSR, Sept 2013](https://www.slideshare.net/ijsrneteditorial/the-study-of-facial-index-among-haryanvi-adults) [read; low-tier journal].
- South Indians had wider faces than North Indians in both sexes (200 subjects) — [JCDR, Aug 2013](https://doaj.org/article/cac9ab3e07384738acaeacf3128c4d2b) [snippet; values not retrieved].
- Indian head width, ages 20-40: men 154.2 ± 9.1 mm, women 145.4 ± 8.9 mm (about 6%) — [Maseedupalli et al., Indian J Ophthalmol 2023](https://search.bvsalud.org/gim/resource/fr/sea-224912) [snippet].

**Neck, Indian adults**
- A hospital sample of about 183: men 38.4 ± 6.60 cm, women 33.9 ± 2.40 cm [snippet only; I could not confirm which of the returned papers it came from, so do not cite as a norm].

### Inferences
- **Regional bias can exceed the SD.** [calc] Haryana women's face width is 7.7% below the ANSUR II mean (12.35 vs 13.38 cm). South Indian women's IPD is about 3% above it (6.36 vs 6.17 cm). Using US values on Indian wearers could therefore mis-size a necklace by 3-8%, in opposite directions for the two landmarks. Some of this may be measurement technique.
- **Unknown sex** adds about 7% between male and female face-width means, 4% for IPD and 14% for shoulders [calc]. Iris was not split by sex in the sources I read.
- **Shoulder breadth is a poor primary cue.** It is bone-to-bone, not the visible outline; clothing, pose and torso rotation all corrupt it. Its one advantage is that it lies near the necklace's depth.
- **Neck size is something to estimate, not a ruler.** It varies 5-6% and is often covered by hair or fabric.
- Asking the wearer for one number (IPD from a glasses prescription, or neck circumference) removes the largest error term.

### Gaps
- No Indian adult mean/SD verified for biacromial breadth or neck width. The standard source is Chakrabarti (1997), *Indian Anthropometric Dimensions*, NID; the IIT Guwahati pages that reproduce it returned 404.
- No large, population-representative Indian HVID study found.
- ANSUR II is a military sample: fitter and probably narrower in range than the public. It gives no neck *breadth*. If the neck were a circle, base circumference 37.1 cm would mean about 11.8 cm wide [calc].

## 2. How accurate is iris-based scale, and when does it run out of pixels?

### Takeaway
Under good conditions, iris or app-based methods reach about 1-4% error. In an ordinary portrait the iris is only about 9% of face width, so a 1-pixel edge error costs 6% on a 200-px face. Below about 300 px of face width, IPD or face width is the more stable ruler.

### Cited Findings
- **MediaPipe Iris** (camera distance from iris size): mean relative error 4.3% ± 2.4% without glasses, 4.8% ± 3.1% with glasses; over 200 participants; reference was an iPhone 11 depth sensor. It needs the focal length from capture APIs or EXIF — [Google Research, 6 Aug 2020](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/) [read; vendor's own test].
- **Closest independent test of iris-as-ruler:** a fixed 12.2 mm HVID on 94 frontal test photos of Iranian subjects gave a mean absolute percentage error of 2.9% horizontally (outer eye corners) and 4.3% vertically — [Scientific Reports, Aug 2023](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10447546/fullTextXML) [read].
  - Conditions were favourable: DSLR, 2362 × 3543 px, neutral head pose, eyes ahead.
  - The authors did not correct for depth, and state the scale suits structures in the same plane.
  - Adding samples did not reduce the bias.
- **Using a population-mean HVID** instead of each person's own still gave intraclass correlations of 0.83-0.99 — [2017 ImageJ periorbital study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5782436) [snippet].
- **PD apps vs digital pupillometer** (44 subjects): mean absolute error 0.51 mm for Warby Parker and Eye Measure, 1.375 mm for PDCheck AR — [Han et al., Cureus, July 2023](https://assets.cureus.com/uploads/original_article/pdf/169122/20230731-26144-h2ws3k.pdf) [read]. That is about 0.8% and 2.2% of a 62 mm IPD [calc].
- **Another app study** (40 students): app minus pupillometer −0.59 ± 1.17 mm at distance (limits −2.89 to 1.70) — [Clinical Optometry, 2024](https://www.dovepress.com/a-comparative-analysis-of-interpupillary-distance-measurement-techniqu-peer-reviewed-fulltext-article-OPTO) [read].
- These apps use guided live capture, and some use a depth sensor. Their accuracy does not transfer to an arbitrary uploaded photo.
- **Face mesh without true iris landmarks** did worse: 3.51 mm mean absolute IPD error for a calibrated FaceMesh model — [IJACSA paper, 2026](https://irep.iium.edu.my/129759/) [snippet].

### Inferences
**Pixel budget** [calc; women's ANSUR II face width 133.8 mm, IPD 61.7 mm, iris 11.7 mm]

| Face width in image | Iris width | Error per 1 px, iris | IPD | Error per 1 px, IPD |
|---|---|---|---|---|
| 80 px | 7 px | 14% | 37 px | 2.7% |
| 120 px | 10.5 px | 9.5% | 55 px | 1.8% |
| 200 px | 17.5 px | 5.7% | 92 px | 1.1% |
| 300 px | 26 px | 3.8% | 138 px | 0.7% |
| 500 px | 44 px | 2.3% | 231 px | 0.4% |

- Upscaling a small face with a generative model invents iris edges; it does not add measurement information.
- Use the horizontal iris axis; eyelids usually hide the top and bottom.
- Coloured or limbal-ring contact lenses would bias it. Google says contact lenses were not accounted for in its testing.

### Gaps
- No independent study found of MediaPipe Iris accuracy against iris pixel count. The table above is geometry, not a benchmark.

## 3. Correcting for head turn, perspective, and the neck being at another depth

### Takeaway
The face ruler is at a different distance from the camera than the necklace. For a part 5 cm behind the eyes, the error is about 10% at selfie distance (45 cm), 5% at 1 m and 2% at 2.5 m. Uncorrected, this can be the largest single error in a selfie and is minor in a studio portrait.

### Cited Findings
- Perspective distortion is real at close range: a geometric model found the nose base appears about 30% wider at 12 inches, with essentially no effect at 5 feet — [JAMA Facial Plastic Surgery study, 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5876805) [snippet].
- Portraits from about 1.4-2 m are treated as effectively distortion-free, and camera distance can be predicted from a single face image with 8.2% mean error, on synthetic renders at 23-160 cm — [Learning Perspective Undistortion of Portraits, 2019](https://ar5iv.arxiv.org/html/1905.07515) [read].
- An iris-ruler study states that structures not in the iris's plane need an adjusted diameter — [Erasmus MC repository, 2011](https://repub.eur.nl/pub/22811) [snippet; URL match not confirmed].

### Inferences
All [calc], pinhole camera.

**Depth offset.** An object z cm behind the ruler plane at camera distance d appears smaller by z/(d+z):

| Camera distance | 3 cm in front | 3 cm behind | 5 cm behind | 8 cm behind | 12 cm behind |
|---|---|---|---|---|---|
| 30 cm (close selfie) | −11% (looks bigger) | 9% | 14% | 21% | 29% |
| 45 cm | −7% | 6% | 10% | 15% | 21% |
| 60 cm (arm's length) | −5% | 5% | 8% | 12% | 17% |
| 100 cm | −3% | 3% | 5% | 7% | 11% |
| 150 cm | −2% | 2% | 3% | 5% | 7% |
| 250 cm | −1% | 1% | 2% | 3% | 5% |

- The offsets are my assumptions. The front base of the neck is plausibly 3-8 cm behind the eyes; the sides of the neck, where a collar is widest, further back; a pendant resting on the bust may be level with the face. Head pitch and lean change all of these.
- So a pendant and the sides of the same necklace can need different scales in one selfie.

**Correction formula**

`necklace_px = necklace_cm × (ruler_px / ruler_cm) × d / (d + z)`

- The ratio needs only an approximate d. With z = 5 cm, misjudging d as 60 instead of 80 cm changes the result by under 2%.
- d comes from `f_px × 1.17 cm / iris_px`. f_px comes from EXIF, or a field-of-view estimator. Cropping destroys the EXIF relationship unless the original frame size is known.

**Head yaw**

| Yaw | IPD shrinks by | Face outline widens by (ellipse model) |
|---|---|---|
| 10° | 1.5% | 1.5% |
| 15° | 3.4% | 3.3% |
| 20° | 6.0% | 5.8% |
| 30° | 13.4% | 11.9% |

- Divide IPD by cos(yaw), using yaw from a face-pose estimate.
- Outline width grows with yaw because the head is longer than it is wide, so it needs the opposite correction. Zygion landmarks behave differently from the outline.
- The iris is nearly immune to head turn when the person looks at the camera: a tilted circle keeps its long axis.
- Pitch shortens vertical face measures but barely affects IPD. Prefer horizontal rulers.
- The *torso* has its own yaw. A necklace on a turned torso foreshortens by the torso's angle, not the head's.

**Estimated total error (1 SD)** [calc: population SD + 1 px of edge error (2 px for face width) + 2% leftover depth error + 2% leftover pose error, combined in quadrature]

| Face width | Iris, one eye | IPD | Face width | All three averaged |
|---|---|---|---|---|
| 120 px | 11% | 7% | 5% | 4% |
| 200 px | 8% | 7% | 5% | 4% |
| 300 px | 6% | 7% | 5% | 4% |
| 500 px | 6% | 7% | 5% | 4% |

- **The 4% is optimistic**: it assumes independent errors and unbiased Indian means. A fair planning figure is **5-8% (1 SD), so about 10-15% at 2 SD**, for a roughly frontal portrait from 1 m or more. For uncorrected selfies add the depth-table error.
- That is still well inside the ~30% seed-to-seed spread reported by the team.

### Gaps
- No source gave the eye-to-neck or eye-to-chest depth offset for a natural portrait pose.
- The error budget is unvalidated. A cheap check: photograph 10-20 people wearing a necklace of known width at 0.5, 1 and 2 m.

## 4. Metric-scale single-image models (depth and body mesh)

### Takeaway
None is shown to beat a facial ruler for a person's absolute size; published metric-depth error averages 14-28% on general scenes. Many strong weights are also non-commercial. Their best use here is relative: neck-versus-face depth, surface shape and torso angle, scaled by the facial ruler.

### Cited Findings

**Accuracy (metric, averaged over 7 general datasets)** — [MoGe-2 paper, July 2025](https://arxiv.org/html/2507.02546) [read; authors' own comparison]

| Model | Depth relative error | With true camera given |
|---|---|---|
| MoGe-2 | 15.7% | 13.6% |
| UniDepth V2 | 21.3% | 18.5% |
| Depth Pro | 27.6% | not reported |
| Metric3D V2 | not reported | 18.3% |

- MoGe-2's authors list real-world scale ambiguity in unusual scenes as a limitation. The paper does not report results on people or portraits — [same](https://arxiv.org/html/2507.02546).
- Memory (A100, FP16): MoGe-2 about 1-1.9 GB, Depth Pro about 3.7 GB — [same](https://arxiv.org/html/2507.02546) [read]. Both should fit a 15 GB T4 [inference].

**Licences (checked on repo or model card, 26 Dec 2026)**

| Model | Code | Weights | Commercial use of weights |
|---|---|---|---|
| Depth Anything 3 metric (DA3METRIC-LARGE), Nov 2025 | - | [Apache 2.0](https://huggingface.co/depth-anything/DA3METRIC-LARGE) | **Yes**. Needs focal length: `depth = focal_px × output / 300` ([repo](https://github.com/ByteDance-Seed/Depth-Anything-3)) |
| DA3 Nested Giant-Large (metres directly) | - | [CC BY-NC 4.0](https://github.com/ByteDance-Seed/Depth-Anything-3) | No |
| Metric3D v1/v2, 2023-24 | [BSD-2](https://raw.githubusercontent.com/YvanYin/Metric3D/main/LICENSE) | No separate weight terms seen | **Likely yes**, but the [README](https://github.com/YvanYin/Metric3D) lists contacts for "further commercial inquiries"; confirm. Needs focal length |
| Depth Anything V2 | - | [Small Apache 2.0; Base/Large/Giant CC BY-NC](https://github.com/DepthAnything/Depth-Anything-V2) | Small only. Metric variants' terms are [not stated](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth) in their README |
| MoGe-2 and MoGe-3 (MoGe-3 released 18 Aug 2026) | [MIT](https://github.com/microsoft/MoGe) | [CC BY-NC-SA 4.0](https://huggingface.co/microsoft/moge-3-vitl) | **No**. The [old model card](https://huggingface.co/Ruicheng/moge-2-vitl-normal) says the weight licence was *updated* to this |
| UniDepth V1/V2 | [CC BY-NC 4.0](https://github.com/lpiccinelli-eth/UniDepth) | same | No |
| Depth Pro | [Apple licence](https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE), "personal, non-exclusive" | [Hugging Face weights: research only](https://huggingface.co/apple/DepthPro/raw/main/LICENSE), excludes "use in any commercial product" | **No on Hugging Face**; the GitHub terms differ, so treat as no unless cleared by a lawyer |
| SAM 3D Body, Nov 2025 | [SAM License](https://raw.githubusercontent.com/facebookresearch/sam-3d-body/main/LICENSE) | same; download is gated | **Not prohibited**: royalty-free right to use and modify, no non-commercial clause, never says "commercial". Bans military/weapons uses |
| MHR body model (used by SAM 3D Body) | [Apache 2.0](https://github.com/facebookresearch/MHR) | Apache 2.0 | **Yes** |
| SMPL-X | - | [Model licence](https://smpl-x.is.tue.mpg.de/modellicense.html) | **No**; commercial licence via Meshcapade. This blocks most SMPL-X-based mesh methods |
| FLAME 2023 Open (head only) | - | [CC BY](https://flame.is.tue.mpg.de/modellicense.html) | **Yes**; other FLAME versions no |

**SAM 3D Body** (paper Feb 2026, CVPR 2026)
- Errors are 3D joint errors after root alignment, e.g. 54.8 mm on 3DPW. They are not body-size errors — [repo](https://github.com/facebookresearch/sam-3d-body) [read].
- The paper describes no explicit metric-scale mechanism and does not discuss height — [paper](https://arxiv.org/html/2602.15989) [read].
- Its default field-of-view estimator is **MoGe-2, whose weights are now non-commercial** — [paper](https://arxiv.org/html/2602.15989), [MoGe](https://github.com/microsoft/MoGe). A commercial build would need to supply its own camera values.
- Its body is not based on SMPL, which avoids that licence problem.
- An outside critique argues it favours plausible pose over metric accuracy and regresses toward average bodies, but gives no measurements — [arXiv 2601.06035](https://arxiv.org/html/2601.06035v1) [read].

**Limits of guessing size from a body in one image**
- Height from one image with unknown camera was estimated to 5.56 cm mean absolute error, and the authors stress large uncertainty — [EPFL workshop paper, 2019](https://infoscience.epfl.ch/record/279796?ln=en) [snippet]. That is about 3.3% of stature [calc], not far from the population SD of 3.9%.
- A Jan 2026 test of monocular body measurement (only 4 people) had errors of several inches, even with shoulder width supplied — [arXiv 2601.01639](https://arxiv.org/html/2601.01639v1) [read].

### Inferences
- A 14-28% scale error is worse than the 5-8% estimated for a facial ruler. Do not use raw metric depth to set necklace size.
- Combining the two is sound: take the model's depth map, compute the ratio of depth at the neck to depth at the eyes, and apply that ratio to the facial ruler. Absolute scale error cancels in the ratio.
- Mesh models are more useful for *drape* (collarbone line, chest slope, torso yaw) than for size.

### Gaps
- No published test found of any of these models' absolute scale on people at portrait distance.
- No official VRAM figure found for SAM 3D Body. Its backbones have 631M and 840M parameters, so a T4 looks plausible, but this is untested.

## 5. Do try-on vendors ask for product dimensions, and how do they scale?

### Takeaway
The clearest pattern: tools that care about size ask for one real dimension in mm or inches, and scale against facial averages or a user-entered PD. Necklace support is the weakest area, and no vendor publishes a measured necklace size error.

### Cited Findings

| Vendor | Asks for real size? | How it scales (as documented) |
|---|---|---|
| **GemFind** | **Yes**: earring and pendant *height in mm* in the filename (e.g. `SKU1&50.jpg`); approximate accepted | Not stated; no rule for necklaces — [image spec](https://gemfind.com/virtual-try-on-image-size-reference/) [read, page © 2026] |
| **Tangiblee** | **Yes**: "a 2D image and dimensions of 1 variation" | Not stated. Listing says to email for necklace support — [Shopify listing](https://apps.shopify.com/tangiblee-virtual-try-on) [read] |
| **Perfect Corp necklace API** | No size field found | Optional `necklace_anchor_point`: two *pixel* points marking the chain ends, for alignment — [API reference](https://docs.perfectcorp.com/reference/ai_necklace) [snippet; site timed out] |
| **Fittingbox (glasses)** | Uses PD if known | Default detects iris and jawline; custom mode takes the wearer's PD by API — [size guarantee page](https://fittingbox.com/en/glasses-virtual-try-on/advanced-website/size-guarantee) [read; accuracy is a vendor claim]. Another page describes average-population and gender-average PD tiers [snippet] |
| **Topology Eyewear (Bespoke Inc.)** | n/a | Patents scale from a credit card (85.6 mm) or motion sensors — [US 12561928, granted Feb 2026](https://patents.google.com/patent/US20240135664A1/en); [US 11495002, Nov 2022](https://patents.google.com/patent/US11495002B2/en) [partly read] |
| **Canadian application 3222267** | n/a | Claims scale from iris pixels ÷ average iris diameter, and mentions jewellery — [CIPO](https://brevets-patents.ic.gc.ca/opic-cipo/cpd/eng/patent/3222267/summary.html) [snippet]. **Worth a freedom-to-operate check** |
| **Snap Lens Studio** | No | Necklace is positioned by hand on a neck attachment point or body mesh; no units given — [template docs](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on) [read] |
| **Google try-on** | No | Tops, bottoms, dresses, shoes; accessories unsupported; image "doesn't indicate fit" — [Merchant help](https://support.google.com/merchants/answer/16159685?hl=en-GB) [read] |
| **mirrAR (used by Tanishq)** | Not stated | Necklace page says nothing on size — [mirrAR](https://www.mirrar.com/products/virtual-jewelry-try-on/virtual-necklace-try-on) [read] |
| **Banuba** | None found | Asks for frontal images of at least 1024×1024 — [Banuba](https://banuba.com/virtual-try-on-jewelry) [snippet] |

**Research: a generator given the real size still misses it**
- **JewelTry** (arXiv, 15 Sept 2026) feeds one real dimension in inches into a Qwen-Image-Edit-2511 model; for necklaces it is *pendant height*. Training set 23,662 samples, 4,586 of them necklaces — [arXiv 2609.16626](https://arxiv.org/html/2609.16626v1) [read].
- Its scale error, |ln(predicted ÷ true size)|, averaged over all jewellery types:

| Method | Scale error | Equivalent typical ratio [calc] |
|---|---|---|
| JewelTry (size-aware) | 0.169 | ×1.18 |
| Same base, fine-tuned (Qwen-JVTON) | 0.208 | ×1.23 |
| OmniTry | 0.256 | ×1.29 |
| Qwen-Image-Edit, unmodified | 0.263 | ×1.30 |

- The authors say it gives relative, not absolute, control and varies between runs. No necklace-only figure is given, and the paper does not say code or weights will be released. Training used 8 H200 GPUs — [same](https://arxiv.org/html/2609.16626v1).

### Inferences
- The unmodified editor's ~30% typical error matches the ~30% seed-to-seed variation the team sees. This looks like a general property of image editors rather than a FLUX Klein fault, though the two numbers measure different things.
- Even dedicated training left ~18% error, more than twice what the geometric estimate should give. **Compute the size by geometry and place the real product pixels at that size**; use the generator only for blending, shadow and contact, with the necklace area protected.
- Product data to collect: one width and one height in cm, measured on the *flat product photo's* bounding box, plus chain length. That gives the product photo its own pixels-per-cm.

### Gaps
- CaratLane, Kivisense and Warby Parker: no documentation found on scaling method or required dimensions.
- "No size field" for Perfect Corp rests on search extracts, not a full read of the API page.

## 6. Standard necklace lengths and where they sit

### Takeaway
Western length names are consistent across Indian retailers. Indian terms are not standardised: "short haram" spans 24-36 inches within one guide. Use the measured cm, not the name.

### Cited Findings

| Name | Length (in) | cm [calc] | Where it falls |
|---|---|---|---|
| Choker | 14-16 | 36-41 | Base of neck |
| Princess | 17-19 | 43-48 | At or just below collarbone |
| Matinee | 20-24 | 51-61 | Below collarbone, onto the chest |
| Opera | 28-36 | 71-91 | Breastbone or lower |
| Lariat/rope | 36+ | 91+ | Past the chest |

Source: [CaratLane size guide](https://www.caratlane.com/blog/?p=1006917) [read; undated]. [Tyaani's 2026 guide](https://tyaani.com/blogs/the-tyaani-take/necklace-lengths-101-elevate-your-look-with-the-right-fit) gives the same ranges [read].

**Indian terms**
- Gulbandh 20-24 in, mid-chest (18-22 in the same page's table); short haram 28-36 in, bust or stomach (24-28 in the table); long haram 36+ in — [MR Jewels guide](https://mrjewels.in/blogs/jewellery-guide/necklace-buyers-guide) [read; undated; contradicts itself].
- Hasli: rigid collar resting along the collarbone. Satlada and panchlada: seven- and five-strand necklaces — [Totapari](https://totapari.com/blogs/news/types-of-necklaces-a-complete-guide-to-necklace-styles) [read; seven strands for satlada is from the name, the page says "multi-strand"].
- Rani haar: about 30-35 in in one guide; one product listed at 20-24 in [both snippet only]. Falls to chest, waist or navel depending on the source.

### Inferences
**Rough drop below the neck base** [calc: (chain length − neck base circumference) ÷ 2, ANSUR II means]

| Chain | Women | Men |
|---|---|---|
| 16 in | 2 cm | sits higher / too tight |
| 18 in | 4 cm | 1 cm |
| 20 in | 7 cm | 4 cm |
| 24 in | 12 cm | 9 cm |
| 30 in | 20 cm | 16 cm |

- This is an upper bound for a narrow V with a heavy pendant; a wide U hangs less. It ignores bust curvature and pendant height. A 1 SD change in neck size moves the drop by about 1 cm in women.
- It agrees with the retailers' "just below the collarbone" for 17-19 in.
- **By product type:**
  - *Thin chain with heavy pendant:* pendant width is the reliable size target; chain length sets only the drop.
  - *Wide rigid collar:* its flat width is close to its worn width, but the sides wrap back and foreshorten. A flexible collar photographed flat is wider than it appears when worn, so scaling the flat bounding box directly will oversize it.

### Gaps
- No authoritative (standards-body) definition of necklace lengths found; all sources are retailers.
- No source quantifies flat-lay width versus worn width for Indian collars. This needs the team's own measurements.
