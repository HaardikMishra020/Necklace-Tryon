# Evaluating necklace try-on, and the jewellery try-on landscape

Research date: 26 Dec 2026. Dates in brackets are source dates.

How to read this:
- **[Read]** = I had the source page or paper read directly (long pages were extracted by a reading tool; tables were transcribed by it).
- **[Snippet]** = seen only in search results; confirm before relying on it.
- **[Vendor]** = the company's own claim, not independently shown.
- Arithmetic of my own is under "Inferences".
- Licence notes are readings of licence files or model-card tags, not legal advice.

## A1. Which metrics are used, and do they agree with people?

### Takeaway
No automatic score found here is validated for necklaces. The common reference-similarity scores (CLIP-I, DINO) miss fine detail, pixel scores do not track compositing realism, and VLM judges are usable for overall ranking but not for exact counts. The most relevant new metric is **ScaleErr**, from the September 2026 JewelTry paper.

### Cited Findings

**Jewellery papers use these**
- JewelTry [arXiv, 15 Sep 2026; Read] measures: FID; DINO/LPIPS/SSIM on the non-jewellery area; DINO and CLIP of the generated jewellery against the product photo ("Ref") and against the real worn photo ("Tar"); IoU of the jewellery region; and ScaleErr = |log(H_pred / H_gt)|, with boxes from Grounding DINO + SAM. — [JewelTry](https://arxiv.org/html/2609.16626v1)
- Shining Yourself [CVPR 2025; Read] uses FID, LPIPS, CLIP and DINO similarity. No user study, and no necklace-only numbers. — [Shining Yourself](https://arxiv.org/html/2503.16065)
- OmniTry [Aug 2025, NeurIPS 2025; Read] uses six: masked DINO, masked CLIP-I, LPIPS and SSIM on the person with the object blacked out, GroundingDINO detection rate ("G-Accuracy"), and CLIP-T. No user study. — [OmniTry](https://arxiv.org/html/2508.13632v1)

**Product-photo similarity can mislead for jewellery**
- On JVTO-Bench the *real* worn photos score only 0.567 DINO and 0.799 CLIP against their own product photos. Unmodified Qwen-Image-Edit scores *higher* than reality (0.617 / 0.820) while being worse than JewelTry on similarity to the real worn photo (0.749 vs 0.792), IoU (0.469 vs 0.658) and ScaleErr (0.263 vs 0.169). The authors say a very high Ref score can mean copying rather than re-rendering. — [JewelTry](https://arxiv.org/html/2609.16626v1)

**CLIP / DINO versus people**
- DreamBench++ [ICLR 2025; Read], concept preservation, Pearson correlation with humans: for IP-Adapter-Plus, DINO −0.043, CLIP 0.132, GPT-4o 0.407, human–human 0.603. For DreamBooth, DINO 0.547, CLIP 0.531, GPT-4o 0.611, human–human 0.647. — [DreamBench++](https://arxiv.org/html/2406.16855v2)
- The authors say DINO ratings favour overall shape and colour and neglect detail; high-DINO images with wrong texture were scored low by people. — [DreamBench++](https://arxiv.org/html/2406.16855v2)

**Try-on scores versus people (garments only)**
- OpenVTON-Bench [arXiv 2601.22725 v3, 2026; Read]; 76 raters, about 92,000 ratings. Spearman with humans: DINOv3 + SAM 3 multi-scale score 0.933; FID 0.867; VLM judge average 0.850; LPIPS 0.833; SSIM and PSNR 0.767. — [OpenVTON-Bench](https://arxiv.org/html/2601.22725v3)
- These appear to be correlations over a small set of *models*, not individual images; search text of the paper says the results support comparing models, not matching human judgement on each image [Snippet]. — [OpenVTON-Bench](https://arxiv.org/html/2601.22725v3)
- Human raters themselves agreed only moderately on texture (Krippendorff's α 0.518) and background (0.468), better on shape (0.748) and overall realism (0.835). — [OpenVTON-Bench](https://arxiv.org/html/2601.22725v3)
- VTEdit-Bench [arXiv Mar 2026, repo says ECCV 2026; Read]: three annotators, over 15,000 pairwise judgements, Bradley-Terry ranking. Annotator–annotator rank correlation averages 0.75; GPT-4o–annotator 0.72. — [VTEdit-Bench](https://arxiv.org/html/2603.11734v2)

**VLM as judge**
- VIEScore [Dec 2023, ACL 2024; Read, abstract]: GPT-4o reaches Spearman about 0.4 with humans against 0.45 human–human; open-source models are clearly weaker; it "struggles in editing tasks". — [VIEScore](https://arxiv.org/abs/2312.14867)
- VisionQ [v2, 24 Nov 2026; abstract read]: the best of 21 VLM judges matched paper authors' claimed best result on 69% of comparison questions (chance 32%). It kept most of that accuracy *without being told the criterion*, and changed answers when options were reordered. The "correct" answers are authors' claims, not independent ratings. — [VisionQ](https://arxiv.org/pdf/2610.00666)

**VLMs and counting**
- "One, Two, Too Many" [arXiv 2612.21854, Dec 2026; abstract and Table 1 read]: on rendered images with exact ground truth, counts 1–15, a SAM 3.1 harness was right 93.2% of the time, Qwen 3.8 27B 92.8%, GLM 5.3 Flash 81.2%, Qwen3-VL-8B 41.8%. The table layout was damaged in extraction; the abstract confirms 93% and 42%. — [Peinl & Tischler](https://arxiv.org/pdf/2612.21854v1)
- ABACUS [arXiv 2610.28316, Oct 2026; Read]: exact-count agreement with people on edited photos was 0.82 for its SAM 3 + two-detector pipeline, 0.55 for a single 27B VLM and 0.28 for Grounding DINO alone. On hard scenes: 0.76 / 0.45 / 0.23. — [ABACUS](https://arxiv.org/html/2610.28316)

**Realism of pasted or inserted objects**
- Giroux et al. [CVPR 2024; Snippet of abstract]: for virtual objects inserted in photos, no popular image-quality metric taken alone matched human preference; a learned combination did better. — [Giroux et al.](https://arxiv.org/abs/2312.04334v3)
- ZeroComp [arXiv Oct 2024; Read] shows the split: the method ranked first on PSNR (34.2) was fourth on human confusion rate (31.5%), while the one ranked fifth on PSNR (31.7) was first with people (45.0%). — [ZeroComp](https://arxiv.org/html/2410.08168)
- LOCO [arXiv 2611.39569, Nov 2026; partly read] proposes a no-reference illumination-consistency score and uses DreamSim as its main perceptual metric; it says DINO favours outputs that merely keep the input object's look. Its search text says the score reflects some human judgement but does not replace people [Snippet]. — [LOCO](https://arxiv.org/html/2611.39569)

**FID on small sets**
- Otani et al. [CVPR 2023; Read] found FID ranked a model best that people ranked third, and concluded current automatic measures are insufficient on their own. — [Otani et al.](https://arxiv.org/pdf/2304.01816)

### Inferences
- FID/KID are the wrong tool here: they compare distributions and need many images. The team has a handful.
- Report Ref-DINO/CLIP only as an alarm for gross identity loss, and compare against what real worn photos score, not against 1.0.
- ScaleErr as size error, if read as a typical value: 0.169 ≈ 18% off; 0.263 ≈ 30% off (e^x − 1). Even the best published system is not size-accurate.
- A sensible judge set-up: ask a VLM one narrow question at a time, randomise order, repeat, and check it against the team's own labels before trusting it. Never use it alone for counts.

### Gaps
- No study found that tests any metric against people on necklaces, or on "number of hanging pieces" in jewellery.
- DreamSim versus humans on jewellery: not found.
- OpenVTON-Bench does not clearly state the level at which its correlations were computed.

## A2. Benchmarks and test sets

### Takeaway
Two benchmarks contain necklaces with person photos: **OmniTry-Bench** (downloadable, small, no size labels) and **JVTO-Bench** (106 necklaces with real sizes, but no release found). Neither targets ornate Indian necklaces, so a small self-made set is still needed.

### Cited Findings

| Set | Jewellery content | Size | Licence and access | Date |
|---|---|---|---|---|
| [OmniTry-Bench](https://huggingface.co/datasets/Kunbyte/OmniTry-Bench) | Bracelet, earring, necklace, ring; women only | 360 curated pairs over 12 types; object shown on white, natural and worn backgrounds | Card says Apache-2.0, ungated. Images come from Pexels, brand sites and social media ([paper](https://arxiv.org/html/2508.13632v1)) | Card updated 10 Jun 2025 |
| [JVTO-Bench](https://arxiv.org/html/2609.16626v1) | Ring 59, earring 104, **necklace 106**, bracelet 106, with real dimensions | 375 test; 23,662 train (4,586 necklace) | Paper says nothing about release | Sep 2026 |
| [Garments2Look](https://arxiv.org/html/2603.14153v1) | Necklaces, earrings, bracelets, rings among 40 categories; outfit-level | 80,041 outfits, 944 test | [README](https://github.com/ArtmeScienceLab/Garments2Look): Apache-2.0, commercial use allowed | Mar 2026, CVPR 2026 |
| [VITON-HD](https://github.com/shadow2496/VITON-HD) | None | 13,679 pairs | CC BY-NC 4.0; **no commercial use** | 2021 |
| [Dress Code](https://github.com/aimagelab/dress-code) | None | 53,792 pairs | Academic, **non-commercial**; signed form, institutional email only | 2022 |
| [StreetTryOn](https://www.github.com/cuiaiyu/street-tryon-benchmark) | None | Derived from DeepFashion2 | **No commercial use** [Snippet] | 2024 |
| [OpenVTON-Bench](https://arxiv.org/html/2601.22725v3) | None (20 garment types) | about 100,000 pairs | Research-only, **no commercial use** | 2026 |
| [VTEdit-Bench](https://github.com/Hiuyee124/VTEdit-Bench) | None (bags, shoes in one task) | 24,220 pairs | "Research Only" badge | 2026 |
| [Tstars-VTON](https://arxiv.org/html/2604.19748) | None (bags, shoes, hats) | 1,780 pairs | Licence not stated in paper | Apr 2026 |
| [DreamBench++](https://arxiv.org/html/2406.16855v2) | Not try-on | 150 images, 1,350 prompts | Dataset licence not found | ICLR 2025 |

- How JVTO-Bench made its pairs: real worn photos from an online shopping platform (UK, US, India), with the jewellery *removed* by an object-removal model to create the "before" photo. Sizes were read from listings by a VLM, then checked by people. — [JewelTry](https://arxiv.org/html/2609.16626v1)
- **Its necklace size label is pendant height**, not necklace width or how far down the chest it hangs. — [JewelTry](https://arxiv.org/html/2609.16626v1)
- Product-photo sources (no try-on pairs): [indian-traditional-artificial-jewellery](https://huggingface.co/datasets/Coder-Dragon/indian-traditional-artificial-jewellery) (Apache-2.0 tag; Jul 2025; scraped from shops and maker sites) and [jewelry-design-dataset](https://huggingface.co/datasets/sidd707/jewelry-design-dataset) (MIT tag; Jul 2025; 1,738 necklaces "from various sources").
- RareSense necklace data: [multi_necklace_dataset_with_ghost](https://huggingface.co/datasets/raresense/multi_necklace_dataset_with_ghost) has 7,069 train and 29 test rows of source, target, mask and "ghost" images; access needs manual approval; no licence stated (Dec 2025).
- A [curated list by jewellery-AI firm FormaNova](https://github.com/formanova-ai/awesome-jewelry-ai) advertises about 76 RareSense jewellery sets, and says no standard jewellery-fidelity benchmark exists. On 26 Dec 2026 the [Hugging Face listing](https://huggingface.co/raresense) returned only one other clearly jewellery-named set, [SAKS_JEWELRY](https://huggingface.co/datasets/raresense/SAKS_JEWELRY) (7,715 images with masks and prompts, ungated, no licence stated), so most of the listed ones are no longer publicly visible.

### Inferences
- A permissive tag on scraped shop photos does not prove the uploader held the rights. Fine for private testing at most; get advice before publishing or training commercially.
- The removal trick is directly useful: take real photos of people wearing a known necklace, remove it, then try it back on. That gives a true answer for size, drape and piece count. The removal model may leave traces that make the test easier than reality.
- Best practical test set: OmniTry-Bench necklace pairs for breadth, plus a self-shot set with the real necklace, its measured width and drop, and the piece count written down.

### Gaps
- Exact necklace-pair count in OmniTry-Bench was not confirmed. The paper describes 5 pairs per setting, which would suggest a small number per type.
- No public benchmark of Indian bridal or temple-style necklaces was found.
- No evidence JVTO-Bench, JewelTry code or weights are public.

## A3. What can be scripted cheaply without ground truth?

### Takeaway
Size, position, unedited-area change and piece count can all be scripted on a T4 or CPU, mostly with permissive tools. Counting is the least certain: SAM 3 family models lead published tests, but nobody has tested them on small touching gold drops. "Pasted-on" look has no reliable automatic score.

### Cited Findings

**Size against a target**
- ScaleErr's log-ratio form treats too-big and too-small equally. — [JewelTry](https://arxiv.org/html/2609.16626v1)
- A ruler can come from the face: MediaPipe Iris uses a horizontal iris diameter of 11.7 ± 0.5 mm across the population, and reports under 10% error for *camera distance* [Snippet]. — [Google Research, 2020](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/)
- A practitioner blog suggests rejecting images whose size ratios drift more than about 10–15% (pendant height ÷ link width, pendant height ÷ neck width). Its numbers are illustrative, not test results. — [Bhattacharya, 27 Oct 2026](https://sagnikbhattacharya.com/blog/jewelry-ai-model-generator-true-scale-test)

**Counting pieces**

| Tool | Published accuracy | Size / fit in 15 GB | Licence |
|---|---|---|---|
| [SAM 3](https://arxiv.org/html/2511.16719v2) (Nov 2025) | CountBench 93.8% exact, mean error 0.12 (2–10 objects). PixMo-Count 86.2%, 0.21 | About 850M parameters; should fit | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE): broad royalty-free grant, no non-commercial clause found; bars military/ITAR-type uses. Weights gated, manual approval |
| [SAM 3.1](https://huggingface.co/facebook/sam3.1) (Mar 2026) | 93.2% in the [Dec 2026 counting test](https://arxiv.org/pdf/2612.21854v1), 1–15 objects | Not stated | "Other"; read the card |
| [CountGD](https://github.com/niki-amini-naieni/CountGD) (NeurIPS 2024) | Accepts text *and example boxes*; accuracy not checked here | Not checked | MIT, commercial allowed |
| [Count Anything](https://arxiv.org/abs/2605.30846) (May 2026) | Mean error 9.34 vs 23.38 for CountGD++ on its own dense-scene set | Not stated; [built from SAM 3 weights](https://huggingface.co/BLEACH-lc/count-anything) | Copy viewed is tagged Apache-2.0; SAM terms may also apply |
| [Grounding DINO base](https://huggingface.co/IDEA-Research/grounding-dino-base) | 28% exact on [ABACUS](https://arxiv.org/html/2610.28316) | 233M parameters; fits | Apache-2.0 |

- The SAM 3 paper's counting appendix says an internal checkpoint was used, so the public weights may differ [Snippet]. — [SAM 3](https://arxiv.org/html/2511.16719v2)
- SAM 3 can be prompted by examples as well as text, and uses at most 200 object queries by default. Its authors say it struggles with fine-grained out-of-domain concepts, and improves with small amounts of fine-tuning data. — [SAM 3](https://arxiv.org/html/2511.16719v2)
- SAM 3.1 results vary a lot by scene: near-perfect on several, 68% on nuts and 83% on chess pieces. — [Peinl & Tischler](https://arxiv.org/pdf/2612.21854v1)
- Practitioners report that raw SAM masks miss pixels along fine chains and prong tips. — [FormaNova list](https://github.com/formanova-ai/awesome-jewelry-ai)

**Similarity after lining the two necklaces up**
- Matchers: [LoFTR](https://github.com/zju3dv/LoFTR) Apache-2.0; [RoMa](https://github.com/Parskatt/RoMa) MIT; [LightGlue](https://github.com/cvg/LightGlue) Apache-2.0. LightGlue's README warns that SuperPoint, a common partner, has a restrictive licence, while DISK (Apache-2.0) and ALIKED (BSD-3) do not.
- Scores: [DreamSim](https://github.com/ssundaram21/dreamsim) MIT; [DINOv2](https://github.com/facebookresearch/dinov2) Apache-2.0 (large = 304M parameters); [DINOv3](https://github.com/facebookresearch/dinov3) custom licence with a broad grant and no non-commercial clause seen in the part read, weights gated (large = 303M parameters).

**Local VLM judge on a T4**
- [Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and [8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) are Apache-2.0 (4.4B and 8.8B parameters). The 8B model is the one that scored only 42% at counting. — [Peinl & Tischler](https://arxiv.org/pdf/2612.21854v1)

**Realism and forensics**
- [TruFor](https://github.com/grip-unina/TruFor) outputs a map of likely edited regions and a whole-image integrity score. Its [licence](https://github.com/grip-unina/TruFor/blob/main/test_docker/LICENSE.txt) **expressly prohibits profit-oriented use**.
- [IQA-PyTorch (pyiqa)](https://github.com/chaofengc/IQA-PyTorch), often recommended for LPIPS and no-reference quality scores, is now under **PolyForm Noncommercial**.
- [libcom](https://github.com/bcmi/libcom) (image-composition toolkit) is Apache-2.0 at repo level; licences of its individual weights were not checked.

### Inferences
Suggested script set, cheapest first (my design, not a published protocol):

| Fault | Check | How |
|---|---|---|
| Wrong size | \|log(width_out / width_target)\|, and the same for drop | Target from real mm if known, using the iris as ruler; otherwise from a hand-set reference |
| Wrong position | Offset of necklace top points and pendant centre from planned points, divided by neck or shoulder width | MediaPipe landmarks |
| Wrong drape | Outline IoU or curve distance against a hand-drawn or real worn curve | Mask only |
| Changed count | Exact match of pieces against a count typed in by a person | SAM 3 with an example box on a zoomed crop; human confirms |
| Changed detail | DreamSim or DINO on small patches after alignment; report the *worst* patch, not the mean | RoMa or LoFTR + smooth warp |
| Unwanted edits | Pixel difference and LPIPS outside a slightly grown necklace-and-shadow mask | NumPy + LPIPS |
| Pasted look | Human rating only | — |

- Iris spread alone gives about ±4% size error (0.5 ÷ 11.7), before landmark error. The neck and chest also sit at a different depth from the eyes, and the iris may cover few pixels in a half-body portrait. Good enough to catch a 30% error, not a 5% one.
- Counting should be validated first on the *product photos*, where the right answer is known. If the tool cannot count the flat photo, do not use it on the output.
- Alignment has a trap: a flexible warp can hide wrong drape, and few matches may mean either changed detail or simply shiny repeated pieces. Report match count next to the similarity.
- Forensic scores answer "was this edited?", not "does this look natural?". A paste with perfect shadows is still an edit, and a fully regenerated image may pass. Low priority.
- For crop-and-paste methods, similarity and count will look near-perfect by construction. Score drape, occlusion, light and size for them instead.

### Gaps
- No test found of any counter on jewellery, beads or jhumka-type drops.
- T4 memory and speed for SAM 3, RoMa and Count Anything were not found in the sources read; "should fit" is from parameter counts.

## A4. Running a small human evaluation properly

### Takeaway
Use blind side-by-side choices, one question per fault, with every rater seeing the same pairs. With few raters, only big differences can be proved. More *different people and necklaces* matters more than more raters on the same two.

### Cited Findings
- Of 20 text-to-image papers surveyed that used human evaluation, only four disclosed ratings per sample and none reported rater agreement. — [Otani et al., CVPR 2023](https://arxiv.org/pdf/2304.01816)
- The same paper found that with few prompts, rankings can flip by chance: it states more than 100 prompts were needed for its four models, and elsewhere more than 500 samples for a stable ranking. The two figures are both in the paper. — [Otani et al.](https://arxiv.org/pdf/2304.01816)
- It says comparing images is easier and more consistent for raters than giving absolute scores, but only tells you which is better, not whether either is good. It advises labelling every scale point, reporting agreement, significance and effect size, especially on small budgets. — [Otani et al.](https://arxiv.org/pdf/2304.01816)
- Designs used elsewhere:
  - ZeroComp: "which looks most realistic?", real versus generated, side randomised; 47 observers, 20 pairs per method. 50% means people cannot tell. — [ZeroComp](https://arxiv.org/html/2410.08168)
  - LOCO: pairs with ties allowed, rated separately for harmony, identity and overall quality; 33–38 valid raters, 10 trials each per dataset. — [LOCO](https://arxiv.org/html/2611.39569)
  - Tstars-Tryon: good/same/bad on anonymised, randomised pairs. — [Tstars-Tryon](https://arxiv.org/html/2604.19748)
  - VTEdit-Bench: three annotators, pairwise, skip allowed, Bradley-Terry ranking. — [VTEdit-Bench](https://arxiv.org/html/2603.11734v2)

### Inferences
Independent forced-choice answers, two-sided exact test at 5% (my calculation):

| Independent answers | Wins needed to be significant | Chance of detecting a true 70% preference | ...a true 60% preference |
|---|---|---|---|
| 20 | 15 | 42% | 13% |
| 30 | 21 | 59% | 18% |
| 50 | 33 | 78% | 24% |
| 60 | 39 | 84% | 26% |
| 100 | 61 | 98% | 46% |
| 200 | 115 | >99% | 79% |

- Ten raters on five pairs is **not** 50 independent answers. Resample by person-and-necklace combination (cluster bootstrap) or average per pair first.
- Practical minimum: about 6 people × 6 necklaces = 36 combinations, one output per method, fixed seed, no picking the best; 5 raters outside the team; 10% repeated pairs to check each rater's consistency. This can show large differences only.
- Agreement: Krippendorff's α (handles missing answers) for ratings; Cohen's or Fleiss' kappa for pass/fail. Published α on try-on texture is only about 0.5, so do not expect near-perfect agreement.
- Suggested scoring sheet: five pass/fail gates (size, drape and position, exact piece count, motif detail, person unchanged) plus one 1–5 realism score with each point described. Show the product photo for the first four; hide it for realism. A gate failure should not be averaged away by a good realism score.
- VTEdit's rule is a useful model: overall = the *minimum* of the sub-scores, not the mean ([VTEdit-Bench](https://arxiv.org/html/2603.11734v2)).

### Gaps
- No published rule found for rater numbers in jewellery try-on.

## B1. Jewellery try-on papers and datasets, 2020–2026

### Takeaway
Research is thin and mostly closed. OmniTry is the only necklace-capable research system found with public weights, and it needs about 28 GB plus a non-commercial base model. The newest work (JewelTry) treats real size as an *input*, which supports recording necklace dimensions.

### Cited Findings

| Work | Covers | Method | Data | Result | Code / licence |
|---|---|---|---|---|---|
| [JewelTry](https://arxiv.org/html/2609.16626v1) (Sep 2026; ANU + Amazon) | Ring, earring, necklace, bracelet | Qwen-Image-Edit-2511 + LoRA; product size fed in as a scale token and in the prompt; no mask | 23,662 train | ScaleErr 0.169 vs OmniTry 0.256, Qwen 0.263, InsertAnything 0.397 | No release mentioned |
| [OmniTry](https://arxiv.org/html/2508.13632v1) (Aug 2025) | 12 wearables incl. necklace | FLUX.1 Fill + two LoRAs; no mask | 51,195 pairs + 188,694 unpaired | Whole-set masked DINO 0.616; no jewellery breakdown vs rivals | [Code](https://github.com/Kunbyte-AI/OmniTry) Apache-2.0; [weights](https://huggingface.co/Kunbyte/OmniTry) tagged Apache-2.0; **≥28 GB VRAM** |
| [Shining Yourself](https://arxiv.org/html/2503.16065) (CVPR 2025) | Same four types | SD 1.5 + reference network; coarse box refined to a wearing mask | about 64k triplets | FID 19.0 vs AnyDoor 28.3; DINO to real 74.5 vs 67.2 | No release stated |
| [Virtual Ring Try-On](https://arxiv.org/html/2606.28792) (Jun 2026) | Ring | Landmarks, rotate, scale by finger width, paste | 600–700 ring images | One example per platform; no realism numbers | None stated |
| [GlamTry](https://arxiv.org/html/2409.14553) (Sep 2024, student project) | Watch tested; necklace data only | VITON-HD warp retrained | Includes Tanishq dataset | 48 test images; no figures in text | None linked |
| [PM-Jewelry](https://neurips.cc/virtual/2024/104989) (NeurIPS 2024 listing) | Rings, earrings, necklaces | Latent diffusion + text and image inputs | Not checked | Not checked [Snippet] | Not found |

- OmniTry's base, [FLUX.1-Fill-dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), is under the FLUX.1 [dev] **Non-Commercial** licence, so the Apache tag on the LoRA does not by itself clear commercial use. Repo news stops at 29 Aug 2025. — [OmniTry repo](https://github.com/Kunbyte-AI/OmniTry)
- [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511), JewelTry's base, is Apache-2.0 but has 20.4B parameters in the main network alone.
- Shining Yourself's authors call **necklaces the hardest category**, because of the small wearing area and invisible chain parts. JewelTry's authors call *earrings* the hardest. — [Shining Yourself](https://arxiv.org/html/2503.16065), [JewelTry](https://arxiv.org/html/2609.16626v1)
- JewelTry's stated limits: size control is relative, not absolute; extreme sizes fail; repeated runs vary. — [JewelTry](https://arxiv.org/html/2609.16626v1)
- JewelTry could not compare against Shining Yourself or a system called "SparklingTogether" because their data and details are not public. — [JewelTry](https://arxiv.org/html/2609.16626v1)
- Garments2Look found accessory shapes "showed significant deviations" across models, and many try-on models cover too few categories. — [Garments2Look](https://arxiv.org/html/2603.14153v1)

### Inferences
- 20.4B parameters will not fit in 15 GB at normal precision (about 41 GB at 16-bit). It would need heavy quantisation or offloading; another researcher should confirm speed.
- No paper found reports piece-count accuracy or drape correctness. The team's fault list is ahead of the published metrics.

### Gaps
- "SparklingTogether": no paper located.
- Pre-2024 necklace-specific papers: only an IEEE landmark-overlay prototype surfaced ([IEEE 10169362](https://ieeexplore.ieee.org/document/10169362)) [Snippet].

## B2. Open-source repos and Hugging Face Spaces

### Takeaway
Public necklace repos are mostly small demos: landmarks plus PNG paste, or a prompt to an image model. None found publishes quality measurements.

### Cited Findings
Repo figures from the GitHub and Hugging Face public listings, 26 Dec 2026.

| Project | Method | Last push | Licence | Evidence of quality |
|---|---|---|---|---|
| [WebAR.rocks.face](https://github.com/WebAR-rocks/WebAR.rocks.face) (131 stars) | Live browser face tracking; [necklace demo](https://webar.rocks/demos/face/demos/VTONecklace/) with 3D model | Nov 2025 | README says MIT; GitHub cannot classify it, so check the file | Live demo only |
| [ARJewelBox](https://github.com/AsutoshPati/ARJewelBox) (27) | AR overlay | Apr 2023 | MIT | None |
| [virtual-jewellery-try-on](https://github.com/rvgud/virtual-jewellery-try-on) (14) | Not checked | Jul 2019 | GPL-2.0 | None |
| [virtual-jewelry-necklaces-kaggle](https://github.com/mahsamb/virtual-jewelry-necklaces-kaggle) (0) | MediaPipe chin/jaw landmarks + alpha paste; **runs on free Kaggle CPU** | Sep 2026 | MIT | Demo images only |
| [necklace-virtual-tryon](https://github.com/Kushagrarai09/necklace-virtual-tryon) (1) + [Space](https://huggingface.co/spaces/ZeroOne09/necklace-virtual-tryon) | Prompts FLUX.2-klein-4B to create a *new* model wearing the necklace; not try-on of the user's photo | Sep 2026 | Space tagged Apache-2.0; repo none | README admits pearls, chain and pendant may change |
| [VIRTUAL-TRY-ON](https://github.com/pranjaykumar926/VIRTUAL-TRY-ON) (3) | Live computer vision for earrings and necklaces | May 2025 | None, so no reuse right | None |
| [insert-anything](https://github.com/song-wensong/insert-anything) (general) | Masked insertion | Not checked | MIT code; base-model terms not checked | ScaleErr 0.397, worst but one, in [JewelTry's test](https://arxiv.org/html/2609.16626v1) |

- GitHub returned 30 repos for "necklace try-on" and 125 for "jewelry try-on"; almost all have 0–3 stars.

### Gaps
- The scan covered names and descriptions, top results only; I did not run any project. Kaggle notebooks were not searched separately.

## B3. Companies

### Takeaway
The market splits in two: live AR overlay (usually a 3D model, sometimes a 2D cut-out, sized from listed dimensions) and generative photo tools. No vendor found publishes a measured accuracy with a method. Vendors that care about size **ask the retailer for dimensions**.

### Cited Findings

| Company | Type | What the retailer supplies | Price seen | Claims vs evidence |
|---|---|---|---|---|
| **Perfect Corp / YouCam** | AR (2022) and a generative-era photo API | API: person photo + 2D necklace image; ≤4096 px long side, <10 MB; optional two-point `necklace_wearing_location`; errors if no neck or no product found [Snippet] ([docs](https://docs.perfectcorp.com/reference/ai_necklace)) | 1 unit per single-item try-on [Snippet]; currency price not found | "Incredible accuracy" [Vendor] ([2022 release](https://www.businesswire.com/news/home/20221205005260/en)); AR lengths 16"–18" only [Vendor, Snippet] ([page](https://www.perfectcorp.com/business/products/ai-virtual-necklace)). No size field seen in snippets |
| **mirrAR / StyleDotMe** | Live AR with 3D necklaces, neck and collarbone tracking, motion physics; web, app, in-store | Page does not say | [Shopify](https://apps.shopify.com/mirrar-app): free with 20 credits; $15/month for 200 [Snippet] | "30% more sales, 37% fewer returns" with no method [Vendor] ([page](https://www.mirrar.com/products/virtual-jewelry-try-on/virtual-necklace-try-on)). Only 5 Shopify reviews, 4.1/5; one complaint over setup and a $3,000 onboarding quote ([reviews](https://apps.shopify.com/mirrar-app/reviews), 2022–23) |
| **Tangiblee** | 2D image scaled onto a model or user photo | One frontal image ≥1000 px + size. **Necklace: circumference; pendant: height and width** ([help, 17 Aug 2026](https://www.tangiblee.com/help-center/product-imagery-requirements-for-jewelry-and-watches)) | About $6,000/year for 500 products | Necklaces only on request; 4 reviews, one says rings are sometimes misplaced ([Shopify](https://apps.shopify.com/tangiblee-virtual-try-on)) |
| **Camweara** | AR from PNG or 3D GLB | Images; product length for earrings and pendants [Snippet] | From $90/month [Snippet] | "98% accuracy", no method [Vendor] ([site](https://camweara.com/blog/tips-to-improve-virtual-try-on-accuracy-for-jewelry/)). 4.8/5 from 69 reviews; the critical one is about billing ([reviews](https://apps.shopify.com/camweara/reviews)) |
| **Banuba** | AR on face tracking | Frontal photo ≥1024×1024 [Snippet] ([page](https://www.banuba.com/ko/virtual-try-on-jewelry)) | $99 / $299 / $799 per month for 1,000 / 3,500 / 15,000 try-ons, jewellery included ([guide, 17 Dec 2026](https://www.banuba.com/blog/banuba-tint-virtual-try-on-pricing-guide)) | Necklaces not mentioned in the pricing guide |
| **GlamAR** | AR on live camera or photo | 3D model; also says 2D [Snippet] | Not public | Its own ["best necklace try-on" list](https://www.glamar.io/blog/best-necklace-try-on) (20 Jun 2025) ranks itself first and lists no faults of its own |
| **Kivisense** | AR, camera-based; in-store mirror | Not found | Not found | Marketing only |
| **Snap Lens Studio** | AR toolkit, no per-use fee found | 3D model shaped to a neck mesh | — | Documented mechanics, see below |
| **CaratLane** | AR app from 2015, launched for earrings; in-store "magic mirror" | In-house | — | Necklace support and any generative feature not confirmed ([Business Standard, 2015](https://www.business-standard.com/article/news-ians/caratlane-launches-virtual-jewellery-try-on-app-115082000799_1.html)) [Snippet] |
| **Tanishq** | Trade listing says it works with try-on vendors | — | — | No primary source found for vendor or method |
| **Google Shopping try-on** | Generative | — | Free | **Accessories not supported**; tool does not guarantee fit ([help](https://support.google.com/googleshopping/answer/16253678?hl=en)). A [June 2026 news item](https://technology.inquirer.net/147179/you-can-now-try-on-clothes-and-accessories-virtually-with-google) says accessories are covered; the help page disagrees |
| **Google Doppl** | Generative app | — | — | **Shut down 30 Apr 2026** [Snippet] ([report](https://jetstream.blog/en/google-doppl-shut-down-end-of-april-2026/), [Engadget](https://www.engadget.com/2319181/google-products-services-discontinued-2026/)) |
| **Generative photo tools** (Botika, Photoroom, Claid, FormaNova, SellerPic, Jewelry Model AI) | Create catalogue photos on AI models | Product photo | Listed entry prices: Claid $9/month, FormaNova from $2, Photoroom from $9 ([list by FormaNova](https://github.com/formanova-ai/awesome-jewelry-ai)) | Third-party "best of" pages dominate; no independent test found |

- **How Snap makes a necklace hang** [Read]: a neck-attachment point follows body tracking; simple colliders for neck and chest stop the necklace sinking in; the back section is fixed and the front runs as a physics chain **anchored at both ends**; hanging stones are separate parts pinned at one point; an invisible body hides what goes behind the neck; optional hair segmentation draws hair on top. — [Lens Studio template](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on)
- **Known failures of generative tools**, from a rival tool's blog (no test data): changed chain length, pendant too low, a false symmetrical V, links vanishing into skin. It advises recording wearable length and pendant drop separately and adding a real worn photo of the same length as reference. — [Lustra, 27 Aug 2026](https://lustrastudio.co/blog/ai-necklace-try-on-chain-length-pendant-position-drape)

### Inferences
- "Inputs required" is the most honest signal in vendor material: Tangiblee and Camweara both ask for size; JewelTry also needs it. A single flat photo cannot supply it.
- Perfect Corp's API is the nearest commercial match to the team's exact input and output, so it is a useful outside baseline for a blind comparison, if sending the photos to a third party is acceptable. Its two-point placement input suggests even a mature vendor lets the caller correct placement.
- High Shopify ratings mostly reflect support and price, not realism.

### Gaps
- Perfect Corp's site timed out on every attempt, so all its details are from search snippets. Read the docs before relying on them.
- Picsart: no jewellery documentation found. "Caratera": nothing found under that name; it may be misspelt.
- No independent accuracy test, return-rate study or user-complaint body was found for any necklace try-on.

## B4. Lessons from eyewear, watch, ring and garment try-on

### Takeaway
Fields that needed correct size solved it with a known reference (card, iris, measured product), not by asking the model to guess.

### Cited Findings
- **Eyewear:** patents describe holding a credit-card-sized object at the forehead, and note that its distance and tilt cause scale error [Snippet]. — [US 12561928](https://patents.justia.com/patent/12561928)
- **Eyewear / face:** a FaceMesh study reports a mean pupil-distance error of 3.5 mm after calibration [Snippet]. — [IIUM study, 2026](https://irep.iium.edu.my/129759/7/129759_Canthus-scaled%20468-landmark%20FaceMesh%20framework.pdf)
- **Jewellery patent:** US 11630566 (granted 18 Apr 2023) has an administrator enter the item's height or width in mm and scales it against a sample ear height of 57.5 mm; it also covers contact and rotation by location on the ear. Listed as active. — [Google Patents](https://patents.google.com/patent/US11630566B2/en)
- **Ring:** scale = finger width ÷ ring width, uniform. — [Virtual Ring Try-On, Jun 2026](https://arxiv.org/html/2606.28792)
- **Garments:** newer benchmarks score separate criteria (identity, garment fidelity, background, physical logic) instead of one number. Tstars combines them with a geometric mean, VTEdit with the minimum. — [Tstars-Tryon](https://arxiv.org/html/2604.19748), [VTEdit-Bench](https://arxiv.org/html/2603.11734v2)

### Inferences
- Store with every necklace: wearable length, overall width when worn, drop at centre, pendant height, and piece counts per type. These are both the pipeline's inputs and the scoring targets.
- Because a necklace has no single "size" once worn, score width and drop separately. JewelTry's pendant-height measure alone would miss a necklace that is the right scale but hangs too low.

### Gaps
- No necklace patent describing neck-based scaling from one photo was found; the patent search was brief and is not a freedom-to-operate check.
- Watch try-on: nothing with measured accuracy found.
