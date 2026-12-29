# Robustness and Compositing for Necklace Try-On on Real Portraits

Checked 26 Dec 2026. Evidence labels: **[claim]** = the authors or vendor say so about their own work; **[audit]** = measured by someone evaluating other people's models; **[code]** = read directly in source code; **[community]** = user or blog report, not measured. "Fits T4" means a published memory figure or file size is under 15 GB; nothing was run for these notes, so all fits are unverified on the actual card. Licence notes are a reading of the published text, not legal advice.

## 1. Occlusion by hair and clothing

### Takeaway
The standard answer in AR products is an explicit layer order: body mesh hides the back of the necklace, then segmented hair is drawn back over the top. Commercially usable tools for this exist and look small enough for a T4 (MediaPipe multiclass, Sapiens2-seg, SAM 2/3, BiRefNet matting, ViTMatte). No jewellery try-on paper found measures hair occlusion properly.

### Cited Findings

**How existing systems layer things**
- Snap's necklace template uses body tracking plus neck/chest colliders and a body occluder; a separate optional "hair occluder" camera uses 2D hair segmentation to draw longer hair over the necklace and hide protruding parts. An alternative example uses a full body mesh as the occluder. — [Snap Lens Studio necklace template](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on) (undated docs, read Dec 2026)
- Snap's example 3 anchors the necklace chain at both ends, collides it with neck/chest primitives, and leaves the back section as an unrigged mesh. — [Snap](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on)
- BytePlus reportedly supports hair and face occlusion by default for neck tracking, and needs at least two-thirds of the head plus the neck visible. Seen only in a search extract; the page needs JavaScript. — [BytePlus AR docs](https://docs.byteplus.com/en/docs/byteplus-ar/ar-try-on-features)
- Perfect Corp's necklace API reportedly accepts an optional neck occlusion mask from the caller. Search extract only; the page timed out. — [Perfect Corp API](https://docs.perfectcorp.com/reference/ai_necklace)
- JewelTry (15 Sep 2026; Qwen-Image-Edit-2511 plus LoRA) names hair and face-contour occlusion as a reason *earrings* remain hard; it reports no separate hair-over-necklace test. **[claim]** — [arXiv 2609.16626](https://arxiv.org/abs/2609.16626)
- "Shining Yourself" (CVPR 2025) predicts a *wearing mask* during denoising, because the mask of the worn piece differs from the mask of the product and cannot simply be segmented in advance. A text search of the paper found no discussion of hair. — [arXiv 2503.16065](https://arxiv.org/abs/2503.16065) (20 Mar 2025)
- JewelTry's authors found that segment-then-inpaint removal of jewellery often leaves residual shadows. This matters for testing on portraits where a necklace was removed first. **[claim]** — [arXiv 2609.16626](https://arxiv.org/abs/2609.16626)

**Segmentation and matting options**

| Tool (date) | What it gives | Memory evidence | Code licence | Weights licence | Commercial? |
|---|---|---|---|---|---|
| [MediaPipe multiclass selfie](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) ([card, 10 May 2023](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)) | background, hair, body-skin, face-skin, clothes, accessories; 256 or 512 px input | Mobile/real-time model | [Apache-2.0](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 per card | Yes |
| [Sapiens2-seg](https://huggingface.co/facebook/sapiens2-seg-1b) (Apr 2026) | 29 classes, 1024×768 input; [classes](https://github.com/facebookresearch/sapiens2/blob/main/docs/SEG.md) include Hair, Face_Neck, Torso, Upper_Clothing, Apparel | 0.4B / 0.8B / 1B / 5B parameters; no VRAM figure published | [Sapiens2 License](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) | same | Not limited to non-commercial, but see restrictions below |
| [Sapiens2-matting-1b](https://huggingface.co/facebook/sapiens2-matting-1b) (May 2026) | Whole-person soft alpha plus foreground colour; not hair-only | 1.46B parameters | same | same | same |
| [Sapiens v1](https://github.com/facebookresearch/sapiens) (2024) | 28-part segmentation | – | CC BY-NC 4.0 | not checked separately | No |
| [SAM 2](https://github.com/facebookresearch/sam2) (2024) | Click/box masks, no text prompts | – | Apache-2.0 | Repo licence is Apache-2.0; weight card not separately read | Yes |
| [SAM 3](https://github.com/facebookresearch/sam3) (Nov 2025) / [3.1](https://huggingface.co/facebook/sam3.1) (Mar 2026) | Text-prompted masks ("hair", "necklace") | 848M parameters; ~3.4 GB [checkpoint](https://huggingface.co/facebook/sam3) | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | same; gated download | Grant is not limited to non-commercial; trade and military limits |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) and [matting](https://huggingface.co/ZhengPeng7/BiRefNet-matting) / [HR-matting](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting) | Whole-subject soft alpha | 3.45 GB at 1024² FP16 on RTX 4090 **[claim]** | MIT | MIT; author says commercial use is fine though some training data is non-commercial | Yes, with that caveat |
| [BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2) (Nov 2026) | As above, faster | 3.2 GB standard, 2.0 GB lite at 1024² **[claim]** | MIT | MIT plus Meta's DINOv3 licence for the embedded backbone | Yes, subject to both |
| [ViTMatte](https://github.com/hustvl/ViTMatte) (2023) | Refines any mask + trimap into alpha: suits *hair-only* alpha | Small/base models; no figure found | MIT | [Apache-2.0](https://huggingface.co/hustvl/vitmatte-small-composition-1k) | Yes |
| [MatAnyone](https://github.com/pq-yang/MatAnyone) / [2](https://github.com/pq-yang/MatAnyone2) (2025) | Video human matting | Out of memory at 2160p on an A6000, per [SAM2Matting](https://arxiv.org/abs/2606.27339) | S-Lab 1.0 | card states no separate licence | No (non-commercial) |
| [SAM2Matting](https://github.com/FudanCVL/SAM2Matting) (Jun 2026) | Promptable matting; claims better hair detail than MatAnyone | ~3 GB at 720p, SAM2.1-T variant (A6000) **[claim]** | CC BY-NC 4.0 | – | No |
| [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing) | hair, neck, **necklace**, cloth classes | SegFormer-B5 | – | "non-commercial research and educational" | No |
| [face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch) (2019) | BiSeNet parser | small | MIT | Trained on [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), whose terms bar commercial use of images and "derived data" | Unclear; treat as risky |
| [SCHP](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing) (2019) | hair, clothes, body parts | small | MIT | weight/dataset terms not verified | Unclear |
| [segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes) | hair, upper-clothes, scarf; **no neck class** | small | – | Points to NVIDIA's SegFormer licence | Treat as no |

- Sapiens2 reports 79.5 mIoU (0.4B), 81.7 (1B), 82.5 (5B) on its own 5K test, against 58.2 for Sapiens-2B v1. The 0.4B model loses only about 2 points against the 1B. **[claim]** — [arXiv 2604.21681](https://arxiv.org/abs/2604.21681) (Apr 2026)
- Sapiens2's licence bars use for biometric processing, creating deepfakes or "misleading" content, and inferring sensitive personal information without consent; Meta may audit use. — [Sapiens2 LICENSE](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md)
- Growing/shrinking a mask uniformly does not capture flowing hair; the paper illustrates why a learned trimap is needed. **[claim]** — [SAM2Matting](https://arxiv.org/abs/2606.27339)
- **Segmentation is measurably worse on the darkest skin.** MediaPipe's own card, 512 px model: mean IoU 81.70 for tones 1–2, 82.17 for tone 4, but **71.86 for tones 9–10** (standard deviation 14.32). At 256 px: 77.22 against 68.25. Google says this is within its own fairness criterion. — [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)
- Microsoft's Hairmony paper says strand-based hair methods cannot yet represent short, frizzy, coily hair and gathered styles. That is about hair modelling, not segmentation. — [arXiv 2410.11528](https://arxiv.org/abs/2410.11528) (Oct 2024)
- Pixel-space matting models from Nov 2026 argue that VAE-based matting damages fine alpha detail. Code and licences not checked. — [X-Matte, 2611.33874](https://arxiv.org/abs/2611.33874); [2611.34929](https://arxiv.org/abs/2611.34929)

### Inferences
- Suggested order, bottom to top: original photo → contact shadow (on skin, and on cloth if the piece rests on it) → necklace → collar/clothing where it should cover → hair, using alpha from the **original** photo. Restoring original hair pixels last makes the hair edge real by construction.
- Do not use hair as a filter on the *difference mask*. Build a complete necklace layer first, then subtract hair alpha. That separates "hidden by hair" from "the detector missed it", which are currently indistinguishable.
- For necklace fragments split by hair: keep any fragment that lies on a curve fitted through the visible pieces, rather than only the largest connected component.
- Ends that stop in the open: a cheap test is that every visible chain end must touch hair, clothing, or the neck silhouette (Face_Neck/skin to background boundary). An end in open skin is a failure to reject or regenerate. This rule is mine, not from a source.
- Hair-only alpha path that appears commercially usable: Sapiens2-seg or SAM 3 "hair" mask → trimap → ViTMatte. BiRefNet and Sapiens2-matting give whole-person alpha, which finds the neck/background edge but not hair over skin.

### Gaps
- No paper found with a hair-over-necklace benchmark or success rate.
- No published T4 timings for SAM 3, Sapiens2 or ViTMatte.
- No pixel-level hair segmentation or matting benchmark broken down by hair texture *and* skin tone was found.

## 2. Varied skin tones, lighting and poses

### Takeaway
There is direct audit evidence that open image editors, including FLUX.2-dev, lighten skin during portrait edits, and more so for Indian and Black subjects. Pasting back only changed pixels limits this, but the pasted shadow and any skin seen through the chain can still carry the lighter tone. Two people cannot reveal it.

### Cited Findings

**Evidence of bias**
- An audit of 5,040 edits from 84 FairFace portraits, using FLUX.2-dev, Step1X-Edit-v1p2 and Qwen-Image-Edit-2511: **62–71% of outputs had lighter skin than the source**; 72–75% for Indian and Black portraits, 54% East Asian, 44% White. Race change reached 14% for Indian against 1% for White portraits. **[audit]** — [arXiv 2602.16149](https://arxiv.org/abs/2602.16149) (Feb 2026)
- In the same audit FLUX.2-dev had the highest mean skin-tone score (3.70, where 3 = no change) and race-change score (1.62). Adding observable appearance descriptions to the prompt reduced race change, mainly for darker-skinned groups. — [arXiv 2602.16149](https://arxiv.org/abs/2602.16149)
- Its limits: scores come from vision-language models, with human checks on 1,000 outputs; prompts were chosen to stress identity (occupations and similar), not accessories; Klein was not tested. — [arXiv 2602.16149](https://arxiv.org/abs/2602.16149)
- AfriVTON-Bench (2026, listed as under review) says garment try-on visibly shifts skin tone for Monk 7–8 subjects, missed by garment-only metrics. Only 15 person images, mostly Monk 7. **[audit, weak]** — [project page](https://dev-tyta.github.io/projects/afrivton.html)
- Photo-to-avatar pipelines show consistently higher colour error for darker skin; for one method the darkest class had almost 4× the error of the lightest. **[audit, adjacent field]** — [arXiv 2604.02055](https://arxiv.org/abs/2604.02055) (Apr 2026)
- VTBench (May 2025) argues most try-on test sets are indoor-only and miss real-world complexity. — [arXiv 2505.19571](https://arxiv.org/abs/2505.19571)

**Test-set ingredients**

| Source | Contents | Licence / consent | Usable here? |
|---|---|---|---|
| [FHIBE, Sony](https://fairnessbenchmark.ai.sony/data-card) (Nov 2025) | Card: 10,901 images, 2,056 people; consented, paid, revocable; skin-colour and hair labels; full-body plus face crops | Custom terms: evaluation only, for "research and commercial purposes"; no training except bias mitigation. **Image editing is a listed evaluation task** | **Best match.** Read the agreement before downloading. Other Sony material gives 10,318 images / 1,981 people, so versions differ |
| [MST-E, Google](https://research.google/blog/consensus-and-subjectivity-of-skin-tone-annotation-for-ml-fairness/) (May 2023) | 1,515 images, 31 videos, 19 people over all 10 Monk tones, varied lighting | Subjects consented; "research or human-annotator-training purposes only"; no ML training; images © TONL | Good for learning to label tones; try-on outputs are doubtful |
| [FFHQ](https://github.com/NVlabs/ffhq-dataset) (2019) | 70,000 faces | Dataset CC BY-NC-SA; per-image licences vary; scraped from Flickr | Non-commercial; no subject consent; tight face crops |
| [FairFace](https://github.com/joojs/fairface) | Race/gender/age-labelled faces | CC BY 4.0 | Used by the audit above; small face crops, poor for necklaces; no subject consent terms seen |
| [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) | Has necklace and neck masks | Non-commercial research only | Research only |
| [Unsplash](https://help.unsplash.com/en/articles/2612329-releases-and-trademark) | Real portraits | Copyright licence only; says recognisable people keep publicity rights and to ask contributors about releases | Private testing is lower risk than publishing; publishing a face wearing a product needs a release |

- Trained annotators from five regions agreed closely with Dr Monk's labels, including on poorly lit images, but the authors advise recording annotator disagreement and geography. — [arXiv 2305.09073](https://arxiv.org/abs/2305.09073); [Google blog](https://research.google/blog/consensus-and-subjectivity-of-skin-tone-annotation-for-ml-fairness/)
- The FLUX Kommunity licence (FLUX 3 Klein) forbids using outputs to improve a similar AI model and bars breaches of publicity or "digital replica" rights. Relevant if synthetic portraits are later used for training. — [licence text, mirrored](https://huggingface.co/unsloth/flux-3-image-klein-GGUF/blob/main/LICENSE.md)

### Inferences
- A useful minimum of about 30 portraits: 10 Monk tones × 3 people, spread over hair (up, down in front, coily/braided), neckline (bare, collar, high neck), light (soft front, hard side, warm indoor) and head turn (0°, ~30°). This is a design suggestion, not a statistically powered sample. Two seeds and 2–3 necklace types give 120–180 runs.
- Best consent route: photograph volunteers with a signed release covering AI editing and publication. Synthetic portraits are fine for breaking the pipeline but have their own skin and light biases, so report them separately.
- Measure per tone group: Lab ΔE and signed lightness change on skin just outside the necklace (raw generated crop *and* final composite), necklace mask completeness, invalid open ends, and pass rate. Signed lightness is what would reveal lightening.

### Gaps
- No skin-tone audit of any *jewellery* try-on system, nor of FLUX.2 Klein or FLUX 3 Klein.
- The full FHIBE agreement was not reachable (404 on the guessed address); wording above is from Sony's data card.
- The Monk scale site and Pexels licence could not be read (JavaScript / blocked).

## 3. Matching light and shadow

### Takeaway
No off-the-shelf model found is proven for a thin metal chain's contact shadow on skin. Shadow models are trained mostly on object-on-ground scenes, and most relighting weights are non-commercial or change the whole picture. The editor itself, given the crop as context, is still the most plausible source of shadow and reflections; FLUX-based composition papers support that direction but not for jewellery.

### Cited Findings

**Shadow and composition**
- [libcom](https://github.com/bcmi/libcom) (Apache-2.0 code, updated Dec 2026) bundles Poisson/alpha blending, colour transfer, harmonisation, shadow and reflection generation. Its newer Qwen-Image-2.1 option has a "keeplight" mode that leaves the object's lighting alone and adds only shadow/reflection. Weights carry their own base-model licences, not audited here.
- GPSDiffusion (CVPR 2025, MIT code) — the authors say performance is "unstable, so you need to generate multiple results and pick the most satisfactory one". Its DESOBAv2 set (21,575 images) is **outdoor** scenes. — [repo](https://github.com/bcmi/GPSDiffusion-Object-Shadow-Generation); [DESOBAv2](https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBAv2)
- iPAD (2 Dec 2026) jointly fixes appearance, light and shadow and beats GPSDiffusion locally (LRMSE 55.6 → 48.2 on BOS-free). Its own failure list — **ambiguous contact, ambiguous lighting, reflective or transparent objects** — describes jewellery well. **[claim]** — [arXiv 2612.03423](https://arxiv.org/abs/2612.03423)
- Paste2Place (6 Nov 2026) turns a pasted object into a lit, shadowed one while keeping the paste layout, in one step on **FLUX.2 Klein 9B**: 0.743 s on an H100 80 GB. Closest published match to "paste the real product, then fix its light". No code link was found in the paper; Klein 9B is non-commercial. **[claim]** — [arXiv 2611.09387](https://arxiv.org/abs/2611.09387)
- SHINE (ICLR 2026) shows FLUX already holds useful shadow/reflection priors, and proposes adaptive background blending because rectangular-mask blending leaves seams. Code is **non-commercial** (NTUitive licence). — [arXiv 2509.21278](https://arxiv.org/abs/2509.21278); [LICENSE](https://github.com/ZhumingLian/SHINE)
- Reflection generation for composites is new (2 Apr 2026) and concerns an object's reflection in the *scene*, not the scene reflected in metal. — [arXiv 2604.02168](https://arxiv.org/abs/2604.02168)

**Light estimation**
- DiffusionLight (Dec 2023) paints a chrome ball into the photo to recover lighting; about 30 min per image. Turbo (Jul 2025) cuts this to about 30 s "with minimal quality loss". **[claim]** — [arXiv 2507.01305](https://arxiv.org/abs/2507.01305)
- Licence: [code MIT](https://github.com/DiffusionLight/DiffusionLight-Turbo), [LoRA weights MIT](https://huggingface.co/DiffusionLight/TurboLoRA); it runs on SDXL, which has its own licence. T4 use is likely with half precision/offload but not verified.
- Google's dual-camera work reports better front-camera AR try-on rendering, "especially for reflective objects", by using front and rear cameras. That suggests one portrait lacks some of the light a shiny object reflects. — [Google Research](https://research.google/pubs/pub52179)

**Relighting**

| Model | Licence | Notes |
|---|---|---|
| [IC-Light v1](https://github.com/lllyasviel/IC-Light) (May 2024) | Apache-2.0; swap out the bundled non-commercial RMBG | SD1.5-based, so small; its older VAE preserves detail less well |
| [IC-Light v2](https://github.com/lllyasviel/IC-Light/discussions/98) (late 2024) | Author: non-commercial only; demo only, weights "may be released later" | FLUX-based; no official weights found |
| [LBM relighting](https://huggingface.co/jasperai/LBM_relighting) (Mar 2025) | CC BY-NC 4.0 code and weights | One-step; not commercial |
| [Qwen-Image-Edit-2509-Relight](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Relight) (Oct 2025) | Apache-2.0 LoRA | Community; large base model, needs heavy quantising for a T4 |
| [SwitchLight 3 / Beeble](https://digitalproduction.com/2025/11/11/beeble-launches-switchlight-3-0.md) (Nov 2025) | Proprietary | Paid; no open weights |
| [TrueRelight for FLUX 3 Klein](https://discuss.huggingface.co/t/truerelight-directional-physical-relighting-lora-for-flux-3-image-klein-16-step-distilled-open-weights-280-pair-dataset-interactive-space/191946) (late 2026) | Base is under the FLUX Kommunity licence; LoRA licence not verified | Community; only 280 training pairs |

- FusionRelight (Apr 2026) says diffusion-style portrait relighting can synthesise fine detail but is random and costly. — [arXiv 2604.23094](https://arxiv.org/abs/2604.23094)

**Harmonisation (colour fitting of the pasted layer)**
- [PCT-Net](https://github.com/rakutentech/PCT-Net-Image-Harmonization) (CVPR 2023): pixel-wise colour transforms at full resolution; repo is **MPL-2.0**, which permits commercial use with file-level source sharing. It changes colour only, so it cannot create shadows or new reflections.
- [Harmonizer](https://github.com/ZHKKKe/Harmonizer) (2022): **CC BY-NC-SA**, not commercial.
- DoveNet (2020): the [iHarmony4 repo](https://github.com/bcmi/Image-Harmonization-Dataset-iHarmony4) is MIT; largely superseded.
- Diffusion harmonisers face VAE reconstruction error that hurts fine detail; DiffHarmony adds a refinement stage because its first output is "potentially blurry". — [arXiv 2404.06139](https://arxiv.org/abs/2404.06139) (Apr 2024). [Region-to-Region](https://arxiv.org/abs/2508.09746) (Aug 2025) also names detail preservation as the problem.

### Inferences
- For a composited real product photo, a workable two-stage route is: (1) geometric paste of the real piece; (2) a low-change edit pass by the generator to add light and contact shadow; (3) take only *low-frequency* shading and the shadow from stage 2, and keep high-frequency detail from the product photo. Paste2Place supports the stage 1 → 2 idea; the frequency split is my suggestion and untested.
- Metal must reflect the portrait's surroundings, so colour matching alone will still look flat. Simple cues to test: move highlights to the side the face is lit from, warm the metal with skin tone near contact, vary brightness along the chain.
- A procedural shadow is a sensible baseline: offset the necklace mask along the face's light direction, use a tight dark core plus a wider faint blur, and *multiply* with skin (never paint grey). Scale strength with the portrait's own shadow softness (under chin and nose).
- Shadow masks need a lower threshold than the metal mask; one shared threshold will drop soft shadow or admit colour drift.

### Gaps
- No quantitative study of contact shadows from jewellery on skin, or of gemstone/metal highlights in try-on.
- No light-estimation accuracy figures on close portraits were found.
- No commercially licensed, T4-sized portrait relighting model with independent evidence was found.
- VRAM for GPSDiffusion, PCT-Net, iPAD and the relighting models was not published in the material read.

## 4. Blending the generated region back

### Takeaway
Drift has at least three separate causes: the pipeline resizing/cropping the input, VAE encode/decode, and the editor changing things it was not asked to. Each has a different fix. Keeping original pixels outside a mask, as now, is the only complete protection. Giving FLUX.2 Klein a mask during sampling is now supported and is worth testing against difference-mask extraction.

### Cited Findings

**A confirmed geometric cause [code]**
- Diffusers' `Flux2KleinPipeline` shrinks any input above 1024×1024 total area to that area, then floors width and height to a multiple of 16 and **centre-crops** the excess. — [pipeline source](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py), [image processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/image_processor.py) (main branch, 26 Dec 2026)
- Worked example (my arithmetic): a 1500×2000 crop becomes 886×1182, then is cropped to 880×1168. Stretching the result back to 1500×2000 gives about 0.7% horizontal and 1.2% vertical zoom, i.e. up to ~12 px error at top and bottom.

**Drift evidence**
- FLUX.2 Klein 9B, 50 successive "change nothing" turns: LPIPS 0.730 from the input for stock, 0.082 with Déjà-VAE. Fixing the VAE alone gave 0.705 and the editor-drift correction alone 0.763; **both were needed**. **[claim]** — [arXiv 2611.32501](https://arxiv.org/abs/2611.32501) (24 Nov 2026). This is multi-turn; a single pass will be far milder.
- Even keeping everything in latent space (no VAE round trip) gave 0.700, so the *editor*, not only the VAE, drifts. — [arXiv 2611.32501](https://arxiv.org/abs/2611.32501)
- Déjà-VAE needs no training and costs about 5% extra time per Klein turn (4.27 s against 4.05 s at 1024², A100). It can suppress global light/colour edits. No code link was found. — [arXiv 2611.32501](https://arxiv.org/abs/2611.32501)
- Single edits, **unedited region only** (GEdit-Bench, masks annotated by the authors): PSNR 24.2 dB FLUX.1 Kontext, 21.6 Step1X-Edit, 19.5 Qwen-Image-Edit; CoCoEdit training raises Kontext to 25.3. Better instruction-following tended to come with worse preservation. **[audit of baselines by a competing method]** — [arXiv 2602.14068](https://arxiv.org/abs/2602.14068) (Feb 2026)
- Klein edits drift warm; users say it happens at fp8 and fp16 alike. **[community, no numbers]** — [Color Anchor node page](https://comfy.icu/node/NunchakuKleinColorAnchor)
- Edits from Qwen-Image-Edit and Kontext may return "zoomed two percent, or nudged fifteen pixels left". **[community]** — [Pixel Drift Fix page](https://comfy.icu/node/RennartPixelDriftFix)

**Fixes for geometry and colour**
- That node aligns with SIFT keypoints and a RANSAC homography (5 px threshold) in OpenCV, no GPU. It resamples the whole frame and does not fix colour, so colour matching goes after it. — [Pixel Drift Fix page](https://comfy.icu/node/RennartPixelDriftFix). Its licence was not verified.
- [Klein 9B Consistency LoRA V2](https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency) (17 Apr 2026) claims to have "significantly resolved the color cast" and cut over-saturation. Card says Apache-2.0, but it is built on the non-commercial 9B. **[community, no metrics]**
- [color-matcher](https://github.com/hahnec/color-matcher) (Reinhard, MKL, histogram methods) is **GPL-3.0**. [ComfyUI-Image-Filters](https://github.com/spacepxl/ComfyUI-Image-Filters) is **MIT** and offers colour matching by overall mean or by blurred image (frequency separation), plus AdaIN matching and film grain. — repos above

**Mask-guided generation and stitching**

| Tool | What it does | Licence |
|---|---|---|
| [Flux2KleinInpaintPipeline](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/pipeline_flux2_klein_inpaint.py) (Diffusers) | Accepts image, soft mask, **reference image** and crop margin; restores original latents outside the mask every step; pastes the original back when a crop margin is set **[code]** | Diffusers is Apache-2.0; model licence separate |
| [Templates-Inpaint for Klein base 4B](https://huggingface.co/DiffSynth-Studio/Template-KleinBase4B-Inpaint) (Apr 2026) | Trained mask-conditioned inpainting add-on | Apache-2.0 weights and [code](https://github.com/modelscope/DiffSynth-Studio) |
| [LanPaint](https://github.com/scraed/LanPaint) | Training-free inpainting with a Klein example; README warns of glowing/broken mask edges on some ComfyUI versions; includes a pixel-exact blend node | GPL-3.0 |
| [Inpaint-CropAndStitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch) (updated Oct 2026) | Crops around mask, resizes, stitches; unmasked pixels never pass the VAE; blend width adjustable | GPL-3.0 |
| [Differential diffusion](https://github.com/exx8/differential-diffusion) ([paper](https://arxiv.org/abs/2306.00950), Jun 2023) | Per-pixel change strength via a grey mask | **No licence file found**, so do not copy that repo |

- Distilled Klein 9B: with an *empty* latent, denoise below ~0.85 gave artefacts and at 0.4 near-noise; starting from the VAE-encoded photo fixed it. **[community, one user]** — [HF discussion 36](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/discussions/36) (Apr 2026)
- AdaptEdit (Apr 2026) reports that editing transformers "consistently leak local edits into unrelated regions" because nothing tells them where to edit; region-aware adapters reduced it. **[claim]** — [arXiv 2604.23763](https://arxiv.org/abs/2604.23763)

**Model licences and high-resolution decoding**
- [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Jan 2026): Apache-2.0, ~13 GB VRAM per card → fits a T4, tightly. [Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B): FLUX Non-Commercial licence.
- FLUX 3 Image Klein (Oct 2026): 5.6B transformer; 4-bit file 3.93 GB. [Kommunity licence](https://huggingface.co/unsloth/flux-3-image-klein-GGUF/blob/main/LICENSE.md): commercial use of outputs if revenue incl. affiliates is under US$5M, with content filtering or output review, and AI disclosure where law requires. The text reads as allowing production use only to generate outputs; check before offering it as a hosted service. — [GGUF card](https://huggingface.co/unsloth/flux-3-image-klein-GGUF)
- [FLUX.2 small decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) (Apr 2026, Apache-2.0): ~1.4× less memory and faster, "minimal" quality loss **[claim]**. Useful for larger crops on a T4; it saves memory, it does not add detail.

**Grain and sharpness**
- Real camera pixels and generated pixels have "obvious discrepancies" in noise residual, strong enough for detectors to find inpainted regions. **[older GAN-era evidence]** — [arXiv 2106.01532](https://arxiv.org/abs/2106.01532) (2021)

### Inferences
- **Order of fixes:** (1) pre-size the crop so both sides are multiples of 16 and area ≤ 1024×1024, making the resize/crop step a no-op; (2) sub-pixel alignment using skin/hair/cloth features with the necklace excluded; (3) fit colour correction on a ring of unedited skin near the necklace, not the whole crop; (4) take the difference; (5) composite with soft alpha.
- Control run: "change nothing" through the same crop and settings. Its difference map gives the noise floor for that photo, a principled per-photo threshold in place of a fixed one, and a direct reading of skin lightening.
- Blending choice: **alpha compositing with a tight matte** suits thin metal. **Poisson** blending shifts interior colour to match the boundary and can tint gold/silver towards skin, so avoid it for metal. **Laplacian pyramid** suits the soft shadow layer and wide skin transitions; it risks haloes around thin chains. This follows from how the methods work, not from a jewellery comparison.
- Composite metal and shadow separately: metal as alpha-over, shadow as a multiply ratio (generated skin ÷ generated clean skin, blurred, capped at 1). The ratio carries darkening but not a warm cast or lightened skin tone.
- Grain: estimate noise from flat skin in the original, add matching luminance-dependent noise only to pasted pixels, and match blur to the photo's focus at neck depth. Do this before the final JPEG save, and save once.
- OpenCV and own code avoid the GPL terms on color-matcher, LanPaint and crop-and-stitch. Running GPL tools internally is generally different from distributing them; check if the product is shipped.

### Gaps
- No measured *single-pass* pixel shift, colour error or zoom for FLUX.2 Klein 4B or FLUX 3 Klein was found; Klein warmth is community-reported only.
- No head-to-head of masked inpainting against edit-then-difference for jewellery was found.
- No paper was found on grain matching specifically for generated inserts.
- FLUX 3 Klein's official card and any mask-inpainting support could not be verified (gated); the licence was read from a mirror.
- Whether the current pipeline uses Diffusers or ComfyUI affects the resize finding: the code evidence applies to Diffusers.

## 5. Overall priorities for the report writer

### Takeaway
Most of the known faults look like compositing and mask-logic faults that can be fixed without a new model. Light on real-product composites is the least solved area.

### Cited Findings
- Jewellery-specific models are not a shortcut to scale or preservation: on JVTO-Bench, JewelTry scored placement IoU 0.658 against 0.538 for OmniTry and 0.591 for a plain fine-tuned Qwen editor, and its authors say it "does not guarantee precise absolute scale control". **[claim]** — [arXiv 2609.16626](https://arxiv.org/abs/2609.16626)

### Inferences
- Suggested order by expected value for effort: (1) no-op-sized crops and a "change nothing" control; (2) separate necklace, shadow and hair layers with an open-end check; (3) ~30-portrait balanced set with per-tone results; (4) A/B test of Klein 4B masked inpainting with a reference image; (5) a relight pass for real-product composites.
- Steps 1–4 use tools that appear T4-sized if models are loaded one at a time. A larger rented GPU would mainly help with FLUX 3 Klein at full precision, Qwen-based relighting, or training.

### Gaps
- Every recommendation above needs checking on the project's own images; no source tested this exact pipeline.
