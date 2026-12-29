# Necklace drape, path, and passing the shape to an image generator

Research date: 26 Dec 2026. Source dates are in brackets. "Claims" = the source says it about itself. "Shown" = measured in a paper or stated in a licence/doc that was read directly. Nothing here was run or tested.

## 0. What is FLUX 3 Image Klein, and which shape controls does it support?

### Takeaway
It is a real Black Forest Labs (BFL) release (15 Oct 2026): 5.6B parameters, up to 10 reference images, boxes written into the prompt, LoRA training supported. BFL documents no depth, canny, pose, sketch or mask control for it. No third-party control adapter was found either.

### Cited Findings

**Identity and variants**
- Released 15 Oct 2026; 5.6B parameters (text encoder not counted); text-to-image, editing, multi-reference. The page does not mention depth, canny, pose or sketch control — [BFL blog](https://bfl.ai/blog/flux-3-image-klein) [Oct 2026]
- Distilled: 16 steps, no CFG. Base: 50 steps, for fine-tuning and LoRA. Both list 10 references and bounding boxes — [BFL GitHub README](https://github.com/black-forest-labs/flux-3-image-klein) [2026]
- BFL says not to use the model without its prompt upsampler, a separate 9B vision-language model (Apache 2.0): "a prompt sent as typed gives noticeably weaker results". An external vision-language model with BFL's published system prompts can replace it — [README](https://github.com/black-forest-labs/flux-3-image-klein)
- BFL claims +91 Elo text-to-image and +70 Elo editing over FLUX.2 klein 9B. These are internal evaluations; no independent benchmark was found — [BFL blog](https://bfl.ai/blog/flux-3-image-klein)

**Bounding boxes**
- Two scales are documented, and they differ by layer:
  - `boxes` argument (reference CLI and Diffusers): `[y_min, x_min, y_max, x_max]` in **0-1** — [README](https://github.com/black-forest-labs/flux-3-image-klein), [Diffusers docs](https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/flux3.md)
  - Inside the prompt text the model sees: a caption with `<id>` tags plus a JSON list, integers **0-1000**, y first — [Hugging Face blog](https://huggingface.co/blog/flux-3), [BFL box guide for FLUX 3 Image](https://docs.bfl.ml/flux_3/flux3_image_bounding_boxes)
- Edit rows take `from`, `src_bbox`, `tgt_bbox`. `from` can be `ref_image_0`, `ref_image_1`, etc., so a row can say "take this region of the product photo, put it here". `null`/`"target"` creates a new element — [BFL box guide](https://docs.bfl.ml/flux_3/flux3_image_bounding_boxes), [Diffusers docs](https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/flux3.md)
- Boxes are rectangles only. No polygon, curve or path field appears in any of these docs (same sources)

**Reference images**
- A single reference keeps its size (reduced only above 4 MP). With several references, each is fitted under **1 MP**, and output defaults to the first one's size — [Diffusers docs](https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/flux3.md)
- A 1024x1024 reference roughly doubles generation time — [Hugging Face blog](https://huggingface.co/blog/flux-3)

**Masks**
- Painted masks are documented for **FLUX 3.1 Image** (API). Black areas are locked pixel-identical, white can change, and grey alpha-blends the two — [BFL FLUX 3.1 edit docs](https://docs.bfl.ml/flux_3_1/flux31_image_edit)
- No mask input for Klein was found in the BFL page, README or Diffusers docs

**Control adapters: search result**
- Hugging Face lists 48 adapters tagged to the two Klein checkpoints (34 on Base, 14 on distilled). By name they are style, speed, camera-angle, outpaint, restore, relight and identity LoRAs. None is named depth, canny, pose, sketch or scribble — [Base adapters](https://huggingface.co/models?other=base_model:adapter:black-forest-labs/flux-3-image-klein-base), [distilled adapters](https://huggingface.co/models?other=base_model:adapter:black-forest-labs/flux-3-image-klein) [checked 26 Dec 2026]
- A ComfyUI node pack for Klein has slots for "wearable jewelry" and a "pose reference". It combines reference images into the conditioning; no evaluation is given — [F3K Fashion Atelier](https://github.com/Rimor-dev/F3K_Fashion_Atelier) [Nov 2026, MIT]

**LoRA training**
- Train on Base; it can run on distilled at LoRA scale about 0.75. BFL's example: rank 32, 4000 steps, about 4.5 h on one GPU — [BFL Klein docs](https://docs.bfl.ml/flux_3/flux3_image_klein)
- BFL's guide asks for **at least 24 GB VRAM** — [BFL LoRA guide](https://docs.bfl.ml/flux_3/flux3_image_klein_lora_guide)
- Diffusers ships an image-editing LoRA script that trains on (reference, target, instruction) triplets. This is the format a "guide image in, photo out" LoRA would need — [Hugging Face blog](https://huggingface.co/blog/flux-3)

**Memory**
- INT8 build runs on 8 GB RTX cards in ComfyUI. FP8 needs Ada or newer; NVFP4 needs Blackwell; older cards should use INT8 — [README](https://github.com/black-forest-labs/flux-3-image-klein)
- BFL's own CLI peaks at 25-31 GB without the upsampler — [README](https://github.com/black-forest-labs/flux-3-image-klein)
- In bf16, everything is about 39 GB of weights, or about 20 GB without the upsampler; component offload is supported — [Diffusers docs](https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/flux3.md)

**Licence: FLUX Kommunity License v1.0** (read from an ungated mirror that ships the file; the official copy is gated) — [mirror](https://huggingface.co/unsloth/flux-3-image-klein-FP8/blob/main/LICENSE.md), [official, gated](https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md)
- **Commercial use allowed** if you plus affiliates have gross annualised revenue under US$5M. This covers production use to generate outputs. Above that, a paid licence is needed
- Commercial users must run content filters or review outputs, and disclose AI generation where law requires
- LoRAs and fine-tunes count as Derivatives under the same terms
- "Biometric processing" is on the restricted-use list

### Inferences
- A box fixes extent, not shape, so the observed "size works, curve does not" matches how the control is defined. It is not a prompting mistake.
- The only documented route for a curve into Klein is as **pixels in a reference image** (a drawn path, a rough composite, or a rendered proxy). BFL does not promise Klein will follow such a guide; a small LoRA may be needed.
- INT8 inference should fit a 15 GB T4, with the upsampler run separately or replaced. T4 is older than the RTX 30 cards BFL names, so speed is unproven. LoRA training needs the rented GPU.

### Gaps
- No independent test of Klein following a sketch, depth map or drawn curve was found.
- Untagged or private control adapters could exist and be missed by the tag search.

## 1. 3D and physics: body mesh from one photo, then a simulated chain

### Takeaway
All the parts exist with permissive licences and small memory needs. No published necklace simulation or necklace reconstruction was found, and nobody appears to have measured collarbone accuracy in one-photo body meshes.

### Cited Findings

**Body and head meshes**

| Model | Licence (read on repo/licence page) | Commercial? | T4 (15 GB)? |
|---|---|---|---|
| SAM 3D Body (Nov 2025) | [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE) | Yes: royalty-free, no revenue cap; military, weapons and similar uses barred | Yes with offload, see below |
| Anny (Nov 2025; v0.6.2 Oct 2026) | [Apache 2.0 code, CC0 MakeHuman assets](https://github.com/naver/anny) | Yes, but its optional `smplx` topology is non-commercial | It is a body model, not a photo fitter |
| GNM Head (Google, v4) | [Apache 2.0](https://huggingface.co/google/gnm-v4) | Yes; covers "cranial, facial, and neck" skin | Body model, not a fitter |
| FLAME 2023 **Open** (Nov 2025) | [CC-BY-4.0](https://flame.is.tue.mpg.de/) | Yes with attribution; earlier versions are non-commercial | Head model |
| SMPL-X | [Non-commercial](https://smpl-x.is.tue.mpg.de/modellicense.html) | No; commercial licence sold separately. Also bars training networks for commercial use | n/a |
| NLF | ["noncommercial research use"](https://github.com/isarandi/nlf) | No | not checked |
| Multi-HMR | Not confirmed | Unknown | not checked |

- SAM 3D Body memory: a community pull request with CPU offload reports peak VRAM of about **6.5 GB, tested on Kaggle T4 x2 with 32 GB RAM**. User-reported, not an official figure — [PR #130](https://github.com/facebookresearch/sam-3d-body/pull/130)
- ComfyUI has built-in SAM 3D Body nodes and a workflow template — [ComfyUI docs](https://docs.comfy.org/tutorials/utility/sam3d-body)
- The authors report clear advantages over prior methods on truncated people, which matters for portraits — [SAM 3D Body paper](https://arxiv.org/abs/2602.15989) [Feb 2026, CVPR 2026]

**Neck and collarbone accuracy**
- "Neck", "shoulder" and "collarbone" returned no hits in a text search of the SAM 3D Body paper — [paper](https://arxiv.org/pdf/2602.15989)
- A critique says its body model has only 20 body-shape components and "struggles to reconstruct detailed anthropometric deviations", pulling unusual bodies towards an average shape. Qualitative, no neck figures — [Investigating Anthropometric Fidelity](https://arxiv.org/html/2601.06035v1) [Jan 2026]
- Best current single-photo circumference error is about 27-30 mm for chest, waist and hip. Neck is not covered — [ProMA](https://arxiv.org/abs/2612.36599) [Dec 2026]

**Rod, rope and chain solvers**
- **Newton** (Apache 2.0, NVIDIA/DeepMind/Disney, Linux Foundation): `add_rod` builds a rod from capsules with stretch, shear, bend and twist stiffness; has cable examples; runs on CPU or NVIDIA Turing and newer (T4 is Turing). GPU mode needs driver R580+ (CUDA 13) — [README](https://github.com/newton-physics/newton), [API](https://newton-physics.github.io/newton/latest/api/_generated/newton.ModelBuilder.html)
- **MuJoCo 4.0** (Apache 2.0, Nov 2026) **removed** the `cable` plugin and `composite`. Use 1D `flexcomp` with elasticity, pinned ends and inextensible edges. Older rope tutorials no longer apply — [changelog](https://github.com/google-deepmind/mujoco/blob/main/doc/changelog.rst)
- **dismech-newton**: discrete elastic rods with rod-to-shape contact and friction, but **GPL v3** — [PyPI](https://pypi.org/project/dismech-newton/0.1.0.post3/) [2026; seen in search result only]
- Theory: the hanging chain has been formalised on curved surfaces, including the fixed-length (inextensible) case — [Catenaries in Riemannian surfaces](https://arxiv.org/abs/2306.04013) [2023]

**Published necklace work**
- arXiv searches for "necklace" in the graphics category, and "jewelry" with "reconstruction", returned nothing relevant — [arXiv](https://arxiv.org/search/) [checked 26 Dec 2026]
- Commercial photo-to-3D tools exist. One vendor's own page warns that the back of the pendant and full chain are not visible in a photo — [MakeIt3D](https://makeit3d.app/m/Tw4J3E8NT7It); another suggests generating the pendant and finishing the chain in CAD — [Meshy](https://www.meshy.ai/use-cases/jewelry-design). Vendor pages, not evidence of quality

### Inferences
- **Thin chain with heavy pendant:** a full simulator is probably unnecessary. A fixed-length string resting on a neck/chest surface with a weight at the lowest point can be solved on a CPU in a few lines of position-based dynamics. Off the skin, a heavy pendant pulls the lower chain towards a V rather than a smooth U.
- **Wide semi-stiff collar:** a chain model is the wrong model. It behaves more like a shaped band whose own curve is fixed, so it needs a 3D pose (tilt, wrap, perspective) plus a small bend, with the hanging clusters following gravity.
- One portrait gives no absolute scale, so chain length in millimetres needs an assumed neck width or shoulder width, or a user input.
- Mesh error of a centimetre or more would not ruin the overall U/V curve, but would misplace contact over the collarbones. Treat a mesh as a source of curve, tilt and occlusion, not of fine contact.

### Gaps
- No neck or collarbone error figure for any one-photo mesh method. A CVPR 2025 paper on body measurement may have scan-based neck results, but the PDF was blocked.
- Multi-HMR licence and FLAME-based neck accuracy were not verified. Blender and Taichi were not researched in depth.

## 2. Landmark-based placement in existing try-on systems

### Takeaway
Common practice is simple: anchor to one neck point (or the shoulder midpoint), scale by shoulder or neck width, and let an artist's 3D model supply the curve. The curve is rarely computed. Only Snap publishes a detailed method.

### Cited Findings
- **Snap Lens Studio** [docs read Dec 2026] — [Necklace Try-On](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on)
  - Recommended: attach to a single smoothed neck point; the script adds neck and chest colliders plus body occlusion
  - Dangling: only the *front* section gets chain physics, with both ends anchored; the back section is not rigged
  - Alternative: pin the necklace to a body mesh so it follows body contours; Snap says this is harder to combine with physics
  - Models are shaped in advance against Snap's reference body meshes; hair is composited over the necklace using segmentation
- **Perfect Corp**: marketing claims real-time neck and clavicle tracking — [product page, via search result](https://www.perfectcorp.com/business/products/ai-virtual-necklace). Its 2D API asks for a **front-facing image of the necklace as worn, background removed**, long side up to 4096 px — [API reference, via search result](https://docs.perfectcorp.com/reference/ai_necklace). Neither page could be opened directly
- **Banuba** lists necklaces, chokers and pendants as supported — [product page, via search result](https://banuba.com/virtual-try-on-jewelry). The jewellery tutorial opened did not describe necklace attachment or physics — [tutorial](https://docs.banuba.com/face-ar-sdk/effect_constructor/tutorials/jewelry_tutorial)
- **Academic system** (Unity + OpenCV): necklace position from shoulder landmarks, scale from shoulder distance, plus smoothing. Authors list lighting, camera angle and missing depth as sources of placement error — [IJMSIT 10(1)](https://dergipark.org.tr/en/download/article-file/6026361) [Jun 2026]
- **Open-source examples**: one web project anchors to chin landmarks 132, 152 and 361 with neck-width scaling; it reports jitter and drift, and keeps manual per-item offsets — [project page](https://neeleshyadav.in/projects/jewelry-tryon) [2026]. Jewellery try-on repos on GitHub are small; the most-starred found has 27 stars and dates from 2023 — [ARJewelBox](https://github.com/AsutoshPati/ARJewelBox)
- **Patent US 11,630,566** (granted Apr 2023, listed as active): describes using necklace length and a sizing chart to set the drop, and asking the user for neck size — [Google Patents](https://patents.google.com/patent/US11630566B2/en). The claims were not fully reviewed; this is not a legal opinion

### Inferences
- Perfect Corp's request for an "as worn" product image suggests that even a commercial 2D system avoids computing the drape from a flat photo.
- Snap's split (fixed back, simulated front, two anchors) is a good template: choose two points where the necklace disappears behind the neck, then solve only the visible front.
- MediaPipe Pose gives shoulders but no neck-base or collarbone points, so those must come from a mesh, segmentation or an estimate.

### Gaps
- No published accuracy figure for necklace placement in any SDK or paper.
- DeepAR: nothing found. BytePlus necklace docs exist but the page text did not load.

## 3. Shape guides for diffusion models

### Takeaway
Shape guides matter, and the best jewellery evidence says so directly. For FLUX.2 Klein there are community depth, canny and pose LoRAs; for FLUX 3 Image Klein there are none. The strongest off-the-shelf, commercially usable alternative is Qwen-Image-Edit-2509/2511.

### Cited Findings

**Does giving the shape help?**
- **Shown for jewellery:** "Shining Yourself" compared guide shapes. A plain box raised wearing-pattern errors; a rotated box helped a little; a convex hull kept more structure; the exact wearing mask gave the best result. The authors call necklaces the hardest category — [paper, supplementary 6](https://arxiv.org/pdf/2503.16065) [Mar 2025]. Uses SD 1.5; the comparison is visual
- **Shown for sketches:** SI-Edit says words cannot specify "exact curvature". It overlays the sketch on the source image and gives both the same position encoding to limit drift, using a rank-256 LoRA on FLUX.1 Kontext — [paper](https://arxiv.org/abs/2608.09097) [Aug 2026, ACM MM 2026]. Data and code are stated as released; the link was not confirmed

**Can an edit model follow marks drawn on the photo without training?**
- **Partly.** Scores on the VIBE benchmark for scribble-marked edits (0-100, judged by an AI model) — [Rethinking Scribble-Guided Editing, Table 4](https://arxiv.org/pdf/2605.25568) [May 2026]:

| Model | Add an object | Average of 4 tasks |
|---|---|---|
| Qwen-Image-Edit-2511, unmodified | 86.7 | 63.3 |
| Qwen-Image-Edit-2509 | 55.3 | 28.6 |
| FLUX.2 dev | 64.6 | 33.1 |
| Authors' rank-32 LoRA on 2511 | 90.7 | 89.2 |

- Most marks are regions or arrows, so this tests *where*, not *what curve*. Klein was not tested. The authors pasted the scribble onto the input image, with no architecture change (same source)

**FLUX.2 Klein (4B: Apache 2.0; 9B: non-commercial)** — [4B card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [BFL overview](https://docs.bfl.ml/flux_2/flux2_overview)
- 4B needs about 13 GB VRAM (BFL's figure), tight on a T4. LoRA training: 12 GB+ for 4B, 22 GB for 9B — [BFL training docs](https://docs.bfl.ml/flux_2/flux2_klein_training)
- **RefControl LoRAs** (control map first, reference second; strength 0.8-1.0): depth for 4B and 9B; pose, canny and normals for 9B. Trained mainly on people. Evidence is example images only — [repo](https://github.com/thedeoxen/refcontrol), [4B depth](https://huggingface.co/thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora) [May-Jun 2026]. LoRAs are marked Apache 2.0, but the 9B base stays **non-commercial**
- **Sketch-to-image LoRA for 4B**, by the AI Toolkit author, made while filming a tutorial on training control LoRAs — [card](https://huggingface.co/ostris/sketch_to_image_klein_4b) [Mar 2026, Apache 2.0]
- **DiffSynth ControlNet for 4B**: Apache 2.0, but 40 GB VRAM, or 24 GB with memory management, so **not T4** — [card](https://huggingface.co/DiffSynth-Studio/Template-KleinBase4B-ControlNet) [Apr 2026]
- One user found Klein copies an OpenPose reference accurately without any adapter, but with broken proportions and rough output — [blog](https://note.com/blackcat9627/n/n00b6d520bba8?hl=en) [Feb 2026, anecdotal]

**Other model families**

| Option | Shape inputs | Commercial? | T4? |
|---|---|---|---|
| [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) (Sep 2025) | "Native Support for ControlNet": depth, edge, keypoint maps; 1-3 images | Yes, Apache 2.0 | Only quantised with offload; not verified |
| [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Dec 2025) | Successor; claims less drift and better geometric reasoning | Yes, Apache 2.0 | Same; [GGUF builds](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF) exist |
| [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Sep 2026), 7B | Edits via circles, painted annotations or masks; 10 references | **No**, research licence | Not verified |
| [Qwen-Image-2.1 Union ControlNet](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union) (Sep 2026) | 8 controls incl. scribble and lineart; control + inpaint together | **No**, research licence | 7 GB on top of base |
| [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) + [Union ControlNet 2.1](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1) | Canny, depth, pose, HED, scribble, grey | Yes, Apache 2.0 | Card says it fits 16 GB cards; lite ControlNet is 1.9 GB |
| [FLUX.2 dev Union ControlNet](https://huggingface.co/alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union) | Canny, depth, pose, scribble, inpaint; strength 0.65-0.80 | **No** | Not verified; dev is far larger than Klein |
| FLUX.1 [Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), [Depth](https://huggingface.co/black-forest-labs/FLUX.1-Depth-dev), [Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) dev | Mask; depth; reference | **No** without a paid licence | Not checked |

- Z-Image-Turbo is text-to-image. Its card still lists Z-Image-Edit as "to be released", so it cannot take the product photo as a reference — [card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
- The FLUX.2 dev ControlNet authors say a ControlNet follows guides "more reliably" than passing the guide as an edit reference, which sometimes "fails to follow the control images". A claim by the adapter's makers, but relevant to Klein — [card](https://huggingface.co/alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union)

**Depth from a coarse proxy**
- Depth-to-RGB first predicts depth for the *finished* scene, then renders RGB with that depth fixed. Reports 43.7% lower depth error on unseen categories than a matched RGB-only baseline — [paper](https://arxiv.org/abs/2610.09125) [Oct 2026]. The authors' own results; code and licence not checked

### Inferences
- "Model draws first, then place the photo along its path" is a two-stage geometry-then-appearance method, the same idea as Depth-to-RGB. The likely improvement is to add a final low-strength pass over the composite to fix lighting, contact shadows and occlusion.
- For a thin chain, depth is a weak guide: a chain a few millimetres thick barely shows in a depth map. A drawn centreline or edge map should suit it better. For the thick collar, depth or a rendered proxy carries useful tilt and wrap.
- Cheapest test on the current setup, in order: (1) rough warped composite as the image to edit, prompt "make this look worn", with a keep-in-place box; (2) portrait with the computed curve drawn in a bright colour, plus product photo; (3) the same with Qwen-Image-Edit-2511; (4) only then train a "curve + product → worn" LoRA.

### Gaps
- No test of any guide type on necklaces with Klein, FLUX.2 or Qwen was found.
- Actual T4 memory and speed for Qwen-Image-Edit were not verified.

## 4. Learned placement and jewellery-specific models

### Takeaway
Two papers target jewellery try-on directly. Neither predicts an explicit curve, and no usable weights were found for either. OmniTry has weights but a licensing problem.

### Cited Findings
- **JewelTry** [15 Sep 2026] — [paper](https://arxiv.org/abs/2609.16626)
  - Mask-free LoRA (rank 16) on Qwen-Image-Edit-2511. Product size in inches enters as a learned token. No explicit placement or drape step is described
  - Data: 23,662 training triplets, 4,586 of them necklaces. Training: 8 H200 GPUs, 200k iterations
  - Overlap with the true jewellery position (IoU): JewelTry 0.66, plain fine-tune 0.59, OmniTry 0.54, untuned Qwen-Image-Edit 0.47, Insert Anything 0.41, Any2AnyTryon 0.14. All categories pooled; authors' own benchmark. Insert Anything was given a deliberately enlarged box
  - Stated limits: size control is relative, not absolute; extreme sizes fail; results vary between runs
  - No code or weights link was found in the text read
- **Shining Yourself** [Mar 2025] — [paper](https://arxiv.org/abs/2503.16065): predicts the wearing mask from a rough box while denoising, i.e. a learned box-to-shape step. About 64k triplets, SD 1.5. No code or licence seen
- **OmniTry** [Aug 2025, NeurIPS 2025] — [paper](https://arxiv.org/abs/2508.13632): no location input; the model learns where objects go. Results are not broken out for necklaces. The weights repo is marked [Apache 2.0](https://huggingface.co/Kunbyte/OmniTry), but it runs on [FLUX.1 Fill dev](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), which is **non-commercial**
- **InsertFuse** [Aug 2026] — [paper](https://arxiv.org/abs/2608.06490): Qwen-Image-Edit-2511 LoRA with a separate "accessory" expert and geometry cues taken from a mask. Code availability not confirmed
- **Insert Anything** [2025, AAAI 2026]: mask-guided insertion; a quantised demo supports 10 GB VRAM — [repo](https://github.com/song-wensong/insert-anything). Licence not verified
- **General object placement**: HiddenObjects learned box priors from 27M annotations — [paper](https://arxiv.org/abs/2604.10675) [2026; seen in search result only]. Its output is a box, not a curve
- **Garment try-on LoRA for FLUX.2 Klein 9B** (clothes only) shows the base can be adapted to try-on — [fal](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora) [Feb 2026]; the 9B base is non-commercial

### Inferences
- The gap between untuned Qwen (0.47) and a plain LoRA fine-tune (0.59) suggests jewellery data helps placement more than model choice alone. JewelTry's extra modules add a further 0.07.
- Box predictors do not solve this problem, because the box is already available and the curve is what is missing.
- A learned curve predictor (keypoints along the necklace centreline) looks feasible: worn-necklace photos can be segmented to get training curves. No one appears to have published this.

### Gaps
- No model that predicts a necklace centreline, keypoints or drape was found.
- No necklace-only numbers were readable from JewelTry (they are in a chart).

## 5. Choosing a method (synthesis)

### Takeaway
Compute the path with a light geometric model, treat the two necklace types differently, and pass the shape as an image. The curve calculation is the easy part; whether Klein obeys a drawn guide is the main unknown and should be tested first.

### Cited Findings
- Supporting facts are cited above: exact shape beats a box ([Shining Yourself](https://arxiv.org/pdf/2503.16065)); Klein has boxes and references only ([BFL](https://docs.bfl.ml/flux_3/flux3_image_klein)); two anchors with a simulated front ([Snap](https://developers.snap.com/lens-studio/references/templates/object/Try-On/necklace-try-on)); SAM 3D Body reported at about 6.5 GB on Kaggle T4 ([PR #130](https://github.com/facebookresearch/sam-3d-body/pull/130))

### Inferences

| Path source | Strength | Weakness | Best for |
|---|---|---|---|
| Let the model draw first, extract its path | No 3D needed; already worked once | Drawn path may be wrong; only one image tested | Baseline |
| 2D curve from landmarks (two anchors, drop length, U or V) | CPU only, no licence issue, easy to adjust | Ignores tilt and collarbones | Thin chain, frontal portraits |
| SAM 3D Body mesh + fixed-length string | Handles turned heads, gives occlusion and depth | Collarbone accuracy unknown | Thin chain, angled portraits |
| SAM 3D Body mesh + posed rigid band | Gives perspective and wrap | Needs a rough 3D shape for the collar | Wide collar |
| Full rod simulation (Newton, MuJoCo) | Physical bending and contact | More set-up; still limited by mesh error | Only if simpler options fail |

- Licence-clean stack for a business under US$5M revenue: SAM 3D Body or Anny, own string solver or Newton, and FLUX 3 Image Klein. Above that: swap Klein for FLUX.2 Klein **4B** or Qwen-Image-Edit-2511 (both Apache 2.0).
- Avoid for commercial use: SMPL-X, NLF, FLUX.2 Klein 9B, FLUX.2 dev, FLUX.1 dev tools, Qwen-Image-2.1.

### Gaps
- All rankings in this section are judgement, not measured results.
