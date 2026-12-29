# Keeping an intricate necklace's exact design when an image model puts it on a person

Research date: 26 Dec 2026. "Claimed" = reported by the method's own authors or vendor. "Independent" = measured by someone else. No source found measures piece count, stone count or engraving accuracy on necklaces, so every fidelity number below is a proxy (DINO, CLIP, keypoints, pixel error). Licence entries were read from the Hugging Face (HF) card metadata or repo licence on 26 Dec 2026 unless marked otherwise. Not legal advice.

## 1. Which insertion / try-on / editing models keep jewellery detail, and can they be used?

### Takeaway
Jewellery-specific tests exist (JewelTry, Sept 2026; Shining Yourself, CVPR 2025; OmniTry, Aug 2025), and in the best of them the open zero-shot models lose jewellery structure or disturb the person. The strongest jewellery model (JewelTry) has no confirmed code or weights. No openly downloadable model was found that is shown to keep exact counts.

### Cited Findings

**Jewellery benchmark, the most relevant evidence (JewelTry / JVTO-Bench, Amazon + ANU, 15 Sep 2026)**
- 375 test samples: 59 rings, 104 earrings, 106 necklaces, 106 bracelets. Training split 23,662, including 4,586 necklaces. Source listings come from the UK, US and India. — [arXiv 2609.16626](https://arxiv.org/abs/2609.16626)
- Results on JVTO-Bench, all four categories pooled. The authors ran the baselines, so this is independent for the baselines and claimed for JewelTry — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626):

| Model | Setup | DINO vs reference | DINO vs real worn photo | CLIP vs real worn photo | Placement IoU | Scale error (lower better) | Background SSIM |
|---|---|---|---|---|---|---|---|
| Real worn photo | - | 0.567 | - | - | - | - | - |
| Qwen-Image-Edit-2511 | zero-shot | 0.617 | 0.749 | 0.891 | 0.469 | 0.263 | 0.805 |
| OmniTry | zero-shot | 0.563 | 0.761 | 0.899 | 0.538 | 0.256 | 0.879 |
| Any2AnyTryon | zero-shot | 0.511 | 0.457 | 0.785 | 0.136 | 1.158 | 0.544 |
| Insert Anything | zero-shot, mask given | 0.579 | 0.660 | 0.868 | 0.409 | 0.397 | 0.869 |
| Qwen-Image-Edit-2511 + plain LoRA on 23k triplets | trained | 0.525 | 0.759 | 0.898 | 0.591 | 0.208 | 0.867 |
| JewelTry (Qwen-Image-Edit-2511 + LoRA + attention changes) | trained | 0.565 | 0.792 | 0.914 | 0.658 | 0.169 | 0.873 |

- The real worn photo scores only 0.567 against its own product photo. The authors warn that higher values can mean near-direct copying rather than realistic re-rendering. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)
- Authors' qualitative reading: OmniTry and the plain Qwen LoRA "tend to lose jewelry details and structural consistency"; Insert Anything preserves the object relatively well but integrates poorly with the body. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)
- The paper names a cause, "condition collapse": noisy image tokens overwrite the reference tokens during attention. Blocking that direction raised DINO vs reference from 0.525 to 0.559. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)
- Training used rank-16 LoRA, 8 H200 GPUs, 200k iterations, batch 8. No code or weights statement was found in the paper. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)

**Other jewellery work**
- Shining Yourself (CVPR 2025): SD 1.5 base, about 64k triplets split across bracelets, rings, earrings, necklaces. Pooled DINO 74.5 vs AnyDoor 67.2, IDM-VTON 65.0, Paint-by-Example 64.8 (all retrained on the authors' data; claimed). Necklaces are called the hardest category; no necklace-only numbers. — [arXiv 2503.16065](https://arxiv.org/html/2503.16065v1)
- JewelTry's authors excluded Shining Yourself and Sparkling Together (ICASSP 2026, multi-accessory) because training data and implementation details were not public. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)
- OmniTry (NeurIPS 2025): 51,195 paired samples over 12 wearable classes; authors say object consistency sometimes fails. Pooled M-DINO 0.616; no necklace-only score. — [arXiv 2508.13632](https://arxiv.org/html/2508.13632v1)
- OmniTry needs "at least 28GB of VRAM" in bf16. — [GitHub](https://github.com/Kunbyte-AI/OmniTry). A third-party container claims a 12 GB minimum, unverified. — [Docker Hub](https://hub.docker.com/r/gemneye/omnitry-runpod)

**General product-insertion evidence (not jewellery)**
- HiFi-Inpaint (CVPR 2026) test on 1,000 synthetic human-product images, mostly bottles, jars and tubes. "SSIM-HF" compares only high-frequency detail. Claimed — [arXiv 2603.02210](https://arxiv.org/pdf/2603.02210):

| Model | DINO % | SSIM-HF % |
|---|---|---|
| Paint-by-Example | 63.4 | 34.9 |
| FLUX.1 Kontext dev | 63.1 | 32.0 |
| ACE++ | 90.7 | 37.2 |
| Insert Anything | 89.8 | 40.0 |
| HiFi-Inpaint | 91.9 | 42.9 |

- Independent repair test (CyberAgent, 7 Dec 2026) on synthetically degraded COCO images (3,570-triplet benchmark). Foreground error (lower better): no edit 0.068, AnyDoor 0.217, Insert Anything 0.121, FLUX.1 Kontext dev 0.177, Qwen-Image-Edit-2511 0.125. All four made the object worse than leaving it alone. — [arXiv 2612.10368](https://arxiv.org/pdf/2612.10368)
- SHINE (ICLR 2026), training-free insertion on FLUX: a per-subject LoRA beat a general adapter on DreamSim (0.354 vs 0.429, lower better, ComplexCompo). Claimed. — [arXiv 2509.21278](https://arxiv.org/html/2509.21278v4)

**Licence and VRAM table** ("fits" = fits a 15 GB T4)

| Model (date) | Weights licence | Commercial? | Fits 15 GB? |
|---|---|---|---|
| [FLUX.3 Image Klein + Base](https://huggingface.co/black-forest-labs/flux-3-image-klein) (Oct 2026) | FLUX Kommunity License | Yes under $5M annual revenue, [per BFL](https://bfl.ai/blog/flux-3-image-klein); licence file is gated and was not read | Yes: INT8 5.8 GB + INT8 text encoder 4.9 GB ([sizes](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/tree/main)) |
| [FLUX.2 Klein 4B + Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Jan 2026) | Apache-2.0 | Yes | Yes |
| [FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) (Jan 2026) | FLUX non-commercial | Not without a paid licence | Only quantised |
| [FLUX.2 dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) (Nov 2025) | FLUX non-commercial | Not without a paid licence | Not verified |
| [FLUX.1 Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), [Redux](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev) (Nov 2024), [Kontext dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (May 2025) | FLUX.1 dev non-commercial | Not without a paid licence | Quantised |
| [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit), [2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), [2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Aug-Dec 2025) | Apache-2.0 | Yes | Q4 GGUF is 11.9-12.8 GB, tight; Q3 is 9.3-10.6 GB ([sizes](https://huggingface.co/unsloth/Qwen-Image-Edit-2511-GGUF/tree/main)) |
| [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Sep 2026; 7B, up to 10 references, unified editing) | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/raw/main/LICENSE) | No, separate licence needed | Transformer 14.2 GB + text encoder 17.5 GB in bf16; needs offload or quantisation |
| [FireRed-Image-Edit-1.1](https://huggingface.co/FireRedTeam/FireRed-Image-Edit-1.1) (Mar 2026) | Apache-2.0 | Yes | Not verified |
| [LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit) (Dec 2025) | Apache-2.0 | Yes | Not verified |
| [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) (Dec 2026) | Ideogram non-commercial | No | Not verified |
| [OmniTry](https://huggingface.co/Kunbyte/OmniTry) (2025) | Apache-2.0 on code and LoRA; base is FLUX.1 Fill dev | Base blocks it | No (28 GB stated) |
| [Insert Anything](https://huggingface.co/WensongSong/Insert-Anything) (Apr 2025) | MIT on code and LoRA; base is FLUX.1 Fill + Redux | Base blocks it | Yes, 10 GB mode via Nunchaku ([README](https://github.com/song-wensong/insert-anything)) |
| [ACE++](https://github.com/ali-vilab/ACE_plus) (Jan 2025) | No licence field; README defers to FLUX.1-dev | No | Not verified (training 38-40 GB) |
| [UNO](https://huggingface.co/bytedance-research/UNO), [DreamO](https://huggingface.co/ByteDance/DreamO) (2025) | Apache-2.0 on add-on; FLUX.1-dev base | Base blocks it | Not verified |
| [OminiControl](https://github.com/Yuanshi9815/OminiControl) | Code Apache-2.0; no weights licence field | Depends on FLUX.1 base used | Not verified |
| [Any2AnyTryon](https://huggingface.co/loooooong/Any2anyTryon) (2025) | None stated | Unclear, treat as no | Not verified |
| [CatVTON](https://huggingface.co/zhengchong/CatVTON), [IDM-VTON](https://huggingface.co/yisol/IDM-VTON) (2024) | CC BY-NC-SA 4.0 | No | Garment models |
| [AnyDoor](https://github.com/ali-vilab/AnyDoor) (2023-24) | Code MIT; weights not checked | Unclear | Not verified |
| [IP-Adapter](https://huggingface.co/h94/IP-Adapter) (2023) | Apache-2.0 | Yes | Yes (small add-on) |
| [HiFi-Inpaint](https://huggingface.co/donghao-zhou/HiFi-Inpaint) (weights Jun 2026) | CC BY-NC 4.0, FLUX.1-dev base | No | Not verified |

**Hosted models**
- Google per-image prices: Nano Banana 3 $0.0336 (1K), $0.0504 (2K), $0.113 (4K); Nano Banana 2 $0.067 (1K); Nano Banana Pro $0.134 (1K/2K). No free API tier. — [Google pricing](https://aistudio.google.com/docs/pricing)
- FLUX 3 Image $0.048 at 1K, references included; FLUX 3 Image Klein $0.009 at 1K. — [BFL pricing](https://bfl.ai/pricing)
- GPT Image 2.5 Sunburst (snapshot dated 8 Sep 2026): $8 per 1M image input tokens, $30 per 1M image output tokens. — [OpenAI](https://developers.openai.com/api/docs/models/gpt-image-2.5-sunburst)
- Seedream 5.0 Pro $0.0675 below 1536 px on fal (reseller price). — [fal](https://fal.ai/learn/devs/seedream-5-0-pro-vs-nano-banana-2)
- FLUX 3 Image does not reliably keep unedited pixels: in five large BFL examples only 0.6-1.3% of pixels outside the edit box were identical. Compositing the edit back over the original fixed this. Independent, small sample, 1 Oct 2026. — [Creative AI News](https://www.creativeainews.com/articles/flux-3-image-pixel-exact-edits-test-2026/)
- FlowFixer's keypoint repair still found recoverable detail loss in Nano Banana Edit outputs (+64.7 matched keypoints on average). — [arXiv 2602.21402](https://arxiv.org/pdf/2602.21402)

### Inferences
- Among open models clearly usable commercially, the practical shortlist is FLUX.3 Klein (licence threshold permitting), FLUX.2 Klein 4B and Qwen-Image-Edit-2511. Qwen-Image-Edit-2511 is the only one with published jewellery numbers.
- An Apache or MIT label on a LoRA does not remove the base model's restriction.
- Swapping the current model for another zero-shot open model is unlikely to fix counts by itself.

### Gaps
- No jewellery test of FLUX.3 Klein, any FLUX.2 model, Qwen-Image-2.1, Nano Banana, GPT Image or Seedream was found. Vendor blogs claim good jewellery accuracy, but the one "research series" located was a placeholder page when opened.
- FLUX.1/FLUX.2 non-commercial licences: users dispute whether outputs may be sold ([HF discussion](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/discussions/24)); not resolved here.
- FLUX Kommunity License text is behind a login. A [third-party guide](https://www.cloudspress.com/flux-3-image-klein-license-explained-when-you-can-sell-the-images/) says users must run content filters or review outputs, and may not sell the weights or derivatives.

## 2. Why counts and repeated structure fail, and what reduces it

### Takeaway
Miscounting is a documented weakness that prompts and more data do not fix. What helps is fixing the layout, through the starting noise or an image that already contains the right pieces. This fits the team's own result that the pasted composite held the design.

### Cited Findings
- T2ICountBench (Mar 2025, revised Jan 2026): all tested text-to-image models fail to generate correct counts, accuracy falls as the number rises, and prompt refinement generally does not help. — [arXiv 2503.06884](https://arxiv.org/abs/2503.06884v2)
- Numerosity study (Oct 2025) on SD3.5 and FLUX.1-dev: models follow the noise more than the requested number. Fine-tuning on up to 500k images kept exact accuracy below 23%. — [arXiv 2510.11117](https://arxiv.org/html/2510.11117v1)
- In that study, injecting count-aware layout into the starting noise raised exact accuracy from 20.0% to 85.3%. For counts above 30 it went from 3.8% to 75.0%. Test images were simple synthetic objects. — [arXiv 2510.11117](https://arxiv.org/html/2510.11117v1)
- Regular grid layouts were easier than random ones (35.5% vs 20.0%). — [arXiv 2510.11117](https://arxiv.org/html/2510.11117v1)
- Editing: Nano Banana does "poorly on position_change and count_change", and other editors behave similarly (EdiVal, ICLR 2026). — [arXiv 2509.13399](https://arxiv.org/html/2509.13399v2)
- JewelTry traces structure loss to reference tokens being corrupted by noise, and reports gains from one-way attention plus a jewellery-region loss (DINO vs real photo 0.759 to 0.792). — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)

### Inferences
- Starting from a composite, or from partially noised real pixels, is the practical version of "put the layout in the noise". This is reasoning by analogy; no paper tests it on necklaces.
- The failure of prompt descriptions and a third close-up reference matches the literature.
- Mirroring of uneven designs is probably the model's symmetry prior. No source studying this was found.

### Gaps
- No study of repeated sub-parts within one object (clusters on a collar) was found; the counting papers count separate objects.
- No published count metric for jewellery. A team would need its own count check on crops.

## 3. Training: per-product LoRA and category-level LoRA

### Takeaway
Training on FLUX.3 Klein Base is cheap and supported, and should fit a T4 in 4-bit. The evidence does not show it fixes counts. A category LoRA has better evidence than a per-product LoRA, but the only strong jewellery example used 23k triplets and 8 H200s.

### Cited Findings

**FLUX.3 Klein trainers exist**
- Unsloth supports LoRA on FLUX.3 Image Klein Base; the LoRA then runs on the distilled model. Suggested 12 GB+ for nf4. Measured training-loop memory: 6.9 GB nf4, 9.5 GB int8, 13.1 GB bf16. Defaults: 500 steps, rank 32, 768 px, 10-50 images. 500 steps took about 2 minutes on an RTX PRO 6000. — [Unsloth docs](https://unsloth.ai/docs/models/flux-3/fine-tune-flux-3)
- ai-toolkit (MIT) lists FLUX.3 Image Klein Base, FLUX.2 Klein, Qwen-Image-2.1 and Qwen-Image-Edit-2511. — [ai-toolkit](https://github.com/ostris/ai-toolkit)
- Paired edit training on FLUX.3 Klein Base takes up to three control-image folders (for example person, product). Starting recipe: 3,000 steps, rank 32, LR 1e-4, keep 1024 px for detail. The distilled model cannot be trained. — [RunComfy guide](https://www.runcomfy.com/trainer/ai-toolkit/flux-3-image-klein-lora-training)
- musubi-tuner lists FLUX.2 dev/klein, Kontext and Qwen-Image, but not FLUX.3 in its README. — [musubi-tuner](https://github.com/kohya-ss/musubi-tuner). SimpleTuner is AGPL-3.0. — [SimpleTuner](https://github.com/bghira/SimpleTuner)

**Other models**
- FLUX.2 Klein 4B: style LoRA of 1,800 steps takes about an hour on an RTX 4090 for roughly $0.50. Edit LoRA needs 50-200 pairs and peaks at 1,000-1,750 steps. — [BFL on HF](https://huggingface.co/blog/black-forest-labs/flux-2-klein-lora)
- BFL lists 12 GB VRAM for training Klein 4B Base and 22 GB for 9B Base (read from a search extract, page not opened). — [BFL docs](https://docs.bfl.ai/flux_2/flux2_klein_training)
- Qwen-Image-Edit-2511: 24-32 GB with low-VRAM modes and 768 px; 40-48 GB for 1024 px. 20-60 triplets for narrow edits, 60-200+ for broader ones. — [RunComfy guide](https://www.runcomfy.com/trainer/ai-toolkit/qwen-image-edit-2511-lora-training)

**GPU cost**
- AWS Mumbai on-demand: g5.xlarge (24 GB A10G) $1.208/h; g6.xlarge (24 GB L4) $0.966/h. Third-party trackers, not AWS's own page. — [DoiT g5](https://www.doit.com/compute/spot/ap-south-1/g5.xlarge), [DoiT g6](https://www.doit.com/compute/spot/ap-south-1/g6.xlarge)
- g6e.xlarge (48 GB L40S) $2.235/h in Mumbai. — [DevZero](https://www.devzero.io/instances/aws/g6e.xlarge)

**Does per-product training fix detail?**
- Google (Mar 2025), human review of furniture, all 8 checks required: DreamBooth + LoRA passed 10.0% of images and 24.0% of products. Adding synthetic views from image-to-video, outpainting and filtering raised this to 17.4% and 45.5%. — [arXiv 2503.08729](https://arxiv.org/html/2503.08729v1)
- The same paper notes that more input images improve fidelity, while repeating the same image leads to overfitting. — [arXiv 2503.08729](https://arxiv.org/html/2503.08729v1)

**Category-level training and paired data**
- A plain rank-16 Qwen-Image-Edit-2511 LoRA on 23k jewellery triplets improved placement (IoU 0.469 to 0.591) and scale (error 0.263 to 0.208), but lowered similarity to the reference (0.617 to 0.525). The attention changes were needed to recover detail. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)
- Pair recipe: take real worn photos with matching product shots, remove the jewellery to make the "before" image, then clean residual shadows. The authors used a public Qwen-Image-Edit-2511 object-remover LoRA plus an SSIM difference mask and inpainting. — [arXiv 2609.16626](https://arxiv.org/pdf/2609.16626)
- Residual traces matter: OmniTry's cleaner erasing raised jewellery M-DINO from 0.496 to 0.539. — [arXiv 2508.13632](https://arxiv.org/html/2508.13632v1)
- OmniTry reports that after large unpaired pre-training, one paired sample per class performs well. — [arXiv 2508.13632](https://arxiv.org/html/2508.13632v1)

### Inferences
- A FLUX.3 Klein nf4 or int8 LoRA should fit a T4, but T4 speed and precision support are untested. A few hours on g5.xlarge costs under about $5.
- With one flat photo per product, a per-product LoRA mostly re-teaches a view the model already receives as a reference. Expect better style and material, not guaranteed counts.
- The best training target for this team may be a "composite in, natural photo out" edit LoRA, because the composite already fixes the count. Pairs can be built from real worn photos by degrading or re-pasting the necklace (see section 4). This exact recipe is untested in the sources.

### Gaps
- No study of single-image LoRA on current models measuring counts or engraving.
- No published T4 training time for FLUX.3 Klein.
- JVTO-Bench download location and licence were not found.

## 4. Using the warped real product as a guide: blending, relighting, detail transfer

### Takeaway
This family has the best evidence for exact design. Two approaches fit: put the original high-frequency detail back after the model relights the necklace, and train a small refiner on triplets that include lighting mismatch. Most ready-made relighting weights are non-commercial or old.

### Cited Findings

**Detail transfer after relighting**
- DreamLight (Jun 2025) splits the image by wavelet: high-frequency detail from the original object, low-frequency light and colour from the relit result. On face crops PSNR rose from 19.31 to 25.53 and SSIM from 0.652 to 0.831; a ControlNet alternative gave only 19.69 and 0.674. Claimed, SD 1.5, 512 px, faces rather than metal. — [arXiv 2506.14549](https://arxiv.org/html/2506.14549v1)
- I²HDiffuser (ACM MM 2025) uses the same split, with a Haar wavelet, for harmonisation with cast shadows (search extract only). — [paper](https://graphvision.whu.edu.cn/paper/2025/BaoZhongYun_ACMMM_2025.pdf)

**High-frequency guidance during generation**
- HiFi-Inpaint feeds a high-frequency map of the product and adds a detail loss. In its ablation the data, loss and shared attention each helped; full model SSIM-HF 42.9% vs 38.4% without them. — [arXiv 2603.02210](https://arxiv.org/pdf/2603.02210). Weights and the HP-Image-40K dataset are CC BY-NC 4.0. — [model](https://huggingface.co/donghao-zhou/HiFi-Inpaint), [dataset](https://huggingface.co/datasets/donghao-zhou/HP-Image-40K)

**Refiners trained for blending and lighting mismatch**
- CyberAgent refiner (7 Dec 2026): OminiControl LoRA on FLUX.1-dev. Its training includes "swap and composite" triplets: the object photographed under one light pasted into a scene under another, with the true photo as the target. — [arXiv 2612.10368](https://arxiv.org/pdf/2612.10368)
- It cut foreground error from 0.068 (no edit) to 0.041, best of all methods tested, with background drift of 0.026. Removing the lighting triplets worsened foreground DreamSim from 0.192 to 0.218. Claimed. — [arXiv 2612.10368](https://arxiv.org/pdf/2612.10368)
- Training: one 80 GB A100 for 95 hours at 512 px. Inference: 32.9 GiB peak and 13 s. No code or weights found. — [arXiv 2612.10368](https://arxiv.org/pdf/2612.10368)

**Relight / harmonise tools and licences**

| Tool | Licence | Commercial? | Note |
|---|---|---|---|
| [IC-Light](https://github.com/lllyasviel/IC-Light) (2024) | Code Apache-2.0; [weights CreativeML OpenRAIL-M](https://huggingface.co/lllyasviel/ic-light/raw/main/README.md) | Yes, with use restrictions; swap out its bundled BRIA background remover | SD 1.5. DreamLight's authors report excessive colour shift and foreground distortion |
| [LBM relighting](https://huggingface.co/jasperai/LBM_relighting) (ICCV 2025) | CC BY-NC 4.0, code and weights | No | SDXL base |
| [ZeroComp](https://github.com/lvsn/ZeroComp) | CC BY-NC-SA 4.0 | No | - |
| [libcom](https://github.com/bcmi/libcom) | Code Apache-2.0; per-model weights not checked | Code yes | Compositing toolbox |
| [TF-ICON](https://github.com/Shilin-LU/TF-ICON) (2023) | Code MIT | Base model terms apply | Old base |
| [Paint-by-Example](https://github.com/Fantasy-Studio/Paint-by-Example) (2022) | Custom, not read | Unclear | Weak detail (SSIM-HF 34.9%) |

### Inferences
- A no-training pipeline follows directly: warp and paste, let Klein blend, align, then add back the high-frequency layer of the warped original inside the necklace mask, keeping Klein's low-frequency light, contact shadow and skin. It runs on a T4 because the last step is plain image processing.
- Main risk: metal highlights are high-frequency. Restoring them brings back the product photo's lighting and some of the "stuck on" look. The split radius and highlight handling need testing.
- Restoring detail only works if the blend kept position to within a pixel or two, which the team's three-seed result suggests but does not prove.

### Gaps
- No source tests frequency-based detail transfer on gold or gemstones.
- No low-denoise img2img study giving a safe denoise range for exact counts was found.
- DreamLight weights and licence not confirmed. IC-Light V2 (FLUX) weights and licence not confirmed.

## 5. Refinement and upscaling passes: keep or invent detail?

### Takeaway
Reference-guided crop refiners recover detail; plain generative upscalers have no way to know the true piece. The published refiners are non-commercial or unreleased, and all are tested mainly on logos, text and packaging.

### Cited Findings
- FlowFixer (Feb 2026), FLUX.1 Kontext-based: matched keypoints rose by 54-66 on average and improved in 75-79% of cases across three generators (258k images), while CLIP and DINO barely moved. — [arXiv 2602.21402](https://arxiv.org/pdf/2602.21402)
- Prompting Kontext to do the same repair gained little (+7.5 and +11.1 keypoints on two generators, +61.7 on Nano Banana) and lowered DINO. — [arXiv 2602.21402](https://arxiv.org/pdf/2602.21402)
- FlowFixer's crop-refine-paste gave better fine detail than one full-image pass at the same resolution. No weights link was found. — [arXiv 2602.21402](https://arxiv.org/pdf/2602.21402)
- ImageCritic (CVPR 2026), Kontext-based: average DINO gain about +1.2 points. — [arXiv 2511.20614](https://arxiv.org/html/2511.20614v1). Weights CC BY-NC 4.0. — [HF](https://huggingface.co/ziheng1234/ImageCritic)
- Independent check: ImageCritic cut foreground error only from 0.068 to 0.061. — [arXiv 2612.10368](https://arxiv.org/pdf/2612.10368)
- OmniRefiner (Nov 2025), Kontext-based, 512 px: DreamSim 0.092 vs 0.119 for Nano Banana, claimed. Regions and reference patches are picked by hand. — [arXiv 2511.19990](https://arxiv.org/html/2511.19990). The README shows no weights link. — [GitHub](https://github.com/yaoliliu/OmniRefiner)
- Refiners degrade when the reference and target viewpoints differ strongly. — [arXiv 2612.10368](https://arxiv.org/pdf/2612.10368)
- Diffusion super-resolution can add spurious structure when under-constrained, which is the reason given for using references (Ada-RefSR, Feb 2026; search extract only). — [arXiv 2602.01864](https://arxiv.org/pdf/2602.01864v1)
- Kandinsky ImageSR 2.0 (Nov 2026) is MIT with a 7.9 GB transformer, so it could fit a T4. Its card describes no reference input. — [HF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)

### Inferences
- Use an upscaler only on skin and background, or before the original necklace detail is put back. Do not rely on it to repair the necklace.
- Working on a tight necklace crop at full model resolution is a cheap change with supporting evidence.

### Gaps
- No refiner was tested on jewellery. No commercially licensed reference refiner with weights was found.
- Tile methods: no fidelity study found.

## 6. Jewellery-specific models, LoRAs and datasets

### Takeaway
Research is thin (two solid try-on papers), and public LoRAs are mostly undocumented. None is ready to use for exact necklaces.

### Cited Findings
- `jewelry_tryon_9b.safetensors` (0.33 GB, Jan 2026) sits in a repo of FLUX.2 Klein 9B files. No README, licence or evaluation. The base is non-commercial. — [HF](https://huggingface.co/StableDiffusionVN/Flux2/tree/main)
- naari-jewelry-vton (Jan 2026): SD 1.5 inpainting fine-tuned on Kaggle, Apache-2.0 label, no metrics. Its usage example takes only a prompt and mask, so it cannot copy a given necklace. — [HF](https://huggingface.co/GaneshGowri/naari-jewelry-vton)
- jewelry-kontext2 (Aug 2025): FLUX.1 Kontext LoRA for retouching jewellery photos, not try-on. — [HF](https://huggingface.co/Maikoke/jewelry-kontext2)
- fal's Klein 9B try-on LoRA (Feb 2026) covers clothing only. — [HF](https://huggingface.co/fal/flux-klein-9b-virtual-tryon-lora)
- Flux2-Klein-9B-Consistency LoRA (Mar 2026) claims better reference consistency with no numbers. Labelled Apache-2.0 on a non-commercial base. — [HF](https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency)
- Indian traditional jewellery dataset: 1K-10K product entries scraped from shops, labelled Apache-2.0. Product data, not worn pairs. — [HF](https://huggingface.co/datasets/Coder-Dragon/indian-traditional-artificial-jewellery)
- raresense `multi_necklace_dataset_with_ghost` (Dec 2025, 1K-10K rows) is gated, so contents and licence were not checked. — [HF](https://huggingface.co/datasets/raresense/multi_necklace_dataset_with_ghost)
- Older or lighter work: GlamTry (Sep 2024, VITON-HD style) — [arXiv 2409.14553](https://arxiv.org/abs/2409.14553); PM-Jewelry (NeurIPS 2024 listing) — [NeurIPS](https://neurips.cc/virtual/2024/104989); a ring overlay system that reuses real pixels so the ring stays unchanged (Jun 2026) — [arXiv 2606.28792](https://arxiv.org/pdf/2606.28792)
- Curated list maintained by a jewellery-AI vendor. — [awesome-jewelry-ai](https://github.com/formanova-ai/awesome-jewelry-ai)

### Inferences
- Scraped shop photos carry the shop's copyright whatever the dataset label says; check before commercial training.

### Gaps
- No jewellery LoRA for FLUX.3 Klein or Qwen-Image-Edit was found on Hugging Face. Civitai was not searched systematically.
- No Indian bridal or collar-necklace evaluation exists in the sources found.

## 7. Options compared for this team

### Takeaway
Keep real pixels as the source of the design and use the model for light, shadow and contact. Ordering below is a judgement from the evidence above.

### Cited Findings
- All facts used here are cited in sections 1-6.

### Inferences

| Option | Design exactness | Evidence | Cost / hardware | Licence |
|---|---|---|---|---|
| A. Composite, Klein blend, then restore original high-frequency detail | Highest | Own 3-seed test; DreamLight (faces) | T4, no training | Klein terms |
| B. A, run on a tight necklace crop and pasted back | Highest | FlowFixer crop ablation | T4 | Klein terms |
| C. "Composite in, natural out" edit LoRA on FLUX.3 Klein Base | High if it learns to preserve | CyberAgent refiner (FLUX.1, 95 h A100) | 50-200 pairs; T4 or 24 GB; a few dollars per run | Klein terms |
| D. Qwen-Image-Edit-2511 as the blender | Unknown; tends to disturb the person | JewelTry, CyberAgent | Q3/Q4 on T4, or 24 GB+ | Apache-2.0 |
| E. Hosted model as the blender | Unknown | No jewellery test | $0.03-0.13 per image | API terms |
| F. Category necklace LoRA, no composite | Medium, counts not guaranteed | JewelTry (23k triplets, 8 H200) | Large data effort | Apache base available |
| G. Per-product LoRA | Low to medium | 10-17% image pass rate on furniture | Cheap per run, repeats per product | Klein terms |

### Gaps
- Options A to E have not been compared on one necklace set. A useful test: same composites, several seeds, scored by manual count of repeated pieces and clusters, keypoint matches to the warped original, and a blind realism vote.
