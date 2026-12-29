# Research task: open problems in AI virtual try-on for necklaces

Find out how others (research papers, open-source projects, companies) solve the problems below, so
that we can choose a direction. This is research only: do not build anything.

## What we are doing

Input: a photo of a person and a product photo of a necklace (flat, on a plain or textured
background). Output: the same photo with the person wearing that exact necklace, looking like a real
photograph. We are experimenting, not yet in production. The necklaces so far are ornate Indian-style
gold jewellery: a wide collar of repeated teardrop pieces with hanging ball clusters, and a thin bead
chain with a heavy figured pendant.

## Current method

1. Crop the person's neck and shoulders out of the full portrait, and crop the product photo tightly.
2. Generate with FLUX.3 Image Klein (distilled, INT8, ComfyUI, 16 steps, 1024x1024), giving both crops
   as references and a bounding box in the prompt to set where the necklace goes and how big it is.
3. Paste only the pixels that changed (necklace and contact shadow) back into the original full photo
   with OpenCV: template match, alignment, difference mask, colour correction, feathered blend.

Hardware: free Kaggle (2x Tesla T4 15 GB, 30 GB RAM, one GPU used). A rented AWS GPU is possible.

## What we have learned

- Without a box, necklace size varies about 30% between random seeds. A box controls size well.
- A box is a rectangle: it does not control the curve or how the piece drapes.
- On the wide necklace, the model changes the number of hanging clusters and repeating pieces.
  Describing the design in the prompt, or adding a close-up as a third reference, did not fix it.
- In a full portrait the necklace gets too few pixels and detail breaks down; generating on a crop
  and pasting back solves this so far.
- Pasting the real product photo onto the body (warping by code) keeps the design but looks stuck on.
- Tested on only 2 people and 2 necklaces.

## Questions, in priority order

1. **Physical scale.** How is a product's real size (cm) matched to a person in a single photo with no
   depth or calibration? Look at face or body landmarks as a scale reference, their error, correction
   for head turn and foreshortening, and whether jewellery try-on systems ask for product dimensions.
2. **Drape and path on the neck.** How do systems decide where a necklace falls and what curve it
   follows, given its length, stiffness and weight, and the person's neck, collarbones and pose?
   Include 3D or physics approaches (body mesh fitting, chain or rope simulation), landmark-based
   placement, and ways to give a diffusion model a shape guide (ControlNet-style inputs, drawn
   curves, masks, depth).
3. **Exact product fidelity.** How is the design of an intricate object kept exactly (piece count,
   stones, engraving)? Look at subject-driven insertion models, per-product LoRA training (how many
   images, cost), detail-preserving adapters, inpainting with a warped product as the guide, and
   refinement passes.
4. **Robustness and compositing.** Occlusion by hair and clothing, varied skin tones, lighting and
   poses; matching light and shadow; blending a generated region back into the original photo.
5. **Evaluation.** Which metrics and test sets are used to judge try-on fidelity and realism, and what
   could a small team apply by hand or by script?

## What to report

- For each question: the main approaches, who uses them, how well they work (with evidence), effort,
  compute needs, and licence (say whether commercial use is allowed).
- Name open-source models and code that could run on a 15 GB GPU, and say which need more.
- Include jewellery-specific work, and relevant work from eyewear, watch, ring and garment try-on.
- Prefer primary sources (papers, repositories, model cards) with links and dates. Separate what a
  source claims from what has been independently shown. Say what you could not find or verify.
- Finish with the **3 to 5 experiments we should try first**, each with the problem it addresses, the
  steps, the expected cost, and how we would know it worked.
