# Prompt test: same images, same seed, three prompts. Run cells 1-6 first.
import glob, os, shutil
from IPython.display import FileLink, display
from PIL import Image, ImageDraw

SEED = 1
IMAGES = ["1-necklace-crop.jpg", "11-new-composite.png"]
for path in glob.glob("/kaggle/input/**/*", recursive=True):
    if os.path.basename(path) in IMAGES:
        shutil.copy(path, "/tmp/ComfyUI/input/")
missing = [n for n in IMAGES if not os.path.exists("/tmp/ComfyUI/input/" + n)]
if missing:
    raise SystemExit(f"Add these to your Kaggle dataset, then run this cell again: {missing}")

DESIGN = """The necklace design comes from <ref_image_0>: an inner row of smooth round domed gold beads with rope-textured rims, and outside it a row of separate teardrop-shaped pieces, each with a smooth raised teardrop centre, a thin double border and a ring of small petals. Small clusters of gold balls hang below the front pieces only. Keep the same pieces, the same number, the same order and the same crisp engraving."""

PERSON = """Keep the framing, pose, lips, hair, skin texture, dress and teal background of <ref_image_1> unchanged."""

PROMPTS = {
# A: change only how the light falls on the metal and the skin
"A_light": f"""<ref_image_0> is a studio product photo of a gold necklace. <ref_image_1> shows a woman wearing this necklace, but the necklace was lit in a different place, so it does not match her photo.
Relight the necklace with the light of <ref_image_1>. That light is large, soft and neutral, and comes from the upper left. The left side of her neck is bright and the right side falls into gentle shade. The necklace must follow the same change: brighter gold on the left and centre, darker gold on the right side where her neck is in shade.
Each domed bead and teardrop has one soft bright highlight on its upper left and a smooth darker edge on its lower right. Every piece casts a small soft shadow on the skin towards the lower right: dark and thin where the metal touches the skin, wider and fainter under the hanging balls.
{DESIGN}
Keep the necklace in the same position and at the same size, with both ends going behind the neck and under the hair.
{PERSON}""",

# B: also change the colour of the gold and the reflections, so it shares the photo's palette
"B_colour": f"""<ref_image_0> is a studio product photo of a gold necklace. <ref_image_1> shows a woman wearing this necklace, but its gold is too dark, too orange and too dull for her photo.
Regrade and relight the necklace so that it belongs to <ref_image_1>. The photo has soft neutral daylight, pale pinkish skin, a pale blue dress and a teal background. Make the gold lighter and paler, a natural champagne yellow gold instead of deep orange, with clean bright highlights and open, warm brown shadows instead of black ones.
Polished metal mirrors its surroundings: the lower edges of the beads pick up a faint warm reflection of her skin, and the upper and outer edges pick up a faint cool reflection of the teal background. The skin next to the necklace receives a very faint golden glow and a soft contact shadow towards the lower right.
The necklace and the skin share the same sharpness, the same exposure and the same fine photographic grain, as if taken in one shot with one camera.
{DESIGN}
Keep the necklace in the same position and at the same size, with both ends going behind the neck and under the hair.
{PERSON}""",

# C: most freedom: treat the composite as a rough mock-up and photograph it for real
"C_rephotograph": f"""<ref_image_1> is a rough mock-up: a flat cut-out of a gold necklace was laid over a photo of a woman. <ref_image_0> shows the real necklace.
Create the real photograph that this mock-up was planning: a high-end jewellery campaign photo of the same woman actually wearing the necklace. Use the mock-up only for where the necklace sits, how wide it is and how low it hangs.
The necklace is a real, heavy, three-dimensional object resting on her body. It lies on the collarbones and follows the curve of the neck. The front pieces face the camera, and the pieces at the sides gradually turn away, look narrower and overlap slightly as they wrap around the neck. Each piece tilts a little differently with the skin beneath it. The hanging balls drop straight down with gravity and touch the skin lightly. Both ends pass naturally behind the neck and under the hair.
The gold is lit only by the soft neutral light of her photo, from the upper left. It is a light, natural yellow gold with bright highlights, soft reflections of her skin and the teal background, and real contact shadows in every gap between the pieces and on the skin to the lower right.
{DESIGN}
{PERSON}""",
}

for name, prompt in PROMPTS.items():
    if glob.glob(f"{OUT}/prompt_{name}_seed{SEED}_*.png"):
        print(name, "already done, skipped")
        continue
    generate(IMAGES, prompt, seed=SEED, name=f"prompt_{name}_seed{SEED}")

# One labelled sheet: the composite that went in, then every result with this seed
shots = [("Input composite", "/tmp/ComfyUI/input/11-new-composite.png")]
shots += [("First prompt", p) for p in sorted(glob.glob(f"{OUT}/finish_p1_wide_seed{SEED}_*.png"))[:1]]
shots += [(n, sorted(glob.glob(f"{OUT}/prompt_{n}_seed{SEED}_*.png"))[-1]) for n in PROMPTS]
sheet = Image.new("RGB", (900 * len(shots), 960), "white")
for i, (label, path) in enumerate(shots):
    sheet.paste(Image.open(path).convert("RGB").resize((900, 900), Image.LANCZOS), (900 * i, 60))
    ImageDraw.Draw(sheet).text((900 * i + 20, 22), label, fill="black")
sheet.save(f"{OUT}/compare_prompts_seed{SEED}.jpg", quality=95)
display(sheet)

shutil.make_archive("/kaggle/working/klein_prompt_results", "zip", OUT)
os.chdir("/kaggle/working")
display(FileLink("klein_prompt_results.zip"))
