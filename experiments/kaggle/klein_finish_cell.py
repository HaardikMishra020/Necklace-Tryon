# Klein finishing test: light and shadow only, on the new composite. Run cells 1-6 first.
import glob, os, shutil
from IPython.display import FileLink, display

NEEDED = ["1-necklace-crop.jpg", "11-new-composite.png"]
for path in glob.glob("/kaggle/input/**/*", recursive=True):
    if os.path.basename(path) in NEEDED:
        shutil.copy(path, "/tmp/ComfyUI/input/")
missing = [n for n in NEEDED if not os.path.exists("/tmp/ComfyUI/input/" + n)]
if missing:
    raise SystemExit(f"Add these to your Kaggle dataset, then run this cell again: {missing}")

PROMPT = """<ref_image_0> is a gold necklace product photo. <ref_image_1> shows a person already wearing this necklace.
Only improve the light. Add soft, natural contact shadows on the skin directly under the necklace and its hanging balls, falling towards the lower right. Match the brightness of the metal to the light on the skin, so the necklace looks photographed together with the person.
Keep the necklace in exactly the same position and at exactly the same size. Keep its design as in <ref_image_0>: same pieces, same number, same hanging balls. Both ends stay where they are, going behind the neck and under the hair.
Do not change the skin, lips, hair, dress or background."""

for seed in (1, 2, 3):
    name = f"finish_p1_wide_seed{seed}"
    if glob.glob(f"{OUT}/{name}_*.png"):
        print(name, "already done, skipped")
        continue
    generate(NEEDED, PROMPT, seed=seed, name=name)

shutil.make_archive("/kaggle/working/klein_finish_results", "zip", OUT)
os.chdir("/kaggle/working")
display(FileLink("klein_finish_results.zip"))
