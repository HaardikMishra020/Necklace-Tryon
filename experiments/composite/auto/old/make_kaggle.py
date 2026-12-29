"""Pack the automatic composites and their finish prompts for Kaggle. Only copies files; no image work."""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTO = ROOT / "composite" / "output" / "auto"
PRODUCT = {"wide": "1-necklace-crop.jpg", "pendant": "7-pendant-necklace-crop.jpg"}
DESIGN = {
    "wide": "an inner row of smooth round domed gold beads with rope-textured rims, and outside it a row of separate teardrop-shaped "
            "pieces, each with a smooth raised teardrop centre, a thin double border and a ring of small petals. Small clusters of "
            "gold balls hang below the front pieces only.",
    "pendant": "a thin chain of small ribbed gold beads, and one pendant with a seated goddess figure, a half ring of red stones "
               "and seven small hanging gold balls."}


def light_words(person):
    x, y, z = person["light_from"]
    size = max((x * x + y * y + z * z) ** 0.5, 1)
    if abs(x) / size < 0.25:
        return "soft, even and from the front", "straight down"
    return ("from the upper left", "towards the lower right") if x < 0 else ("from the upper right", "towards the lower left")


def prompt(kind, person):
    light, fall = light_words(person)
    return f"""<ref_image_0> is a studio product photo of a gold necklace. <ref_image_1> shows a woman wearing this necklace, but its gold was lit in a different place, so it looks too dark and too dull for her photo.
Regrade and relight the necklace so that it belongs to <ref_image_1>. Her light comes {light}. Make the gold lighter and paler, a natural champagne yellow gold instead of deep orange or olive, with clean bright highlights and open, warm brown shadows instead of black ones. Where her skin is in shade, the gold is in the same shade.
Polished metal mirrors its surroundings: the lower edges pick up a faint warm reflection of her skin, and the outer edges pick up a faint reflection of the background. The skin next to the necklace receives a very faint golden glow and a soft contact shadow {fall}.
The necklace and the skin share the same sharpness, the same exposure and the same fine photographic grain, as if taken in one shot with one camera.
The necklace design comes from <ref_image_0>: {DESIGN[kind]} Keep the same pieces, the same number, the same order and the same crisp engraving.
Keep the necklace in the same position and at the same size, with both ends going behind the neck and under the hair.
Keep the framing, pose, face, hair, skin texture, clothes and background of <ref_image_1> unchanged."""


jobs, files = [], {}
for name in ("p1", "p2", "p3", "p4", "p5"):
    person = json.loads((AUTO / name / "person.json").read_text())
    for kind in PRODUCT:
        image = f"auto_{name}_{kind}.png"
        files[image] = AUTO / name / f"{kind}.png"
        files[PRODUCT[kind]] = ROOT / "next-try" / PRODUCT[kind]
        jobs.append({"name": f"auto_{name}_{kind}_seed1", "seed": 1, "images": [PRODUCT[kind], image], "prompt": prompt(kind, person)})
        print(name, kind, light_words(person))
assert len(jobs) == 10 and all(f.is_file() for f in files.values())
with zipfile.ZipFile(AUTO / "auto-finish-inputs.zip", "w", zipfile.ZIP_STORED) as z:
    z.writestr("auto-jobs.json", json.dumps(jobs, indent=1))
    for name, path in files.items():
        z.write(path, name)
print("packed", len(files), "images,", round((AUTO / "auto-finish-inputs.zip").stat().st_size / 1e6, 1), "MB")
