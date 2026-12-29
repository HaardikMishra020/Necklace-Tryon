"""Pack try-on results for the Klein finishing pass, with a prompt written from the prepared necklace data.

    tryon\\.venv\\Scripts\\python tryon\\klein\\pack_for_klein.py OUT_ZIP "PERSON_FOLDER|NECKLACE_FOLDER|RESULT_FOLDER" ...
"""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

TONE = {"yellow gold": "a natural polished yellow gold with clean bright highlights and open, warm shadows instead of black ones",
        "rose gold or copper": "a natural polished rose metal with clean bright highlights and open, warm shadows",
        "silver or white metal": "a natural polished white metal with clean bright highlights and soft neutral greys, never yellow",
        "pearl or white": "a clean soft white with a gentle glow and smooth, light grey shading, never yellow or dull grey",
        "black or very dark": "a deep, glossy dark tone with small clean highlights, never washed out or grey"}


def light_words(person):
    x, y, z = person["light_from"]
    size = max((x * x + y * y + z * z) ** 0.5, 1)
    if abs(x) / size < 0.25:
        return "soft, even and from the front", "straight down"
    return ("from the upper left", "towards the lower right") if x < 0 else ("from the upper right", "towards the lower left")


def prompt(info, person):
    light, fall = light_words(person)
    tone = TONE.get(info["material"], "its own true colours, clean and bright")
    parts = "the necklace and its pendant" if info["pendant"] else "the necklace"
    return f"""<ref_image_0> is a studio product photo of a necklace. <ref_image_1> shows a person wearing this necklace, but the necklace was lit in a different place, so it does not yet belong to the photo.
Relight {parts} so that it belongs to <ref_image_1>. The light comes {light}. Its main material is {tone}. Every stone, bead and coloured part keeps its own colour from <ref_image_0>. Where the skin is in shade, the necklace is in the same shade.
Shiny surfaces pick up a faint reflection of the skin at their lower edges. The skin next to the necklace receives a soft contact shadow {fall}.
The necklace and the skin share the same sharpness, the same exposure and the same fine photographic grain, as if taken in one shot with one camera.
The necklace design comes from <ref_image_0>. Keep the same pieces, the same number, the same order, the same shapes and the same crisp detail. Add nothing and remove nothing.
Keep the necklace in the same position and at the same size, with both ends going behind the neck and under the hair.
Keep the framing, pose, face, hair, skin texture, skin colour, clothes and background of <ref_image_1> unchanged."""


def product_view(folder):
    """The product photo cropped to the necklace."""
    image = cv2.imread(str(folder / "product.png"), cv2.IMREAD_UNCHANGED)
    ys, xs = np.nonzero(image[..., 3] > 128)
    m = int(0.05 * max(np.ptp(xs), np.ptp(ys)))
    return image[max(ys.min() - m, 0):ys.max() + m, max(xs.min() - m, 0):xs.max() + m, :3]


if __name__ == "__main__":
    jobs, done = [], set()
    with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_STORED) as z:
        for item in sys.argv[2:]:
            person, necklace, result = (Path(p) for p in item.split("|"))
            info = json.loads((necklace / "necklace.json").read_text())
            product, image = f"product_{necklace.name}.jpg", f"{result.name}.png"
            if product not in done:
                z.writestr(product, cv2.imencode(".jpg", product_view(necklace), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                done.add(product)
            z.write(result / "result.png", image)
            jobs.append({"name": f"{result.name}_seed1", "seed": 1, "images": [product, image],
                         "prompt": prompt(info, json.loads((person / "person.json").read_text()))})
        z.writestr("general-jobs.json", json.dumps(jobs, indent=1))
    print("packed", len(jobs), "images")
