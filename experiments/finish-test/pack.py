"""Pack the placements and the two models' own source files for Kaggle. Usage: pack.py LIBCOM_SOURCE_FOLDER"""
import sys, zipfile
from pathlib import Path
E, SRC = Path("experiments/finish-test"), Path(sys.argv[1])
NOTE = "# From https://github.com/bcmi/libcom (Apache-2.0), commit ccf4f0311a395792a279f4010b9b0841d17f2b68.\n"
CHANGES = [("self.weight_dtype = torch.float32", "self.weight_dtype = torch.float16"),              # full precision does not fit a T4
           ("            revision=self.args.revision,\n            variant=self.args.variant\n        ).to(self.device, dtype=self.weight_dtype)\n\n        self.unet",
            "            revision=self.args.revision,\n            variant=None\n        ).to(self.device, dtype=self.weight_dtype)\n\n        self.unet")]
with zipfile.ZipFile(E / "finish-inputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((E / "placed").glob("*/*.png")):
        z.write(f, f"placed__{f.parent.name}__{f.stem}.png")
    for f in sorted(SRC.glob("libcom/**/*.py")):
        rel = f.relative_to(SRC).as_posix()
        if rel.endswith("__init__.py") or rel in ("libcom/image_harmonization/image_harmonization.py", "libcom/utils/process_image.py"):
            continue
        text = f.read_text(encoding="utf-8").replace("\r\n", "\n")
        if rel.endswith("shadow_generation.py"):
            for old, new in CHANGES:
                assert text.count(old) == 1, old
                text = text.replace(old, new)
            assert text.count("weights_only=False)") == 2
            text = text.replace("weights_only=False)", "weights_only=False, map_location='cpu')")      # saved on another card
            text = "# Changed: half precision, the VAE is loaded without a variant, two files are read through the processor.\n" + text
        compile(text, rel, "exec")
        z.writestr("source/" + rel + ".txt", NOTE + text)          # .txt keeps Kaggle from treating it as a script
    z.write(SRC / "LICENSE", "source/LICENSE.txt")
    print(*z.namelist(), sep="\n")
print(round((E / "finish-inputs.zip").stat().st_size / 1e6, 1), "MB")
