"""Pack all six placements and PCT-Net's source for kaggle_light_cell.py. Usage: pack_light.py LIBCOM_SOURCE_FOLDER"""
import sys, zipfile
from pathlib import Path
E, SRC = Path("experiments/finish-test"), Path(sys.argv[1]) / "libcom/image_harmonization/source"
NOTE = "# From https://github.com/bcmi/libcom (Apache-2.0), commit ccf4f0311a395792a279f4010b9b0841d17f2b68. Changed: import path only.\n"
with zipfile.ZipFile(E / "light-inputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted((E / "placed").glob("*/*.png")):
        z.write(f, f"light__{f.parent.name}__{f.stem}.png")
    net, old = (SRC / "pct_net.py").read_text(encoding="utf-8"), "from libcom.image_harmonization.source.functions import"
    assert net.count(old) == 1
    for name, text in (("net", net.replace(old, "from pct__functions import")), ("functions", (SRC / "functions.py").read_text(encoding="utf-8"))):
        compile(text, name, "exec")
        z.writestr(f"pct__{name}.py.txt", NOTE + text)
    z.write(SRC.parents[2] / "LICENSE", "LICENSE.txt")
    print(*z.namelist(), sep="\n")
