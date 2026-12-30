import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0]); C=Path(sys.argv[1])
sub(C/"light.py",[("WARMTH = 0.25 ","LOCAL = 1.0             # how fully each part follows the light on the skin beside it; 0 switches this off\nWARMTH = 0.25 ")])
with open(C/"light.py","a",encoding="utf-8",newline="") as f: f.write('''

def on_skin(crop, skin, solid, ppc):
    """How much light falls on each part of the piece, compared with its well lit parts: read from the bare skin around it, which has one colour, so darker skin there means less light."""
    linear = np.clip(crop / 255, 0, 1) ** f32(2.2)
    bright = linear @ f32([0.0722, 0.7152, 0.2126])
    blur = lambda m, cm: cv2.GaussianBlur(m.astype(f32), (0, 0), cm * ppc)
    skin = (skin > 0.6).astype(f32)
    guess, trust = np.zeros_like(bright), np.zeros_like(bright)
    for cm in (0.35, 0.9, 2.5):              # the nearest skin counts first; where there is none, skin further away
        near = blur(skin, cm)
        here = np.clip(near / 0.25, 0, 1) * (1 - trust)
        guess += here * blur(bright * skin, cm) / np.maximum(near, 1e-4)
        trust += here
    if trust[solid].mean() < 0.5:
        return np.ones_like(bright)
    usual = np.percentile(guess[solid & (trust > 0.5)], 75)
    guess = np.where(trust > 0.05, guess / np.maximum(trust, 1e-3), usual)
    return np.clip(guess / max(usual, 1e-3), 0.04, 1.15)


def shade(colour, crop, skin, solid, ppc):
    """The piece darkened where the skin beside it is in shadow."""
    light = on_skin(crop, skin, solid, ppc)[..., None] ** f32(LOCAL / 2.2)
    return colour * light
''')
sub(C/"place_necklace.py",[("        colour = light.match(colour, crop, seen, solid)\n","        colour = light.shade(light.match(colour, crop, seen, solid), crop, layers[\"skin\"] * (1 - hair), solid, ppc)\n")])
