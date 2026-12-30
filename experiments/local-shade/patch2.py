import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0]); C=Path(sys.argv[1])
t=(C/"light.py").read_text(encoding="utf-8"); i=t.index("def on_skin("); head=t[:i].rstrip()+"\n"
head=head.replace("LOCAL = 1.0             # how fully each part follows the light on the skin beside it; 0 switches this off\n","LOCAL = 0.9             # how fully each part follows the light on the skin beside it; 0 switches this off\nTINT = 0.5              # share of the shadow's own colour that is taken over: light in a shadow comes off the skin and is warmer\n")
(C/"light.py").write_text(head+'''

def on_skin(crop, skin, solid, ppc):
    """The light on each part of the piece, compared with its well lit parts, for blue, green and red. Read from the bare skin around it: skin has one colour, so darker skin there means less light."""
    linear = np.clip(crop / 255, 0, 1).astype(f32) ** f32(2.2)
    blur = lambda m, cm: cv2.GaussianBlur(m.astype(f32), (0, 0), cm * ppc)
    skin = (skin > 0.6).astype(f32)
    guess, trust = np.zeros_like(linear), np.zeros_like(skin)
    for cm in (0.35, 0.9, 2.5):              # the nearest skin counts first; where there is none, skin further away
        near = blur(skin, cm)
        here = np.clip(near / 0.25, 0, 1) * (1 - trust)
        guess += (here / np.maximum(near, 1e-4))[..., None] * blur(linear * skin[..., None], cm)
        trust += here
    known = solid & (trust > 0.5)
    if known.sum() < 0.5 * solid.sum():      # hardly any bare skin beside the piece: nothing to read
        return np.ones_like(linear)
    grey = lambda m: m @ f32([0.0722, 0.7152, 0.2126])
    guess = guess / np.maximum(trust, 1e-3)[..., None]
    lit = known & (grey(guess) >= np.percentile(grey(guess)[known], 75))
    usual = np.median(guess[lit], 0)
    ratio = np.maximum(guess, 1e-4) / np.maximum(usual, 1e-4)
    level = np.clip(grey(guess) / max(float(grey(usual)), 1e-4), 0.04, 1.1)[..., None]
    tint = np.clip(ratio / np.maximum((grey(guess) / max(float(grey(usual)), 1e-4))[..., None], 1e-4), 0.4, 2.0)
    light = level ** f32(LOCAL) * tint ** f32(TINT)
    sure = np.clip(trust, 0, 1)[..., None]
    return light * sure + 1 - sure


def shade(colour, crop, skin, solid, ppc):
    """The piece darkened where the skin beside it is in shadow."""
    return colour * on_skin(crop, skin, solid, ppc) ** f32(1 / 2.2)
''',encoding="utf-8")
