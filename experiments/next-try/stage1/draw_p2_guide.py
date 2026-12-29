"""Preview of the guide line the Kaggle cell draws on p2-crop.jpg (same points, 0-1000 of the crop).
Each end runs along the skin to the point where the background starts."""
from PIL import Image, ImageDraw

PTS = [(374, 258), (379, 300), (386, 345), (397, 388), (416, 428), (445, 466), (482, 498), (527, 516), (575, 519),
       (627, 505), (678, 473), (724, 431), (764, 383), (795, 335), (815, 288), (830, 250), (842, 204)]

def smooth(p, n=12):
    p = [p[0], *p, p[-1]]
    return [tuple(0.5 * (2*b[k] + (c[k]-a[k])*t + (2*a[k]-5*b[k]+4*c[k]-d[k])*t*t + (3*b[k]-a[k]-3*c[k]+d[k])*t**3) for k in (0, 1))
            for a, b, c, d in zip(p, p[1:], p[2:], p[3:]) for t in (i/n for i in range(n+1))]

im = Image.open("next-try/stage1/p2-crop.jpg").convert("RGB")
s = im.width / 1000
ImageDraw.Draw(im).line([(x*s, y*s) for x, y in smooth(PTS)], fill=(255, 0, 255), width=round(5*s), joint="curve")
im.save("next-try/stage1/p2-guide.png")
