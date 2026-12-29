"""Option 2 trial: give the flat product photo depth, then turn each piece by its angle on the neck.

    composite\\auto\\.venv\\Scripts\\python composite\\auto\\depth.py PERSON_FOLDER OUT_FOLDER [side_degrees] [light_strength] [shape]

Wide necklace only. Beads are found automatically. Hidden sides are not in the photo: they are filled with darkened edge gold.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import compose as base

cv2.setNumThreads(1)
f32 = np.float32
LIGHT = 0.0           # 0 keeps the product photo's own light; 1 relights fully from the direction found in the portrait
SHAPE = False         # give each teardrop its own thickness, raised centre and tilt
CHEST = 11.0          # degrees the chest leans back, so the lower edges of the front pieces show
END_BACK = 25.0       # degrees the last pieces lean back along the necklace as it goes round the neck


def find_beads(product, mask, per_cm):
    """Round shapes in the photo: x, y, radius."""
    k = 90 / per_cm
    grey = cv2.cvtColor(cv2.resize(product, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    found = cv2.HoughCircles(cv2.GaussianBlur(grey, (0, 0), 1.5), cv2.HOUGH_GRADIENT_ALT, 1.5, 18, param1=200, param2=0.75,
                             minRadius=9, maxRadius=45)
    found = np.zeros((0, 3)) if found is None else found[0] / k
    return np.array([c for c in found if mask[int(c[1]), int(c[0])] > 128], float).reshape(-1, 3)


def drop_outline(x, y, r, angle, tip, n=72):
    """Outline of a teardrop: a round body with straight sides running to a point `tip` radii away at `angle`."""
    open_half = np.arccos(1 / tip)
    arc = np.linspace(angle + open_half, angle + 2 * np.pi - open_half, n * 3 // 4)
    body = np.c_[x + r * np.cos(arc), y + r * np.sin(arc)]
    point = np.array([x + tip * r * np.cos(angle), y + tip * r * np.sin(angle)])
    k = np.linspace(0, 1, n // 8 + 2)[1:, None]
    return np.vstack([body, body[-1] + (point - body[-1]) * k, (body[0] + (point - body[0]) * k)[::-1]])


def dome_radius(grey, x, y, r):
    """Radius of the smooth dome inside a found circle: it ends where the rope pattern of the rim begins."""
    ring, turn = np.linspace(0.4, 1.0, 31), np.linspace(0, 2 * np.pi, 180, endpoint=False)
    look = cv2.remap(grey, (x + r * ring[:, None] * np.cos(turn)).astype(f32), (y + r * ring[:, None] * np.sin(turn)).astype(f32),
                     cv2.INTER_LINEAR).astype(f32)
    wide = np.hstack([look[:, -9:], look, look[:, :9]])
    fine = np.abs(look - cv2.blur(wide, (15, 1))[:, 9:-9])
    pattern = np.convolve(np.pad(np.median(fine, 1), 1, "edge"), np.ones(3) / 3, "valid")
    low, high = np.percentile(pattern[:10], 30), pattern[8:].max()
    start = np.flatnonzero((pattern > low + 0.4 * (high - low)) & (ring > 0.6))
    return r * (ring[start[0]] if len(start) and high > 1.6 * low + 1 else 0.95)


def turned_necklace(kind, person, side_degrees):
    import build
    import server
    comp = {c["id"]: c for c in server.all_records()["composites"]}[1]
    spec = json.loads((base.ROOT / "composite/option_test/necklace.json").read_text())["wide"]
    ppc, side = person["px_per_cm"], person["crop_px"]
    left, right = person["hide_left"], person["hide_right"]
    reach = {**person, "hide_left": [left[0] - 0.3 * ppc, left[1] - base.PAST_CM * ppc],
             "hide_right": [right[0] + 0.3 * ppc, right[1] - base.PAST_CM * ppc]}
    product = cv2.imread(str(server.IMAGES / comp["necklace"]))
    curve, scale, info = build.wide_curve(comp, product, reach, spec["worn_width_cm"])
    sys.argv = ["place_necklace", str(base.ROOT / "composite/settings.json"), str(OUT / "work")]
    import place_necklace as pn
    product, mask = base.clean_matte(product, pn.cut_out(product))
    half = lambda m: cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    product, mask = half(product), half(mask)
    drops = np.array(json.loads((Path(__file__).parent / "wide-pieces.json").read_text())["teardrops"], float) / 2
    marks = np.vstack([np.array(comp["necklaceCurve"], float) / 2, drops[:, :2], drops[:, 3:]])
    turn, marks = build.turned(np.dstack([product, mask]), marks, info["turned_deg"])
    trace, bodies, tips = np.split(np.array(marks), [-2 * len(drops), -len(drops)])
    product, mask, scale = turn[..., :3], turn[..., 3], scale * 2
    per_cm = ppc / scale
    src, src_t, src_s = pn.smooth_curve(trace, 3.0)
    dst, dst_t, dst_s = pn.smooth_curve(build.resample(curve, 41), 1.0)

    def along(points):
        """Position along the traced line, distance out from it, and the line's direction there."""
        i = np.concatenate([((points[a:a + 3000, None] - src[None]) ** 2).sum(-1).argmin(1) for a in range(0, len(points), 3000)])
        rel, t = points - src[i], src_t[i]
        return src_s[i] + (rel * t).sum(1), rel[:, 1] * t[:, 0] - rel[:, 0] * t[:, 1], t

    ys, xs = np.nonzero(mask > 128)          # drawn at double size, so solid points still give soft edges
    pix = np.c_[xs, ys].astype(f32)
    s, d, line = along(pix)
    middle = src_s[src[:, 1].argmax()]
    outward = 1.0 if np.interp(middle, src_s, src_t[:, 0]) * 1 > 0 else -1.0      # below the line at the front is outward
    beads = find_beads(product, mask, per_cm)
    bs, bd, bt = along(beads[:, :2].astype(f32))
    # in the row of domes a circle inside another is only a reflection, and two on one bead are one bead
    keep = []
    for j in np.argsort(-beads[:, 2]):
        if bd[j] * outward < 0 and any(np.hypot(*(beads[j, :2] - beads[k, :2])) < 0.7 * beads[k, 2] for k in keep):
            continue
        keep.append(j)
    beads, bs, bd, bt = beads[keep], bs[keep], bd[keep], bt[keep]

    # height above the skin side, in photo pixels
    edge = cv2.distanceTransform((mask > 128).astype(np.uint8), cv2.DIST_L2, 5)
    plate = 0.16 * per_cm
    height = plate * np.sqrt(np.clip(1 - (1 - np.clip(edge / plate, 0, 1)) ** 2, 0, 1))
    colour = product.copy()
    centre = dst[dst[:, 1].argmax()][0]
    half_width = np.ptp(dst[:, 0]) / 2

    def pose(at):
        """Place on the neck and both turning angles, for positions along the necklace."""
        t = dst_s[dst[:, 1].argmax()] + (at - middle) * scale
        p = np.c_[np.interp(t, dst_s, dst[:, 0]), np.interp(t, dst_s, dst[:, 1])]
        v = np.c_[np.interp(t, dst_s, dst_t[:, 0]), np.interp(t, dst_s, dst_t[:, 1])]
        p += v * (t - np.clip(t, 0, dst_s[-1]))[:, None]
        w = np.clip((p[:, 0] - centre) / half_width, -1, 1)
        out = np.c_[-v[:, 1], v[:, 0]]
        side_turn = np.radians(side_degrees) * np.abs(w) * np.abs(out[:, 0])
        if SHAPE:
            side_turn = side_turn - np.radians(CHEST) * np.clip(out[:, 1] * outward, 0, 1) ** 2
        return p, v, out, side_turn, np.radians(END_BACK) * w * np.abs(w)

    _, b_v, b_out, b_turn, b_back = pose(bs)
    lamp = np.array(person["light_from"], float)
    lamp[2] = max(lamp[2], 0.6 * np.hypot(*lamp[:2]))
    lamp /= max(np.linalg.norm(lamp), 1e-6)
    shine_at = lamp + (0, 0, 1)               # a mirror-like ball shines halfway between the light and the camera
    shine_at = LIGHT * shine_at[:2] / np.linalg.norm(shine_at)
    grey = cv2.cvtColor(product, cv2.COLOR_BGR2GRAY)
    rows = bd * outward < 0
    rim_radius = beads[:, 2].copy()
    if LIGHT:
        found = np.array([dome_radius(grey, *b) if row else b[2] for b, row in zip(beads, rows)])
        print("smooth dome is %.2f of the found circle (%.2f to %.2f)" % (np.median((found / beads[:, 2])[rows]),
              (found / beads[:, 2])[rows].min(), (found / beads[:, 2])[rows].max()))
        beads[:, 2] = found
    if SHAPE:
        view, taken = product.copy(), np.zeros(mask.shape, np.uint8)
        for (x, y, _), r0, inner in zip(beads, rim_radius, rows):
            if inner:
                cv2.circle(taken, (int(x), int(y)), int(r0), 255, -1)
        lean = np.random.default_rng(4)
        for k, ((x, y), r, point) in enumerate(zip(bodies, drops[:, 2], tips)):
            angle, tip = np.arctan2(point[1] - y, point[0] - x), np.hypot(point[0] - x, point[1] - y) / r
            edge_line = np.round(drop_outline(x, y, r, angle, tip)).astype(np.int32)
            cv2.polylines(view, [edge_line], True, (0, 0, 255), 3)
            cv2.putText(view, str(k + 1), (int(x) - 15, int(y) + 10), 0, 1, (255, 60, 0), 3)
            piece = np.zeros_like(taken)
            cv2.fillPoly(piece, [edge_line], 255)
            piece = (piece > 0) & (taken == 0) & (mask > 128)
            taken[piece] = 255
            x0, x1, y0, y1 = edge_line[:, 0].min() - 2, edge_line[:, 0].max() + 3, edge_line[:, 1].min() - 2, edge_line[:, 1].max() + 3
            piece = piece[y0:y1, x0:x1]
            into = cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 5) / r
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(f32)
            q = -((gx - x) * np.cos(angle) + (gy - y) * np.sin(angle)) / r        # towards the round end
            u = (-(gx - x) * np.sin(angle) + (gy - y) * np.cos(angle)) / r
            slab = 0.2 * per_cm * np.sqrt(np.clip(1 - (1 - np.clip(into / 0.16, 0, 1)) ** 2, 0, 1))   # thick, rounded edge
            bowl = -0.06 * per_cm * np.clip((into - 0.16) / 0.12, 0, 1)                    # petals lie lower than the edge
            middle_dome = 0.34 * r * np.sqrt(np.clip(1 - (u / 0.34) ** 2 - ((q + 0.1) / 0.55) ** 2, 0, 1))
            tilt = np.radians(lean.uniform(-4, 4) + (5 if k % 2 else -5))
            nod = np.radians(lean.uniform(-4, 4))
            shape = slab + bowl + middle_dome + (np.tan(tilt) * u + np.tan(nod) * q) * r
            height[y0:y1, x0:x1][piece] = np.maximum(shape, 0.3 * plate)[piece]
        cv2.imwrite(str(OUT / "work" / "drops.jpg"), cv2.resize(view[ys.min():ys.max(), xs.min():xs.max()], None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))
        if CHECK:
            sys.exit(0)
        # the drops now carry their own shape; keep the found circles for the domes and the hanging balls only
        keep = (bd * outward < 0.12 * per_cm) | (bd * outward > 0.8 * per_cm)
        beads, bs, bd, bt, b_v, b_out, b_turn, b_back = (m[keep] for m in (beads, bs, bd, bt, b_v, b_out, b_turn, b_back))
    order = np.argsort(-beads[:, 2])          # big shapes first, their raised centres after
    for j in order:
        x, y, r = beads[j]
        inner = bd[j] * outward < 0           # the row of domes lies inside the traced line
        lift = 0.75 if inner else (0.22 if r > 0.26 * per_cm else 0.6)
        x0, x1, y0, y1 = int(x - r), int(x + r) + 2, int(y - r), int(y + r) + 2
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(f32)
        qx, qy = (gx - x) / r, (gy - y) / r
        rho = qx ** 2 + qy ** 2
        inside = rho < 1
        dome = np.sqrt(np.clip(1 - rho, 0, 1))
        patch = height[y0:y1, x0:x1]
        patch[inside] = np.maximum(patch, plate * 0.9 + lift * r * dome)[inside]
        if inner:                             # a mirror-like ball keeps its shine facing the light as it turns
            t = bt[j]
            n = np.array([-t[1], t[0]])
            a_s, a_d = qx * t[0] + qy * t[1], qx * n[0] + qy * n[1]
            m_d = a_d * np.cos(b_turn[j]) + dome * np.sin(b_turn[j]) * outward
            m_s = a_s * np.cos(b_back[j]) + dome * np.sin(b_back[j])
            m_d, m_s = m_d - shine_at @ b_out[j], m_s - shine_at @ b_v[j]
            grow = np.maximum(np.hypot(m_d, m_s) / 0.93, 1)
            m_d, m_s = m_d / grow, m_s / grow
            shine = cv2.remap(product, (x + r * (m_s * t[0] + m_d * n[0])).astype(f32), (y + r * (m_s * t[1] + m_d * n[1])).astype(f32),
                              cv2.INTER_LINEAR)
            soft = np.clip((1 - np.sqrt(rho)) / 0.12, 0, 1)[..., None]
            area = colour[y0:y1, x0:x1]
            area[:] = (area * (1 - soft) + shine * soft).astype(np.uint8)
    height = cv2.GaussianBlur(height.astype(f32), (0, 0), 1.2)

    # draw every point where the turned necklace puts it; the nearest surface wins
    p, v, out, side_turn, back = pose(s)
    out = out * outward
    d = d * outward
    h = height[ys, xs]
    rgb = colour[ys, xs].astype(f32)
    if LIGHT:
        # which way each point faces, on the necklace and then as seen by the camera
        gy, gx = np.gradient(height)
        nx, ny = -gx[ys, xs], -gy[ys, xs]
        length = np.sqrt(nx ** 2 + ny ** 2 + 1)
        n_s = (nx * line[:, 0] + ny * line[:, 1]) / length
        n_d = (ny * line[:, 0] - nx * line[:, 1]) / length * outward
        n_z = 1 / length
        n_d, n_z = n_d * np.cos(side_turn) + n_z * np.sin(side_turn), n_z * np.cos(side_turn) - n_d * np.sin(side_turn)
        n_s, n_z = n_s * np.cos(back) + n_z * np.sin(back), n_z * np.cos(back) - n_s * np.sin(back)
        facing = (n_s * (v @ lamp[:2]) + n_d * (out @ lamp[:2]) + n_z * lamp[2]).clip(0, 1)
        shade = (0.35 + 0.65 * facing) / (0.35 + 0.65 * lamp[2])
        # little light reaches the gaps: points lying lower than what surrounds them
        around = cv2.GaussianBlur(height, (0, 0), 0.07 * per_cm)
        gap = np.clip((around - height) / (0.09 * per_cm), 0, 1)[ys, xs]
        rgb *= (np.clip(shade, 0.45, 1.25) ** LIGHT * (1 - 0.5 * LIGHT * gap))[:, None]
        rgb = np.clip(rgb, 0, 255)
    size = side * 2
    near = np.full(size * size, -1e9, f32)
    canvas, cover = np.zeros((size * size, 3), f32), np.zeros(size * size, f32)
    for level in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        hh = h * level
        shift = (d * np.cos(side_turn) + hh * np.sin(side_turn)) * scale
        q = (p + out * shift[:, None] + v * (hh * np.sin(back) * scale)[:, None]) * 2
        depth = (hh * np.cos(side_turn) - d * np.sin(side_turn)).astype(f32) - (0 if level == 1 else 0.6)
        rank = np.argsort(depth)
        dim = 1.0 if level == 1 else 0.35 + 0.25 * level
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cx, cy = np.floor(q[:, 0]).astype(int) + dx, np.floor(q[:, 1]).astype(int) + dy
            ok = rank[((cx >= 0) & (cx < size) & (cy >= 0) & (cy < size))[rank]]
            cell = cy[ok] * size + cx[ok]
            win = depth[ok] - 0.01 * (dx + dy) >= near[cell]
            ok, cell = ok[win], cell[win]
            near[cell] = depth[ok] - 0.01 * (dx + dy)      # sorted, so the last write is the nearest
            canvas[cell], cover[cell] = rgb[ok] * dim, 1.0
    canvas, cover = canvas.reshape(size, size, 3), cover.reshape(size, size)
    small = lambda m: cv2.resize(m, (side, side), interpolation=cv2.INTER_AREA)
    alpha = small(cover)
    colour = small(canvas * cover[..., None]) / np.maximum(alpha, 1e-3)[..., None]
    print(len(beads), "round shapes; largest turn %.0f degrees" % np.degrees(side_turn.max()))
    return colour.astype(f32), alpha.astype(f32), build.resample(curve, 41)


if __name__ == "__main__":
    PERSON, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    degrees = float(sys.argv[3]) if len(sys.argv) > 3 else 58.0
    LIGHT = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    SHAPE = len(sys.argv) > 5 and sys.argv[5].startswith("shape")
    CHECK = SHAPE and sys.argv[5] == "shape-check"      # only draw the outlines found, for checking
    (OUT / "work").mkdir(parents=True, exist_ok=True)
    for name in ("person.json", "crop.png", "layers.npz"):
        shutil.copy(PERSON / name, OUT / name)
    base.hang_necklace = lambda kind, person: turned_necklace(kind, person, degrees)
    base.KEEP_DARK = LIGHT > 0
    base.CONTRAST = 0.9 if SHAPE else 1.0
    base.compose(OUT, "wide")
