"""Adds the size warning and the whole stones to a copy of the app. python patch.py COPY"""
import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0]); C=Path(sys.argv[1])
sub(C/"place_necklace.py",[
("import longer\n","import longer\nimport stones\n"),
("LIGHT = 0.7 ","""TOO_LONG = 1.3          # a cut-off chain in the photo may be this much longer than what shows in front, before the typed pendant width is doubted
STONE_CM = 0.4          # stones and beads are moved whole if the chain is at least this wide
LIGHT = 0.7 """),
("def rest(person, y):",'''def size_doubt(info, length_cm=LENGTH_CM):
    """The typed pendant width and the chain in the photo can contradict each other. Says so, with a width that would fit, or returns None."""
    if not info.get("pendant_cm") or not info["pendant"]:
        return None
    line, band = np.array(info["line"], float), info["band_px"]
    chain, front = arc(line)[-1] * info["pendant_cm"] / info["pendant_px"], length_cm - BEHIND_CM
    cut = not info["closed_loop"] and min(line[0, 1], line[-1, 1]) < band           # the photo ends before the chain does: it shows the front only
    if chain <= (TOO_LONG * front if cut else 1.1 * length_cm):
        return None
    fits = info["pendant_cm"] * 10 * (front if cut else length_cm) / chain
    return (f"the size looks wrong: with a pendant {info['pendant_cm'] * 10:.0f} mm wide, the chain in the photo is {chain:.0f} cm long, but "
            + (f"only about {front:.0f} cm of a {length_cm:.0f} cm necklace shows in front" if cut else f"the whole necklace is {length_cm:.0f} cm")
            + f"; about {fits:.0f} mm would fit. Was the pendant's height typed instead of its width, or is the chain longer")


def rest(person, y):'''),
("    if info.get(\"pendant_cm\") and info[\"pendant\"]:\n        i, j = info[\"pendant\"]\n",'''    round_parts = None
    if info["kind"] == "flexible" and info["band_px"] * k * scale >= STONE_CM * person["px_per_cm"]:
        round_parts = stones.made_of(product[..., 3], resample(line, 600), info["pendant"], info["band_px"] * k)[0]
    if info.get("pendant_cm") and info["pendant"] and round_parts is None:
        i, j = info["pendant"]
'''),
("    away = np.zeros(len(pix), bool)\n",'''    whose, far = np.full(len(pix), -1), np.zeros(0)
    if round_parts is not None:              # stones and beads stay whole: each is moved and turned in one piece
        band = info["band_px"] * k
        mine = stones.owner(pix, round_parts)
        size = np.maximum(np.bincount(mine, minlength=len(round_parts)), 1)
        fixed = np.bincount(mine, solid | (np.abs(d) > 1.2 * band), len(round_parts)) > 0.5 * size if info["pendant"] else np.zeros(len(round_parts), bool)
        edge = (xs == 0) | (ys == 0) | (xs == alpha.shape[1] - 1) | (ys == alpha.shape[0] - 1)
        torn = np.bincount(mine, edge, len(round_parts)) > 0.2 * band
        even = smooth(line, 900 * band / arc(line)[-1], 900)                 # the traced line zigzags from stone to stone
        even_s = arc(even)
        start = even_s[((src[np.abs(src_s - anchor_s).argmin()] - even) ** 2).sum(-1).argmin()]
        def to(t):
            t = anchor_d + np.asarray(t)
            m = [np.c_[np.interp(t, dst_s, c[:, 0]), np.interp(t, dst_s, c[:, 1])] for c in (dst, dst_t, dst_n)]
            return m[0] + m[1] * (t - np.clip(t, 0, dst_s[-1]))[:, None], m[1], m[2]
        which, put, turn, far = stones.lay(round_parts, fixed, torn, even, even_s, normals(even, centre), start, to, (anchor_d, dst_s[-1] - anchor_d), scale,
                                           (lambda c: low + (c - hold) * scale) if info["pendant"] else None)
        order = np.argsort(mine, kind="stable")
        first = np.searchsorted(mine[order], np.arange(len(round_parts) + 1))
        own = [order[first[w]:first[w + 1]] for w in which]
        rest_of_it = np.flatnonzero(fixed[mine])
        take = np.r_[rest_of_it, np.concatenate(own)].astype(int)
        whose = np.r_[np.full(len(rest_of_it), -1), np.repeat(np.arange(len(which)), [len(o) for o in own])]
        q, a = (pix[take] - round_parts[mine[take], :2]) * scale, turn[whose]
        rigid = put[whose] + np.c_[q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a), q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)]
        base = np.where((whose >= 0)[:, None], rigid, low + (pix[take] - hold) * scale if info["pendant"] else rigid)
        pix, ys, xs, near, s, d, h, tilt, back, v, out, lift, solid = (m[take] for m in (pix, ys, xs, near, s, d, h, tilt, back, v, out, lift, solid))
    away = np.zeros(len(pix), bool)
'''),
("    canvas, cover = np.zeros((high * big, 3), f32), np.zeros(high * big, f32)\n","    canvas, cover, stone = np.zeros((high * big, 3), f32), np.zeros(high * big, f32), np.full(high * big, -1)\n"),
("            canvas[cell], cover[cell] = rgb[ok] * dim, 1.0\n","            canvas[cell], cover[cell], stone[cell] = rgb[ok] * dim, 1.0, whose[ok]\n"),
("np.maximum(a, 1e-3)[..., None], a, curve, grow\n","np.maximum(a, 1e-3)[..., None], a, curve, grow, (stone.reshape(high, big)[1::2, 1::2], far)\n"),
("    colour, alpha, curve, grow = draw(","    colour, alpha, curve, grow, (whose, far) = draw("),
("    seen = (alpha * (1 - hair) * body * above).astype(f32)\n",'''    split = 0
    if len(far):
        above, split = stones.whole(above, (1 - hair) * body, alpha, whose, far)
    seen = (alpha * (1 - hair) * body * above).astype(f32)
'''),
('''"finish": finish,
''','''"finish": finish, "stones": len(far), "stones_at_the_edge": split,
'''),
('''    if grow > 1.15:
''','''    if size_doubt(info, length_cm):
        report["warnings"].append(size_doubt(info, length_cm))
    if grow > 1.15:
'''),
])
sub(C/"pipeline.py",[('''        info["cut_out"] = cut
''','''        info["cut_out"] = cut
        doubt = run(place_necklace.size_doubt, info)
'''),('''"cut_out": cut, "warnings": info["warnings"],''','''"cut_out": cut, "warnings": info["warnings"] + ([doubt] if doubt else []),''')])
sub(C/"page/index.html",[('''Check it: ${done.warnings.join("; ")}.`''','''Check it: ${done.warnings.join("; ")}${done.warnings.at(-1).includes("size looks wrong") ? "?" : "."}`'''),('''`Please check: ${done.warnings.join("; ")}.`''','''`Please check: ${done.warnings.join("; ")}${done.warnings.at(-1).includes("size looks wrong") ? "?" : "."}`''')])
