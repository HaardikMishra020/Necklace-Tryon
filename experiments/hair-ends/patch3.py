import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0]); C = Path(sys.argv[1])
sub(C / "neck_ends.py", [("def ends(layers, chin, ppc):\n", '''def bare_beside_hair(layers, body, chin, end, sign, ppc):
    """Whether this corner is bare while hair touches the shoulder within 1.2 cm outside it: the necklace then goes under that hair."""
    hair, beside = layers["hair"] > 0.5, []
    for y in range(int(max(end[1] - 1.5 * ppc, 0)), int(end[1])):
        x = int(chin[0])
        while 0 < x < body.shape[1] - 1 and body[y, x]:
            x += sign
        a, b = sorted((x, x + sign * int(0.5 * ppc)))
        beside.append(hair[y, max(a, 0):max(b, 1)].mean() > 0.5)
    touch = False
    for x in range(int(end[0]), int(np.clip(end[0] + sign * 1.2 * ppc, 0, body.shape[1] - 1)), sign):
        rows = np.flatnonzero(body[int(max(end[1] - ppc, 0)):, x])
        if len(rows):
            top = int(max(end[1] - ppc, 0)) + rows[0]
            touch |= hair[max(top - int(0.2 * ppc), 0):top + 1, x].mean() > 0.5
    return len(beside) > 0 and np.mean(beside) < 0.4 and touch


def ends(layers, chin, ppc):
'''),
('            how[k] = "under hair"                # the older search may know better\n', '''            how[k] = "under hair"                # the older search may know better
        elif found[k] is not None and bare_beside_hair(layers, body, chin, found[k], sign, ppc):
            how[k] = "beside hair"
''')])
sub(C / "read_person.py", [('if "under hair" in how:', 'if "under hair" in how or "beside hair" in how:'),
('''                left, right = ends
''', '''                    elif how[k] == "beside hair":
                        aside, down = (older[k][0] - ends[k][0]) * (-1, 1)[k] / ppc, (older[k][1] - ends[k][1]) / ppc
                        ends[k], how[k] = (older[k], "beside hair, older search") if 0 < aside < 1.2 and 0 < down < 1.2 else (ends[k], "corner")
                left, right = ends
''')])
