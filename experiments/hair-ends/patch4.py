import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0]); C = Path(sys.argv[1])
sub(C / "place_necklace.py", [
("def place(info, person, length_cm):\n", '''def past(person):
    """How far each end runs on behind the neck, in cm. Ends from the older search lie lower on the neck and are hidden by hair: they run further."""
    return [0.9 if "older search" in h else PAST_CM for h in person["hide_how"]]


def place(info, person, length_cm):
'''),
("    a, b = left + (-0.3 * ppc, -PAST_CM * ppc), right + (0.3 * ppc, -PAST_CM * ppc)", "    on = past(person)\n    a, b = left + (-0.3 * ppc, -on[0] * ppc), right + (0.3 * ppc, -on[1] * ppc)"),
("    for end, seen, far in ((curve[0], \"hide_left\", turn < 0), (curve[-1], \"hide_right\", turn > 0)):", "    for end, seen, far, on in ((curve[0], \"hide_left\", turn < 0, past(person)[0]), (curve[-1], \"hide_right\", turn > 0, past(person)[1])):"),
("- (0, PAST_CM * person[\"px_per_cm\"]) - end", "- (0, on * person[\"px_per_cm\"]) - end")])
