import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0])
sub(Path(sys.argv[1]) / "place_necklace.py", [
('for end, seen, far, on in ((curve[0], "hide_left", turn < 0, past(person)[0]), (curve[-1], "hide_right", turn > 0, past(person)[1])):',
 'for end, seen, far, how in ((curve[0], "hide_left", turn < 0, person["hide_how"][0]), (curve[-1], "hide_right", turn > 0, person["hide_how"][1])):'),
('- (0, on * person["px_per_cm"]) - end', '- (0, PAST_CM * person["px_per_cm"]) - end'),
('if far else 1.0))', 'if far and not how.startswith("beside hair") else 1.0))      # a bare corner is in view, also on the far side')])
