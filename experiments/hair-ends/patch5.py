import sys; from pathlib import Path
exec(open("experiments/hair-ends/patch.py").read().split("C = Path")[0])
sub(Path(sys.argv[1]) / "place_necklace.py", [("seen_cm = length_cm - BEHIND_CM + 2 * PAST_CM", "seen_cm = length_cm - BEHIND_CM + sum(on)")])
