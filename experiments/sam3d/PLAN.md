# SAM 3D Body test (written 2026-12-29, before any result)

Question: does it tell the body's turn better than the MediaPipe pose model in the app?

Run: `kaggle_body_cell.py` with `body-photos.zip`. Result: `body_results.zip` (3D body, camera and 70 points per photo; read plain, mirrored, and with a longer lens).

Known sideways move the pendant needs, in cm (+ is right), from the marked throat hollows and traced real chains:
p2 -1.5, p3 +0.6, p4 -0.9, p5 -0.1, p6 +1.4, p7 0.0, w2 -0.3, w5 +3.5, w6 -6.7, w7 0.0, w8 -0.1
(p photos: with the app's chain ends; w photos: with the real chain ends; the p7 value with ends on the skin edge.)

Keep it only if, over these 11 people:
1. the average error of the move is clearly below the app's now, and w6 and p7 are both right (the app cannot do both);
2. plain and mirrored readings agree within about 5 degrees;
3. it does not make any person who is right today more than 0.5 cm worse.

Also look at: chain ends and throat hollow read from the 3D body itself, against the real ones on w2, w5-w8; and w1, w3, w4, w9, where the app finds no face.
Cost to weigh: needs a GPU, access by request, Meta's own SAM licence.
