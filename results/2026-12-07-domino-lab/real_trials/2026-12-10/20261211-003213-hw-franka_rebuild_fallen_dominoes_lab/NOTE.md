# Domino trial 12 (0.1.8, data run), 2026-12-11 00:32
Label: failure, grasp_miss (operator stopped it at ~215 s). Video lost (window closed while the GIF was written); arrays and live.log kept.

- Real trial 12 (0.1.8 = the lab PC round-2 code with the wrist fix, data run at bar 0, seed 20, 2026-12-11
  00:32, operator stop at ~215 s; label grasp_miss; arrays + live.log kept, video lost). Readings are + 17 mm.
  - The WRIST FIX HELD on the real arm: j6 never above 2.60 (its own cap); no swing, freeze or shake.
  - t 14-62: three closes 7.5-8.4 cm ABOVE the table, near the base (0.34, 0.07) and (0.27-0.29, -0.03..-0.02),
    with j4 at -2.98..-3.00: the hand could not get down there with j6 held at 2.60, and it closed on air anyway.
    Never close unless the hand reached its grasp height; never plan picks at x < 0.32.
  - t 78-100: a LENGTH pinch held a domino (reading 32.9 = ~50 mm), carried it and stood it near (0.38, 0.00):
    standing in the live frame, but ~6 cm short of spot_domino_1 (x 0.44).
  - t 115-180: four pinches from above on domino_4 lying on its NARROW side at (0.37, 0.11), z 0.017, each closing
    to 0 (the 16.2 mm thickness: impossible with the 17 mm gap). Same pinch, same spot, repeated. Tip it flat or
    pinch its length after the first miss; never repeat a pinch that closed to 0.
  - t 197-215: went to (0.55, -0.23) beside the right-hand shelf, where there is no domino, and closed on nothing:
    a ghost detection near the shelf. Ignore detections within ~4 cm of a shelf, or confirm them twice.
