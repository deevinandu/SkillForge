# Real trials on the lab arm (iam-bashful), 2026-12-11: lying dominoes

Text records copied from `runs/real/<session>/` (ignored by git): `episodes.jsonl`, `real.json` (operator label and
note, safety limits, stop reason), `report.json`, `live.log` (step, tool position, finger reading, j4/j6 every 0.2 s).
`terminal/` has each launcher's console output. Arrays (`.npz`) and videos (`.gif`) stay on the lab PC; MP4 cuts of
trials 22, 23 and 25 are in `runs/real/videos/` on the lab PC. Finger readings: add 17 mm for the real opening.

| Trial | Skill | Seed | Stood | Ended by | What happened |
|---|---|---|---|---|---|
| 14 | 0.4.2.A (laptop A night_A5_r2) | 20 | 1 | self-motion guard (1.85) | D4 freed from the base for the first time; ~2 min grasping a phantom record at x 0.577 |
| 15 | 0.4.2.A | 20* | 2 | operator e-stop | stood on spots 3 and 2; then went for a ghost by the right shelf (0.43, -0.25). *started from trial 14's end state |
| 16 | 0.4.2.A | 28 (all flat) | 0 | - | held a domino over spot 4 at the j6 cap ~25 s, opened 13 cm up |
| 17 | 0.4.2.A | 20 | 0 | arm controller (BridgeError) | j4 -2.99 reaching back toward the base |
| 18 | 0.4.2.A | 20 | 0 | operator e-stop | stop-go jerking: runtime IK flipped between two postures for one hover |
| 19 | 0.4.3.hw | 20 | 0 | timeout | no jerk/ghost/j4 stop; re-grasps at staging closed ~1.5 cm above the flat domino (released record never re-measured: perception fixed) |
| 20 | 0.4.3.hw | 26 | 0 | self-motion guard (1.95) | width grasp after staging, lowering onto spot 4 |
| 21 | 0.4.3.hw | 26 | 1 | jerk guard (6.0) | D4 stood on spot 4; j1/j3 shudder leaving it |
| 22 | 0.4.3.hw | 26 | 1 | jerk guard (9.5) | D4 stood on spot 4 within 2 mm; same shudder |
| 23 | 0.4.4.hw | 26 | 1 | jerk guard (11.1) | D4 stood on spot 4; same shudder (j1/j3 at the 0.4 rad/s cap); j5 held ~30 s |
| 24 | 0.4.4.hw | 26 | 0 | force stop | first real-arm run at 0.25 rad/s joints; j5 held at 0.20 rad 36-72 s (audible); D4 to staging |
| 25 | 0.4.4.hw | 26 | 2 (1 at end) | operator | D4 stood on spot 4 (126 s), knocked over ~190 s by the open fingers re-gripping the domino lying at spot 3; D3 stood on spot 3 (341 s), standing at the end; no shudder all run |
| 26 | 0.4.5.hw | 26 | 0 | operator (window closed) | D4 picked, staged, re-gripped across the width, then over spot 4 it rotated upright and OPENED AT 12.5 cm (twice, re-picking in between); the soft-release/finger-cap change broke the stand: do not use 0.4.5.hw on the arm |
