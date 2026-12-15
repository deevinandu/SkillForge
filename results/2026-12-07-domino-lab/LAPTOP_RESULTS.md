# Laptop forge results, night of 2026-12-10

One line per ACCEPTED round: <A|B|C> round <n>: <k>/50, <what changed>. The lab PC registers the best one.

A r4: 2/50 rejected; camera height bias corrected from known resting heights (ZFIX); best so far; arrive guard kept: yes
A r2: 4/50 rejected; night_A3 r2 (from the r4 line + stand guard, shelf-y cost): joint-space carry re-solved from several seed postures when it misses (JC_RESEED); best so far; arrive guard kept: yes
A night_A4 r1: 8/50 rejected; builds on A r2 (4/50): stand hover reached in joint space from the home-branch IK solution (JHOVER); best so far; arrive guard kept: yes
A night_A5 r2: 14/50 accepted; builds on A night_A4 r1 (8/50): side-lying dominoes near the base the relay can't reach are rolled flat with the closed-finger tip push first (TIP_FALLBACK); passes the gate; best so far; arrive guard kept: yes

## Camera-twin forges, 2026-12-11 (A: runs/cam_A1 on laptop A; B and C: see FAILURE_NOTES_cam_B/C.md for their focus)
One line per round that beats the best camera-twin score so far (start: 0/50).
A dec14_cam2 r8: 2/50 rejected; camera twin; stands each domino at its own lane point and pushes it over at once (TOPPLE_EACH) instead of building the row on the spots; first nonzero camera-twin score; arrive guard kept: yes
