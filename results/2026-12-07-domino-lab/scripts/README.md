# Placement helpers (lab PC, 2026-12-11)
Used before every real domino trial. Capture a frame first:
`python -m skillforge.real camera --extrinsics results/2026-12-07-domino-lab/lab_camera/T_world_cam.json --width 1280 --height 720 --out runs/real/camera/<stamp>`
- `placement_check.py <frame dir> <seed>`: per domino, distance to its seed target, measured height (flat ~17 mm,
  narrow side ~26 mm) and the turn needed.
- `placement_targets.py <frame dir> <seed> <out.png>`: the seed's target footprints drawn in green on the camera image,
  labelled FLAT / SIDE, for the operator to place against (the table markings were wiped on 2026-12-11).
