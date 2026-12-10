# forge_state status

Snapshot for the next forge run (see the README, "Overnight 2026-12-09 -> 12-10").

- 2026-12-09 17:40 (lab PC): `best_skill.py` = `skills/lab_cell_0.1.4.py` (lab twin with walls + wrist guard: 32/50; camera twin: 0/50). `FAILURE_NOTES.md` and `lessons/` = `runs/forge_camera_opus` at the start of its round 1 (Opus, camera twin, started 17:25). Lessons L007-L009 were still `proposed` (blind verification running on the lab PC).
- 2026-12-10 10:40 (laptop): the camera-twin forge from this snapshot (5 Opus rounds) was started at 10:01 and stopped at 10:40, before round 0 finished (laptop unplugged); no new version. Found by hand instead (FAILURE_NOTES.md, last entry): the skill pinches lying dominoes across their length (~45 mm), the domino perception only counts a hold at the domino's width (20-31 mm), so the estimate stays on the table, the skill thinks the pick failed and opens the hand; the slips and shelf collisions follow. Same as real trial 3. To resume: the README's laptop command again (it starts from this snapshot, notes included).
