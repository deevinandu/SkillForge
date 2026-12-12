## TWO_A franka_rebuild_2_fallen_dominoes_free 0.0.1 (from 0.0.0): 17/50
Change: I replaced the placeholder with a phase-machine skill (version 0.0.1) that stands each fallen domino. It pinches the domino near its top end with a tilted hand, lifts, rotates the hand rigidly so the domino becomes upright (L001's R1 = Rd1 Rd^T R0), lowers it onto the spot while servoing the observed xy, releases and backs off, then pushes the back domino over toward +x with the closed gripper.
The baseline timeout failures (nothing moved) came from there being no program at all. After that the main remaining failures were Franka joint-limit and elbow/shelf/post collisions, so I added a roll-aware choice of hand orientation. I also added re-laying of awkwardly oriented dominoes at a staging spot, and nudging of dominoes lying near the side shelves toward the centre.
Dev success went from 0
Why it still fails / next: gate failures ik_failure=31, collision=2 (earlier run, no failure summary was written)
Gate: ACCEPTED (passes paired gate vs 0.0.0: +17/-0 p=7.63e-06 < 0.1)

## TWO_A franka_rebuild_2_fallen_dominoes_free 0.0.2 (from 0.0.1): 28/50
Change: I raised the pinch-hand tilt from 1.0 to 1.2 rad and set version to 0.0.2. The target was ik_failure and arm-link collisions with the shelf and posts, which were the most common failures. The larger tilt leaves less hand rotation to do after the lift. Dev success went from 60% (18/30) to 70% (21/30) on one run each, so the gain is within noise. Three other attempts did not help: a heavier roll penalty gave 57%, nudging dominoes toward the centre gave 37%, and a tilt of 0.8 gave 7%.
Why it still fails / next: gate failures ik_failure=20, collision=2 (earlier run, no failure summary was written)
Gate: ACCEPTED (passes paired gate vs 0.0.1: +18/-7 p=0.0216 < 0.1)

## TWO_A franka_rebuild_2_fallen_dominoes_free 0.0.3 (from 0.0.2): 28/50
Change: I targeted the ik_failure and shelf/post arm-link collisions by sweeping the pinch tilt and the hand-rotation rate. Tilt 1.35 scored 67% (20/30), no better than 1.2. A rotation step of 0.04 scored 33% and 0.14 scored 50%, both worse than 0.08. So I reverted to tilt 1.2 and max_rot 0.08, the 0.0.2 values, and only bumped the version to 0.0.3. Dev success is 70% (21/30) before and 70% expected after, since the behaviour is unchanged. I found no real improvement, and the remaining failures need a change to the arm's approach geometry that I did not find.
Why it still fails / next: gate failures ik_failure=20, collision=2 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.2: +0/-0 p=1 (alpha 0.1))

## THREE_A franka_rebuild_3_fallen_dominoes_free 0.0.1 (from 0.0.0): 0/50
Change: (no rationale)
Why it still fails / next: gate failures ik_failure=29, timeout=12, collision=4, grasp_slip=3, wrong_placement=2 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## THREE_A franka_rebuild_3_fallen_dominoes_free 0.0.2 (from 0.0.0): 0/50
Change: I replaced the placeholder with a full generator-driven skill: push side-lying dominoes flat, nudge ones near the right shelf toward the lane, pinch a flat domino near its +z end, rotate the hand rigidly (R1 = Rd1·Rdᵀ·R0) so the domino stands upright, lower it onto its spot (far spot first), release, and finally knock the first domino over with the closed gripper.
It targets the baseline failure where nothing happened (timeout on every seed). The upright rotation now works (restood:domino_3 on about 5 of 6 dev seeds at tilt 0).
Dev success is 0/10 before and 0/10 after, so this version is not a gain. The remaining failures are ik_failure, link6/finger-table collisions when lowering the hand, shelf collisions on the right side, and grasp slips when the pinch is tilted.
The skill is NOT prov
Why it still fails / next: gate failures ik_failure=38, collision=12 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## THREE_A franka_rebuild_3_fallen_dominoes_free 0.0.3 (from 0.0.0): 3/50
Change: (no rationale)
Why it still fails / next: gate failures ik_failure=24, collision=22, grasp_slip=1 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.0: +3/-0 p=0.125 (alpha 0.1))

## FOUR_A franka_rebuild_fallen_dominoes_free 0.0.1 (from 0.0.0): 0/50
Change: (no rationale)
Why it still fails / next: gate failures exception=50 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## FOUR_A franka_rebuild_fallen_dominoes_free 0.0.2 (from 0.0.0): 0/50
Change: (no rationale)
Why it still fails / next: gate failures exception=49, sim_artifact=1 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## FOUR_A franka_rebuild_fallen_dominoes_free 0.0.3 (from 0.0.0): 0/50
Change: (no rationale)
Why it still fails / next: gate failures collision=24, ik_failure=23, object_dropped=3 (earlier run, no failure summary was written)
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_3_fallen_dominoes_free 0.0.1 (from 0.0.0 at 0%)
Change: 
Why it still fails / next: (no FAILURES.md written)
Gate: ACCEPTED (passes paired gate vs 0.0.0: +8/-0 p=0.00391 < 0.1)

## franka_rebuild_3_fallen_dominoes_free 0.0.2 (from 0.0.1 at 16%)
Change: I changed the pinch-hand tilt from 1.0 to 0.9 rad and the carry hover from 0.14 to 0.09 m, and set version 0.0.2. The target was ik_failure (arm-link collisions with shelves and posts). Dev success went from 10% (3/30) to 50% (15/30). In sweeps, tilt 1.2 gave 0%, 1.0 with carry 0.09 gave 17%, 0.9 gave 50% and 0.8 gave 37%. The lesson that a larger tilt is better (L003) did not carry over to the 3-domino task, and each result is a single dev run.
Why it still fails / next: Remaining dev failures are mostly ik_failure (12 of 30) plus a few collisions (3 of 30). The arm elbow (link3) hits frame_post_back and the hand hits shelf_2 and shelf_3 during the carry-to-upright rotation, and the event logs show repeated collision events before each ik_failure. These happen mostly for dominoes at the y edges (about |y| > 0.12), which are close to the shelves. The next attempt should check IK reachability of the place orientation for each candidate and choose the finger and yaw candidate per domino accordingly. It should also stage or nudge edge dominoes toward the centre before pinching, and sweep the tilt finely (0.85-0.95) with more seeds, since the dev results are noisy.
Gate: ACCEPTED (passes paired gate vs 0.0.1: +12/-5 p=0.0717 < 0.1)

## franka_rebuild_3_fallen_dominoes_free 0.0.3 (from 0.0.2 at 30%)
Change: I tried slowing the post-release backoff (step 0.015 to 0.007) to stop the hand from knocking over just-placed dominoes, which I suspected from the release-then-regrasp event sequences. It targeted ik_failure and collision. Dev success went from 50% (15/30) to 43% (13/30), which is within noise and no better, so I reverted it. The shipped behaviour is identical to 0.0.2 and only the version is bumped to 0.0.3, so I expect about 50% dev. I found no real improvement this round.
Why it still fails / next: Most remaining failures are ik_failure (12/30 dev, 26/50 gate) during the carry-to-upright phase, where the elbow (link3) hits frame_post_back or link5/link6 hit shelf_3, as the repeated collision events before each ik_failure show. They occur mostly for dominoes at the y edges (|y| > 0.12) and for the first stood domino. A second group is grasp_miss/grasp_slip followed by collision:left_finger-table on a re-grasp of domino_1, which suggests it fell or was knocked after release. Slowing the backoff did not help (43% vs 50%). The next attempt should check IK reachability of the pick and place orientations for each candidate before committing, stage edge dominoes toward the centre, and log why domino_1 is regrasped after release.
Gate: REJECTED (no significant gain vs 0.0.2: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_free 0.0.1 (from 0.0.0 at 0%)
Change: I replaced the placeholder with a generator-based phase program (version 0.0.1): flip side-lying dominoes flat, re-lay edge dominoes near the centre, pinch near one end with a tilted hand, rotate rigidly to upright, place far spot first, and push the back domino at the end.
The biggest change was my own Panda IK sent as joint targets, with null-space posture control and a tool offset calibrated at runtime. The env's ee-mode IK produced ik_failure and elbow collisions with shelf_back and the post on 9 to 10 of 10 dev seeds, and my IK removed ik_failure entirely.
I also recompute the carry-to-upright hand orientation from the observed hand and domino poses after the lift, and I give the grasp planner a penalty for hand-body positions near the shelves.
Dev success is 0/30 before (the placehol
Why it still fails / next: The remaining failures are mostly collision tags (27 of 30 dev seeds): the hand body (about 20 cm wide along the finger axis) or links 5 to 7 hit shelf_2, shelf_3, shelf_back or frame_post_back while hovering over or pinching the right-side (y below -0.1) and left-side (y above 0.15) dominoes.
The hand-body offset in the carry-to-upright pinch is fixed by the domino's long-axis direction (the hand body sits along +a), so a domino whose long axis points at the shelf cannot be grasped safely. The re-lay stage is meant to fix that, but I could not confirm it works because the runs only give the last six events.
With the first domino only, about half the seeds reach restood (tilt 0.9 and 1.1 gave the same count), so each of the four dominoes is roughly a coin flip and the chain needs all four. I do not know why a restood domino is often not standing at the end, or whether the final push topples the row.
Next attempt: add a debug channel that shows per-domino state, check reachability and hand-footprint clearance against the shelf and post boxes before each pinch, and make the re-lay more reliable (stage every edge domino at the centre with its long axis along +y). Also check the post-release standing test and the push height with the closed gripper.
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_free 0.0.1 (from 0.0.0 at 0%)
Change: 
Why it still fails / next: (no FAILURES.md written)
Gate: REJECTED (no significant gain vs 0.0.0: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_free 0.0.1 (from 0.0.0 at 0%)
Change: I replaced the do-nothing placeholder (0% dev, all timeouts) with a phase program that re-lays every lying domino flat at a staging spot with its long axis along +y, then pinches it near its top end and carries it to upright (R1 = Rz(yaw)·Rdᵀ·R0). It places far spots first and finally pushes the back domino.
The biggest fix for the ik_failure/collision wall was my own Panda IK sent as joint targets, with a tool offset calibrated at runtime, a clearance-to-fixtures check that picks tilt, finger sign and yaw per domino, and an integral term on the hand position error.
For dominoes whose fingers open along x it opens only slightly, lifts 6 cm, then opens fully, which stopped the hand knocking down the previously placed neighbour.
I also treat a domino as standing if R[2,2] > 0.8.
Dev success 
Why it still fails / next: The 4 remaining dev failures (seeds 100003, 100015 and two others) are all tagged collision and run to the 8000-step limit without success. In them the later stand attempts on domino_1/domino_2, the last and most crowded spots, end in grasp_slip/grasp_miss and left_finger/right_finger-table or hand-domino contacts, as the last events show. I believe a domino placed near its neighbour tips or gets bumped on back-off, and the re-grasp then fails. I have not confirmed that cause, and the table-finger contacts may come from a low hover during re-laying. Occasional link3/link4/link6-frame_post_back contacts also remain when the elbow swings toward +y for dominoes near y=+0.2. The next attempt should log which phase each failed attempt ends in, add a post-release check that nudges a leaning domino upright instead of re-grasping it, and make the elbow-clearance term in the IK stronger.
Gate: ACCEPTED (passes paired gate vs 0.0.0: +40/-0 p=9.09e-13 < 0.1)

## franka_rebuild_fallen_dominoes_free 0.0.1 (from 0.0.0 at 0%)
Change: 
Why it still fails / next: (no FAILURES.md written)
Gate: ACCEPTED (passes paired gate vs 0.0.0: +38/-0 p=3.64e-12 < 0.1)

## franka_rebuild_fallen_dominoes_free 0.0.2 (from 0.0.1 at 76%)
Change: I stopped the carry-failure case (the "carryfail" exception) from raising and ending the episode. It now logs the failure and falls through to the existing release-and-retry path, which allows up to 8 attempts per domino. Dev success was 90% (27/30) before and 90% after. The three exceptions in the 50-seed gate run were the ones this targets. On dev the one exception seed (100025) now fails as a collision instead, so the rate did not change. The version is 0.0.2.
Why it still fails / next: The remaining dev failures (seeds 100018, 100022 and 100025) are all collisions during the stand-one-domino phase. Seeds 100018 and 100025 show repeated grasp_slip and grasp_miss events, followed by a hand or link7 collision with a neighbouring domino. Seed 100022 is an elbow (link3) collision with the back frame post. The gate-run carryfail logs show the carry hover pose is marginal for dominoes near x≈0.43-0.54, y≈0.02: the hand ends 1-3 cm from the domino with the wrong tilt. Next attempt: check IK reachability and clearance for every candidate grasp (finger direction, yaw, tilt) and skip candidates whose cost is high. Also add a retry that re-lays the domino flat at the staging spot after a slip.
Gate: REJECTED (no significant gain vs 0.0.1: +2/-0 p=0.25 (alpha 0.1))

## franka_rebuild_fallen_dominoes_free 0.0.2 (from 0.0.1 at 76%)
Change: I changed the "carryfail" case, where the hand cannot reach the carry-to-upright pose within the timeout. It no longer raises and ends the episode. It now releases the domino and marks it, so the next attempt first re-lays it flat at the staging spot (at most twice) and then retries. The version is 0.0.2.
This targets the 3 exception failures in the gate run (seeds 28, 32, 33, 42). Dev success was 90% (27/30) before and 90% after, so there is no measurable gain.
On dev, the one exception seed (100025) now fails as a collision instead. The remaining failures are collisions on seeds 100018, 100022 and 100025.
Why it still fails / next: The remaining dev failures (seeds 100018, 100022, 100025) are all tagged collision and run to the 8000-step limit during the stand-one-domino phase. Seed 100018 shows repeated grasp_slip events followed by link7-domino_4 contact. Seed 100022 shows link3-frame_post_back (elbow) contacts and then finger-table contacts after grasp_miss. The gate-run carryfail logs show the hand stopping 1-3 cm from the domino with the approach axis far from the planned one (zh=[0.41,0.77,-0.49] vs z1=[0.34,0,-0.94]), so the wrist rotation to upright did not complete for dominoes near x 0.43-0.54, y about 0.02. Re-laying after a carryfail did not change the dev rate, so I could not confirm the staged retry fixes it. The next attempt should check IK reachability of the place orientation for each candidate before the grasp, and re-lay or nudge a domino after a grasp_slip, since a slipped domino ends up where the neighbouring domino or the post blocks the next grasp.
Gate: ACCEPTED (passes paired gate vs 0.0.1: +4/-0 p=0.0625 < 0.1)

## franka_rebuild_fallen_dominoes_free 0.0.4 (from 0.0.3 at 84%)
Change: I only bumped the version to 0.0.4; the behaviour is unchanged. I tried raising MAX_ATTEMPTS per domino from 6 to 9, which targets the collision failures that run to the 8000-step limit. Dev success was 90% (27/30) before and 90% (27/30) after, with the same three seeds failing, so I reverted it. The remaining failures are elbow and hand collisions during the stand phase, and a retry budget does not fix them. No real improvement was found.
Why it still fails / next: The remaining dev failures (seeds 100018, 100022, 100025) are all tagged collision and run to the 8000-step limit during the stand-one-domino phase. Seed 100018 shows repeated grasp_slip events on domino_1 and then a link7-domino_4 contact. Seed 100022 shows link3-frame_post_back elbow contacts, then finger-table contacts after grasp_miss. Seed 100025 shows hand-domino_3 contacts. I know this from the dev_eval event lists, and a larger attempt cap (6 to 9) changed nothing. The next attempt should log the phase at each collision, and it should score the arm and hand clearance of each candidate grasp before committing. It should also re-lay or nudge a domino after a grasp_slip so the next grasp starts from a clean pose.
Gate: REJECTED (no significant gain vs 0.0.3: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_free 0.0.4 (from 0.0.3 at 84%)
Change: I set the version to 0.0.4 and tried widening the arm-link clearance margin in `_clear_pen` from 0.05 to 0.08 m. This targets the elbow and link6 collisions with shelves and posts. Dev success was 90% (27/30) before and 90% (27/30) after, with a different set of three failing seeds, so there was no gain and I reverted the margin. The final behaviour is unchanged from 0.0.3, and only the version differs. No real improvement was found.
Why it still fails / next: The remaining failures are all tagged collision and run to the 8000-step limit during the stand-one-domino phase (`_stand`). Typical events are link6/link4-shelf or frame_post contacts (elbow swing for dominoes at y≈+0.14 to +0.2) and repeated grasp_slip/grasp_miss followed by hand-domino or link7-domino contacts (seeds 100018, 100025 and gate seeds 4, 20, 23, 25, 27, 38). I know this from the dev_eval and REPORT.md event lists. Raising the arm clearance margin from 0.05 to 0.08 only moved which seeds fail (100003 failed, 100018 passed), so the planner's IK/clearance scoring is not the lever. The next attempt should log the phase at each collision, nudge or re-lay a domino after a grasp_slip, and limit the retry loop so one stuck domino cannot consume the whole step budget.
Gate: REJECTED (no significant gain vs 0.0.3: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_free 0.0.4 (from 0.0.3 at 84%)
Change: I set the version to 0.0.4 and changed the retry order in `_main`. It now picks the unfinished domino with the fewest attempts, where before it always retried the first unfinished domino. This targets collision failures where one stuck domino uses the whole 8000-step budget. Dev success was 90% (27/30) before and 90% (27/30) after, with the same seeds failing (100018, 100022, 100025). So there was no measurable gain.
Why it still fails / next: The remaining failures are all tagged collision and run to the 8000-step limit during `_stand`, the grasp, carry and upright phase. The dominoes involved lie at y≈+0.14 to +0.2 or near the posts. Seeds 100022 and 100025 show repeated link3/link4/link6 contacts with frame_post_back and shelf_3, and seeds 100018 and 100025 show grasp_slip and grasp_miss followed by hand-domino contacts. I know this from the dev_eval event lists. Reordering retries across dominoes (0.0.4) did not change which seeds fail, so the cause is the arm configuration of the first grasp-and-carry, not the retry order. The next attempt should log the phase at each collision. It should also reject candidates whose carry path swings link3-link6 near the post or shelf, using a wider clearance check along the whole carry path rather than only at the waypoints. Finally it should re-lay a domino after a grasp_slip.
Gate: REJECTED (no significant gain vs 0.0.3: +2/-2 p=0.688 (alpha 0.1))


## HARDWARE lab Franka, measured on the real arm (2026-11-30 and 2026-12-07): read before changing the skill
This round's env is the LAB TWIN (skillforge.real.lab_twin), not the plain sim the earlier rounds used. It adds what the real lab arm does: a slow gripper (closes 5-8 control steps late), a 20 N force stop that ends the trial, and the tool speed limit.
- Late gripper, observed on the real arm: on 2026-11-30 the hand reached the domino within 1 mm (hand at x 0.625, y 0.103, z 0.028; domino estimated at 0.626, 0.104), then started lifting while the fingers were still 62 mm open (80 mm = fully open). The grasp missed. Before lifting, wait until the MEASURED gripper width has stopped shrinking and is near the domino's width, not a fixed number of steps.
- Front virtual wall (franka-interface, not the task file): the robot stops itself when the hand goes too far out. On 2026-11-30 it stopped with the hand at x 0.659. Keep the hand at x <= 0.62 and |y| <= 0.37 at all times, including during the final push.
- Camera vs arm, measured 2026-12-07 by touching four lying dominoes in guide mode: x agrees within -4..+9 mm (x was along each domino's long axis), y reads 1-4 mm higher on the arm than in the camera, every time. Grasps must tolerate about 5 mm of position error.
- Real camera sees lying-flat dominoes well (800-1000 depth points each, positions repeat within 1 mm between frames). A domino under the hand can be hidden from the camera: do not depend on seeing it again while the hand is over it.
- Real dominoes: 50.87 x 25.6 x 16.2 mm, 24 g (task: 50.7 x 25.1 x 15.7 mm). Real arm runs will use --speed 0.05 m/s (half the default).
- Lab-twin check of four_dominoes_v0.0.3 (the starting point of this run), seed 0: failed after 1272 steps with collision:link6-shelf_3, collision:link7-domino_1 and safety:force. It did restand domino_3 and domino_4.
Why it still fails / next: fix the shelf_3 collision and the force stop first, then make every lift wait for the measured gripper closure.

## CORRECTED TWIN of the new lab arm (2026-12-07, evening): the env from here on
Task tasks/franka_rebuild_fallen_dominoes_lab.json = the free task with the REAL cell: three shelves on the robot's RIGHT (tops 0.145 / 0.343 / 0.542 m, y -0.28..-0.45, x -0.20..0.61), ONE shelf on the LEFT (top 0.125 m, y +0.31..+0.45), frames behind both (y +-0.455, 0.62 m tall), table x 0..0.745 and y +-0.55, real domino 50.87 x 25.6 x 16.2 mm, 24 g. Env: skillforge.real.lab_twin:make_env_bashful = the measured gripper of this arm: fingers start ~0.3 s after a close command and close at ~39 mm/s (80 -> 16 mm takes ~2 s), and the reported gripper width only refreshes every 7 steps (0.35 s), so a width that has not changed for one or two steps does NOT mean the fingers stopped.
four_dominoes_v0.0.3 on this twin, seeds 0-9: 0/10. grasp_miss 5 (lifts before the fingers have closed), collision:link7-shelf_left 1, collision:link6-shelf_left 1, collision:link6-shelf_2 1, collision:hand-domino_1 2.
Why it still fails / next: wait for the gripper: after a close command, hold still until the reported width is at or below the domino's thickness/width plus a few mm AND has stayed there for at least 8 steps (or ~2.5 s have passed), before lifting; open the same way before moving away. Keep links 6/7 away from the LEFT shelf at 0.125 m (the old task had nothing there) when picking from the left start area (y ~ +0.12..+0.21).
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: I replaced the fixed 25/14/10-step gripper waits with `_grip`, which holds still until the measured finger width has settled (closed below 32 mm and still for 9 steps, or open to the commanded width), because the lab gripper closes late and slowly and the old skill lifted with open fingers (grasp_miss).
I added an exact test of the 20 cm-wide hand body against every other domino, standing ones weighted most, in `_clear_pen`. I also added a third pinch tilt (0.8), wider arm/hand margins to the thin shelves (ARM_M 0.11, HAND_M 0.045, weight 3), and a hold at 12 mm above the table while the held domino is not aligned with its spot.
These target the collision failures, where the hand body knocked a just-stood neighbour or the links hit shelf_2, shelf_3 and shelf_left.
Dev success went from 0% 
Why it still fails / next: The remaining 6/30 dev failures (seeds 100002, 100009, 100011, 100019, 100022, 100028) are mostly collision tags during the carry/place of domino_2 and domino_3. They are elbow/forearm contacts (link4/link5-shelf_2/shelf_3) when a domino lies near the right shelves, and finger-table or hand-domino contacts right after a `restood`/`grasp_slip` event pair at release, as the event lists show.
The release-time finger-table contact (100028, 100019) suggests the hand still presses down or drags the domino while the fingers open, which I did not resolve. The next attempt should log the phase at the force stop and check the wrist height and approach axis during release and backoff.
It should also score the whole carry path, not only waypoints, against the right shelves, and re-lay right-side dominoes at the staging spot first. Results are single dev runs with about 10 points of noise.
Gate: ACCEPTED (passes paired gate vs 0.1.0: +27/-0 p=7.45e-09 < 0.1)

## franka_rebuild_fallen_dominoes_lab 0.1.2 (from 0.1.1 at 54%)
Change: I made no behavioural change: 0.1.2 is 0.1.1 with only the version bumped, because both experiments failed to help. Deeper pinch (HOLD_OFF 0.016 to 0.021), aimed at grasp_slip, gave 23/30 (77%) against the 24/30 (80%) baseline, which is within noise. Wider shelf clearance (ARM_M 0.15, HAND_M 0.06, FIX_W 6), aimed at the shelf collisions, dropped dev success to 15/30 (50%) and added finger-table collisions after grasp_slip. Both were reverted. Dev success is 80% before and 80% after, since the shipped code is identical to 0.1.1.
Why it still fails / next: The remaining dev failures (seeds 100002, 100009, 100011, 100019, 100022, 100028) are mostly collision tags, and I know this from the dev_eval event lists. Two patterns recur: link4/link5/link6 touching shelf_2 or shelf_3 during the carry or place of a domino that lies near the right shelves, and a `grasp_slip` event followed by left/right_finger-table contact and a force stop on the retry. The slip-then-finger-table pattern points at the retry after a slip, where the hand descends onto a domino that has moved or tilted, and at release. I did not fix this, and widening shelf margins made it worse (50%), apparently because it pushes the planner to grasps that need more wrist reach and slip more. The next attempt should log the phase at the force stop. It should also re-observe the domino and re-plan with a lower, slower final descent after any grasp_slip, and score the whole carry path against the right shelves instead of only waypoints.
Gate: REJECTED (no significant gain vs 0.1.1: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_lab 0.1.2 (from 0.1.1 at 54%)
Change: I made no behavioural change: 0.1.2 equals 0.1.1 with the version bumped (the release-height threshold is now tied to BOTTOM_AIM, which gives the same 0.008 value). I tried releasing the domino 6 mm higher (BOTTOM_AIM 0.004 to 0.010) to avoid finger-table contact at release. It gave 22/30 (73%) against the 24/30 (80%) baseline on this run, so I reverted it. The target was the collision tags that follow a grasp_slip, and it did not help. Dev success is 80% before and 80% after.
Why it still fails / next: The remaining dev failures (seeds 100002, 100009, 100011, 100019, 100022, 100028) are collision or grasp_slip tags, and the dev_eval event lists show they start at a `grasp_slip` on domino_2 or domino_3 during the lift or carry phase. The retry after a slip then ends in link4/link5-shelf_2/shelf_3 contact (seeds 100009, 100011) or finger-table contact (100022, 100028), followed by a safety:force stop. Releasing the domino 6 mm higher did not remove the finger-table contacts (100028 and 100022 failed identically), so the contact is probably on the retry descent onto a domino that has moved or tilted, not at release. The next attempt should log the phase at the force stop. It should also re-observe and re-plan after any slip, descend more slowly onto the re-observed domino, and score the whole carry path against the right shelves.
Gate: REJECTED (regression: +0/-2 p=1 seeds vs best 0.1.1)

## franka_rebuild_fallen_dominoes_lab 0.1.2 (from 0.1.1 at 54%)
Change: I made no behavioural change: 0.1.2 is 0.1.1 with only the version bumped.
I tried a 10-step settle hold after the grip and a slower lift (step 0.015 to 0.008 m), aimed at grasp_slip during lift.
It gave 23/30 (77%) against the 24/30 (80%) baseline on the same dev seeds, which is within noise, so I reverted it.
Dev success is 80% before and 80% after, since the shipped code behaves like 0.1.1.
The remaining failures are collisions and slips that earlier rounds also failed to fix, so I did not repeat their experiments.
Why it still fails / next: The remaining dev failures (seeds 100002, 100009, 100010, 100011, 100019, 100022, 100028) are collision or grasp_slip tags in the lift, carry and retry phases of `_stand` for domino_2 and domino_3. I know this from the dev_eval event lists, which show a `grasp_slip` followed by link4/link5-shelf_2/shelf_3 contact or finger-table/hand-domino contact, then `safety:force`.
A slower lift with a settle hold did not change this (23/30 against 24/30), so the slip is probably not caused by lift acceleration. The retry after a slip is the likelier culprit, because it descends onto a domino that has moved or tilted while `self.sm` still holds the old smoothed position.
The next attempt should reset `self.sm` from the raw observation at the start of every `_stand` retry, and descend slowly onto the re-observed domino. It should also log `self.phase` at the force stop and score the whole carry path against shelf_2 and shelf_3. It should not retry deeper pinch, wider shelf margins, a higher release or a slower lift, which all failed.
Gate: REJECTED (no significant gain vs 0.1.1: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_lab 0.1.2 (from 0.1.1 at 54%)
Change: I made no behavioural change: 0.1.2 is 0.1.1 with only the version bumped.
I tried re-seeding the smoothed object positions (`self.sm`) from the raw observation at the start of every `_stand`, aimed at the stale position after a grasp_slip retry (the fix the last attempt proposed).
It gave 24/30 (80%) on the dev seeds, the same as the 0.1.1 baseline of 24/30 (80%), with the same failure types, so I reverted it.
Dev success is 80% before and 80% after.
Deeper pinch, wider shelf margins, a higher release, a slower lift and this re-seeding have now all failed, so the slip is probably not caused by stale state.
Why it still fails / next: The remaining dev failures (seeds 100002, 100009, 100019, 100021, 100022, 100028) are grasp_slip or collision tags, and the dev_eval event lists show they start with a `grasp_slip` on domino_2, domino_3 or domino_4 during the lift or carry phase of `_stand`.
Several slips come right after `restood:domino_N`, so the hand may be disturbing an already-placed neighbour or the slip event may fire on the wrong object; I have not confirmed which.
After a slip the retry ends in link4/link6-shelf_2/shelf_3 contact (100009, 100021) or finger-table contact (100028), then `safety:force`.
Re-seeding `self.sm` from the raw observation before each retry gave 24/30, the same as the baseline, so stale smoothed position is not the cause.
The next attempt should log the phase and which object the slip event names, check whether the slip is the hand brushing a standing neighbour during the carry, and plan the carry path against standing dominoes and shelves, not just waypoints.
It should not retry deeper pinch, wider shelf margins, a higher release, a slower lift or the `sm` re-seed.
Gate: REJECTED (no significant gain vs 0.1.1: +0/-0 p=1 (alpha 0.1))

## camera twin check of lab_cell 0.1.1 (before this run)
lab_cell 0.1.1 (27/50 on the lab twin, true poses) scores 0/10 on the camera twin (seeds 0-9: collision 8-9, grasp_slip 1-2), with the old and the new domino estimator alike: the failures come from running on the camera's estimates and the camera twin's timing, not from the lab-twin physics. On the lab twin the same seeds give 4/10 (0 sim_artifact, 1-2 grasp_slip, 4 and 7 collision, 5 dropped).

## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: I made no behavioural change: skill.py is 0.1.1 with only unused, default-off parameters (HOLD_SIDE, DZ_SIDE, TILT_SIDE) added, because none of my experiments raised the dev success rate. The target was the first-grasp `grasp_slip`: in dev seeds 100002, 100004 and 100005, the first domino taken (domino_4) lies on its long side (scatter face=2) and slips out of the fingers on the lift, so the lift check reports a miss with the finger width at 12 mm (the 16 mm thickness) and the domino left on the table.
Three variants for side-lying dominoes all failed: pinching at the centre (0.0254 instead of 0.0094 m from the centre), a grasp height 5 mm lower (finger-table force stops at 125-146 steps) or 2 mm lower, and a steeper 0.8 rad tilt only.
Dev success is 0/30 before and 0/6 after on a 6-seed s
Why it still fails / next: The first domino taken (domino_4, the farthest spot) fails at the lift phase of `_stand` when it lies on its long side (scatter face=2, z about 0.014): in seeds 100002, 100004 and 100005 a temporary diagnostic showed the fingers closed to 12 mm (the 16 mm thickness) but the lifted hand left the domino on the table (d=0.107, Pz=0.014), and the events show `grasp_slip` then `grasp_miss`. Face-1 (flat) first dominoes in seeds 100000 and 100001 are carried correctly (the domino stays 1 cm from the expected hand-relative position down to the lowering phase), so the slip is specific to pinching the thin side. The failures that follow are the retry collisions (left_finger/hand-table, link4/link6-shelf_2/shelf_3, hand-shelf_left), the dominoes at y +0.13..+0.21 near the left shelf, and a force stop after the slip.
I tried the pinch at the domino centre, a 5 mm and a 2 mm lower grasp (5 mm gives finger-table force stops) and a steeper 0.8 tilt for side-lying dominoes, with no change in the six-seed runs. The next attempt should log true contact (width over time during the close and first 10 lift steps) for a side-lying domino, and consider toppling it flat with the closed gripper before picking it, rather than pinching its thin side. It should also use a slower, symmetric finger close, since one finger touching first may push and tip the tall domino.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: I made no behavioural change: skill.py stays at 0.1.1 with one default-off option (FREEZE). The target was the first-grasp `grasp_slip` followed by shelf/table collisions, which are the only failures in dev. I tried holding the domino estimate fixed while the hand is within 7 cm and below 10 cm, in case the hand hides the domino from the camera. The 12-seed run gave exactly the same events and step counts as the baseline, so occlusion is not the cause and I turned it off. Dev success is 0% (0/30 baseline, 0/12 with the change) before and 0% after.
Why it still fails / next: All 30 dev seeds fail with collision tags, and most start with a `grasp_slip` on the first domino taken (domino_4, or domino_1), after the lift phase of `_stand`; later tags (hand-shelf_left, link6-shelf_2, left_finger-table) follow the slip or the retry. I know this from the dev_eval event lists, and from EARLIER_FAILURES.md, which shows the same skill scoring 27/50 on the lab twin with true poses and 0/10 on the camera twin. That points at the camera estimates and the camera twin's timing, not at the grasp geometry. Freezing the estimate near the hand changed nothing (identical events and step counts), so occlusion is not it. The next attempt should log the estimated against the true domino pose and yaw at the close, and compare the camera twin's latency and refresh rate with what `_goto` and `_grip` assume. It should also change the grasp point and yaw using the estimate error it measures, not just the nominal offsets.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))

## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: skill.py (version "0.1.1") now differs from 0.1.0 in the `_stand` descent: the last 3 cm are descended at 4 mm per step instead of 10 mm, and the hand waits 6 steps before closing, so the gripper reaches the domino slowly and its measured state settles.
It targets the first-grasp grasp_slip and the finger-table/hand-table collisions that follow it.
It loads and runs under ./dev_eval, but the dev success rate is 0/6 before and 0/6 after (6 seeds only), so I have no evidence it helps; failure tags are still all collision.
A 5 mm higher grasp (GRASP_DZ 0.009) also gave 0/6 and was reverted.
The remaining cause is probably the camera twin's domino estimates (the skill scores 27/50 on the lab twin), which I have not measured.
Why it still fails / next: All 6 dev seeds I ran (100000-100005) fail with collision tags, and in most of them the event list starts with a grasp_slip or grasp_miss on the first domino taken (domino_4, domino_3 or domino_1) in the lift/carry phase of `_stand`, followed by link/hand contact with shelf_2, shelf_3 or shelf_left, or finger-table contact, and a safety:force stop.
The same skill scores 27/50 on the lab twin with true poses (EARLIER_FAILURES.md), so the cause is probably the camera twin's domino estimates or timing, not the grasp geometry; raising the grasp height by 5 mm (0/6) did not change that.
I have not measured estimate-versus-true pose at the close, so this is an inference.
The next attempt should log the estimated and true domino pose and the gripper width over time at close and lift, and plan the grasp from the estimate error it sees (for example average several observations before descending and re-check after the close).
It should also re-observe and re-plan after any slip rather than retry on the old plan, and it should not repeat deeper pinch, lower or higher grasp, tilt, wider margins, slower lift or estimate freezing.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))


## measured 2026-12-09 (by hand, not an agent round): why the camera twin fails
Logged the estimated vs true pose of every domino at each gripper close, lab_cell 0.1.1, camera twin seed 3 (`runs/diag.py`).
- The start estimates are good: 0.0-0.7 mm, axis within 1.4 deg, class right for all four (flat, flat, flat, side).
- The first grasp (domino_4, on its side) closes 10 mm from its centre, grasps, then slips at the lift (step 291). Same as on the lab twin; there the skill re-sees the domino and retries.
- On the camera twin the domino's RECORD then rode up with the hand: estimate 111, 223, 328, 431 mm above the table at the next closes, all `grasp_miss` on air. Cause (perception, not the skill): `DominoTablePerception._holding` booked a hold whenever the finger width passed through the domino-width band (19.6-30.6 mm), and the slow gripper passes through it on every close, also on nothing. Each empty close re-booked the hold and the lift carried the record up.
- **Fixed in `real/dominoes.py`**: a new hold is booked only once the width has been steady (5 readings within 1 mm) inside the band, and closing below the band counts as a slip, so the next measurement re-finds the domino at once. Tests: `test_closing_on_nothing_passes_the_width_band_without_holding`.
- After the fix, seed 3 re-grasps domino_4 on the table (record back at dz +0.1 mm), but it slips again. Then two records jump 10-30 cm to a wrong patch (a slipped domino assigned to the nearest unseen record), and the run ends in `safety:force`. So the remaining camera-twin failures are (1) the side-lying first grasp slipping (also on the lab twin: seeds 1, 2, 28) and (2) loose-patch reassignment after slips.
- Next for the skill: after a slip, wait for a fresh measurement (hand above `clear_z`, 1-2 s) before going back; never aim at a record that moved more than 5 cm since the last measurement without a second sighting. Don't repeat: deeper pinch, lower or higher grasp, steeper tilt, wider margins, slower lift, `sm` re-seed, estimate freezing (all tried, no change).

## REAL ARM TRIAL 1, 2026-12-09, lab_cell_0.1.1 (registered as 0.1.0), seed 3, 0.05 m/s: wrist singularity, e-stopped
Session runs/real/20261209-135012-hw-franka_rebuild_fallen_dominoes_lab (lab PC). The camera found domino_3 lying flat at (0.361, -0.135) (close to the base, on the robot's right); the hand went straight above it (13 cm), waited 4 s, then descended. From step ~167, with the fingertips still 3-6 cm ABOVE the domino, the arm shook: the joint commands for j5 and j7 flipped in opposite directions every step, each at the safety joint-speed cap (0.05 rad/step), while j6 rose 2.73 -> 3.05 rad (towards pi, where the j5 and j7 axes line up: wrist singularity), j1 swung 0.6 rad with the hand nearly still, and j4 was 0.3-0.4 rad from its limit. The operator pressed the e-stop; RealEnv's 20 N force stop fired at the last step (197). No collision with the shelves; the fingers had not touched the domino when it started.
The twins do NOT show this: the hardware dry run of seed 3 has 80 such j5/j7 opposite jumps and j6 up to 3.47 rad and still succeeds, because the sim arm follows any command; the real arm cannot.
Why it still fails / next: never let joint 6 approach pi (keep it below ~2.8 rad) or joint 4 near its limit while descending to a grasp; for dominoes close to the base (x < ~0.42) grasp with less hand tilt, or turn the hand (yaw) so the wrist stays away from that pose, or slide/rotate the domino further out first. A twin rule that ends an episode on repeated j5/j7 opposite jumps (or j6 > ~2.9 rad) is needed so the forge sees this failure.

## WRIST GUARD (2026-12-09, after real trial 1): the twin now fails what made the real arm shake
lab_twin:make_env_bashful (and the camera twin, and the real runner) end the episode with `ik_failure:wrist_singularity` when joint 6 reaches 2.90 rad or joints 5 and 7 flip against each other (safety.WristGuard). Replayed on the real trial-1 recording it stops the arm at step ~170, as the shaking began. lab_cell_0.1.1 on this twin, seeds 0-29: 0/30 (wrist_singularity 21, grasp_slip 8, collision 1): it routinely tilts the wrist past j6 2.9 (up to 3.47 rad) when grasping lying dominoes. The real robot cannot follow commands there; the skill must reach every grasp, carry and stand-up with joint 6 below 2.9 rad (obs.qpos[5]), e.g. by choosing the hand yaw/tilt per domino with that constraint (the skill already has a kinematics check: add j6 to it), approaching dominoes near the base from further out, or nudging them outward first.
Why it still fails / next: keep obs.qpos[5] < 2.85 rad with margin at every step; check it in the plan, not only at the end.
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: The gate failures were all `ik_failure:wrist_singularity` (joint 6 reaching 2.90 rad), which the skill caused by planning pinch, relay and push poses without looking at j6.
I added a j6 penalty (soft limit 2.65 rad, weight 25) to the candidate cost in `_plan` and `_relay`, so high-j6 plans cost more than STAGE_COST and trigger the existing re-lay at the staging spot.
In `_relay` I added a 0.3 or 0.5 rad hand lean, either sign, to the candidate hands, and the closed-gripper push now leans back 0.4 rad toward the robot. Both lower j6 near the base.
A hard clamp of j6 at 2.72 or 2.85 gave 0/30, and standing dominoes end-for-end (e=-1) cleared the wrist guard but fails because the env judges toppling by the body z axis; I reverted both.
Dev success went from 0/30 (0%, all wrist_singularity) to
Why it still fails / next: The 12 remaining dev failures (seeds 100001, 100002, 100005, 100007, 100010, 100017, 100018, 100019, 100021, 100022 and two more) are mostly link3/link4/link6 contacts with shelf_2 and shelf_3 (collision tag, 8) in the relay and carry phases of dominoes lying near the right shelves, as the dev_eval event lists show.
Three seeds (100002, 100010, 100022) still reach j6 >= 2.90 (ik_failure) after such a collision or retry; the runtime IK in `act` can wander to a different j6 than the plan, which the plan-time penalty cannot see.
Grasp_slip (100005, 100007, 100019) follows `restood`, as in earlier rounds, and I did not address it.
Next attempt: apply the j6 limit at runtime (null-space bias of j6 toward 2.3 in `_ik`, not a hard clamp, which gave 0/30), and score the whole carry path against shelf_2/shelf_3 instead of waypoints.
Gate: ACCEPTED (passes paired gate vs 0.1.0: +29/-0 p=1.86e-09 < 0.1)


## REAL ARM TRIAL 2, 2026-12-09, lab_cell_0.1.2, seed 28, 0.05 m/s: franka-interface's bottom wall ended the skill
Session runs/real/20261209-150308-hw-franka_rebuild_fallen_dominoes_lab. No wrist trouble (j6 1.79 rad) and no contact (|F| < 3.5 N, gripper still open 80 mm): while the hand came down to its first lying domino, tilted 69 deg from straight down for the pinch, the robot itself ended the skill ("robot_ended_skill"). franka-interface (control PC) checks joint frames 2-7 and the FLANGE against virtual walls: front x 0.75, sides y +-0.47, bottom z -0.015, top z 1.25, back x -0.46, with margins 0.11, 0.11, 0.08, 0.08, 0.07, 0.07 m (joints 2-7) and 0.10 m (flange). The flange reached z 0.084 (< -0.015 + 0.10): the bottom wall. With the hand tilted by t from vertical, the flange is only ~0.107*cos(t) above the fingertips: at 69 deg about 4 cm, so a pinch at a lying domino's height puts the flange under 8.5 cm.
The twin now has these walls (lab_twin:make_env_bashful, franka_walls=True: `ik_failure:franka_wall`). lab_cell_0.1.2 on it, seeds 0-29: 0/30 (franka_wall 17, grasp_slip 13).
Why it still fails / next: keep the FLANGE (the `hand` body, 0.107 m past link7) at z >= 0.09 m and every joint frame 2-7 >= 0.07-0.11 m from all six walls at every step. A pinch at table height then needs the hand within ~45 deg of vertical (0.107*cos(45 deg) = 0.076 m + fingertip height) — the steep 1.0-1.35 rad tilts of lessons L003/L005 are not allowed on this arm. Stand a lying domino up another way: e.g. a near-vertical pinch on its long edge, push it against something, or tip it in two steps; and the wrist guard still applies (j6 < 2.9 rad).
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: I modelled franka-interface's virtual walls in the skill (`wall_deficits`, which checks joint frames 2-7 and the flange). The planner penalises any pose within 10 mm of a wall margin, and `act` shifts the commanded tool point back inside if a solved pose would cross a wall margin plus 4 mm. I also lowered the pinch tilt from (1.2, 0.95, 0.8) to (0.62, 0.55, 0.7) rad, the only window where the flange stays above z 0.085 m both at the table-height grasp (needs cos t large) and at the upright place (needs sin t large).
This targets the `ik_failure:franka_wall` stops (flange near the bottom wall) behind 49/50 gate and 30/30 dev failures; the fix also exposed three more problems, which I fixed too. The IK's damped null-space projector left 5-11 mm residuals that the planner scored as unreachabl
Why it still fails / next: No dev failure is a franka_wall stop any more; the remaining 16/30 are collision 9, object_dropped 4 and ik_failure 3 (wrist_singularity), from the final dev_eval event lists.
The collisions are mostly link6 (and link4) against shelf_2/shelf_3 on the robot's right, in the carry, retry and re-lay moves of domino_4/domino_3 after a `grasp_slip`, because the planner scores only six waypoints and the runtime path between them (including `_release_up` from a half-rotated hand) is never checked against the shelves.
The object_dropped cases (seeds 100007, 100010, 100015, 100019) are `safety:force` stops 270-580 steps in, right after `grasp:domino_4` with all four dominoes starting fallen. A t=12.5 s snapshot puts similar seeds in the carry with j6 at 2.76-2.77 (just under the new 2.80 cap), so the likely cause is the capped IK distorting the pose while the held domino swings near the table. Tracking the domino's observed height in the re-lay put-down did not change these seeds, so the force does not come from the re-lay.
The 3 wrist_singularity failures reach j6 2.93-2.98 after a link6-shelf_2 contact, so the collision pushes the wrist and the target cap cannot stop it.
Next: penalise j6 > 2.6 at the carry's interpolated orientations and pick the carry rotation direction (or the place yaw) that keeps j6 low, check the whole carry and retreat path against shelf_2/shelf_3, and log the phase at each force stop (obs.contact_force is None in this env, so use a phase history).
Gate: ACCEPTED (passes paired gate vs 0.1.0: +16/-0 p=1.53e-05 < 0.1)

## franka_rebuild_fallen_dominoes_lab 0.1.2 (from 0.1.1 at 32%)
Change: I made two changes (version 0.1.2). First, `_relay` now skips any staging spot within 7.5 cm of another domino (`_stage_free`), and there are five more staging spots to choose from. All four `object_dropped` dev seeds (100007, 100010, 100015, 100019) ended with a 20 N force stop while the held domino was being put down at a staging spot that another lying domino already occupied, as a time snapshot showed. Second, the planner's IK in `_plan` and `_relay` now uses the same j6 cap (2.80 rad) that `act` applies at runtime. Before, plans counted on wrist poses the runtime refused, and the capped runtime solve then drifted the arm toward the right shelves (seed 100016: the hover never converged, ee reached y −0.19, then link6–shelf_2 contact). Dev success went from 14/30 (47%) to 19/30 with the
Why it still fails / next: The 6 remaining dev failures are all tagged collision: 4 begin with link6–shelf_2 contact (seeds 100000, 100008, 100018, 100019) and 2 with link3/link4–shelf_3 contact after a grasp_miss retry (100007, 100011). I know this from the dev_eval event lists.
A phase probe showed that when the skill places or backs off from a domino that started on its side, the hand approach axis points +y (zh ≈ [0, 0.8, −0.6]). That puts the wrist at y −0.19 to −0.22 and z 0.19–0.26, between shelf_1 (z 0.14) and shelf_2 (z 0.34) on the robot's right.
The fk wrist-centre, frame-7 and flange points never came within 5 cm of a shelf box, yet link6 still touches shelf_2. So the real link6 mesh reaches further than the points `_clear_pen` samples, and the 0.11 m ARM_M margin around those points barely costs anything (d ≈ 0.10 m).
Penalising a +y place approach (choosing the mirrored yaw-π place) removed every link6–shelf_2 cause but traded those seeds for finger–table and link4–shelf_3 failures: weight 4 gave 23/30 and weight 1.5 gave 24/30, the same as without it, so I reverted it.
The next attempt should model link6 as a ~0.09 m capsule around the wrist centre and the j7 housing, and score the place, backoff and rise path (interpolated, not only waypoints) against shelf_1 and shelf_2.
For the shelf_3 elbow seeds, it should cap how high the elbow (link3/link4) may rise during the retries that follow a grasp_miss.
Gate: ACCEPTED (passes paired gate vs 0.1.1: +22/-6 p=0.00186 < 0.1)

## REAL ARM TRIAL 3, 2026-12-09, lab_cell_0.1.3 (Opus round 1 on the walls+wrist twin), seed 20, 0.05 m/s: held dominoes released, then a sweep into the right shelf
Measured (arrays of runs/real/20261209-162046-hw-*; records reconstructed by hand):
- No wall stop, no wrist shake: both earlier real failures are gone.
- The first grasp of domino_4 HELD it: finger width 8.0 mm, steady through the 11 cm lift. Then the skill opened on purpose. Its lift check (`P[2] < 0.03` on the observed domino) uses the CAMERA estimate, and on the real arm the estimate of a held domino rides with the hand only if `DominoTablePerception._holding` books a hold, which needs a finger width of 19.6-30.6 mm. This arm read 8.0 mm (7.9 and 7.5 mm at later closes on a domino), so the record stayed on the table and the skill dropped a domino it was holding. The lab twin hands the skill TRUE object poses, so the forge never met this.
- After the drop the estimator's records swapped (domino_2's record jumped to domino_4's old spot), and three closes were on air (width 0-7.5 mm). domino_1 was then held at 9.3 mm and slipped out during the carry towards y +0.19.
- The estimator then reported domino_1 at (0.255, -0.216), a ghost next to the right shelves. The skill swept the hand there at up to 0.37 m/s and the contact force reached 31 N at the lowest right shelf.
- The `--speed 0.05` tool limit applied only to ee-mode actions; this skill sends joint targets, so only the 1 rad/s joint cap was in force. FIXED in the safety layer: joint targets now obey the tool-speed limit too (`safety:ee_speed`). Expect motions on the real arm to take longer than in the sim forge.
- Placement: the depth image shows all four dominoes ~16 mm tall (lying flat); seed 20 wanted domino_2/3/4 on the narrow side (25.6 mm tall). The skill was told the seed's faces.
Next: plan and check grasps from what the CAMERA reports, not true poses (forge on the camera twin). Do not decide "missed" from the estimate alone when the finger width shows something between the fingers (above ~4 mm and steady). Never move towards an estimate near the shelves (y < -0.2) without re-measuring it. Keep every move clear of shelf_1 at the slower real speed.

## CAMERA TWIN from here on (2026-12-09, after real trial 3)
This run uses skillforge.real.camera_twin:make_env_bashful: the lab cell, this arm's gripper, wrist guard and franka walls, PLUS the calibrated D415 at 1280x720 and the real DominoEstimator / DominoTablePerception. obs.objects is what the camera reports, as on the real arm, not the true poses. The seed is the walls run's best (lab twin 32/50). Real trial 3 showed the skill releasing a domino it held because the camera estimate said the domino was still on the table; decide from everything the observation gives (finger width included), and do not move towards an estimate you have not re-measured near the shelves.

## measured 2026-12-10 (by hand, laptop): WHY lab_cell 0.1.4 collides on the camera twin (and real trial 3)
Camera twin, seed 0, `forge_state/best_skill.py` (0.1.4), estimate vs truth and finger width per step:
- Estimates are good at every grasp (0.5-2 mm, axis within 5 deg). Perception error is NOT the first cause.
- The skill pinches the side-lying domino_4 across its LENGTH: the fingers stop at ~45 mm (step 125-170) and lift it 12 cm (true z 0.013 -> 0.123).
- `DominoTablePerception._holding` only counts a hold when the width stops in the domino-WIDTH band (19.6-30.6 mm). At 45 mm no hold is booked, so the estimate stays on the table (est z 0.013 while the domino is 11 cm up).
- The skill then reads "the domino is still on the table, not picked up" and opens the hand (step 198): the domino falls. Then it re-grasps, slips (grasp_slip ~60 steps after each close, 6 times), the domino creeps 2 -> 17 mm, and the retries end against shelf_3 / shelf_2. The collisions are the END of this loop, not its start.
- This is real trial 3 exactly ("it HELD domino_4 and released it on purpose, because the camera estimate said the domino was still on the table").
- On the lab twin (true poses) the same seed carries domino_4 to step 440 and re-lays it: the skill only fails on the camera twin because of this.
**Fix options (not applied yet, tried at 10:40 and reverted):** (a) perception: count a hold across ANY side (16.2 / 25.6 / 50.9 mm, so 10-56 mm). That broke `test_realenv_judges_set_up_then_toppled_on_the_dry_run_twin` (ToppleChain moves with the fingers part-open, which then reads as holding); it needs the commanded gripper width (a hold = fingers stopped ABOVE the command) or a per-skill switch. (b) skill: grip the lying domino across its width or thickness (fingers 16-26 mm), or do not trust the camera's estimate of an object while the fingers are closed on something (re-observe after lifting 3-4 cm, above `clear_z`, before deciding the pick failed).
**For the next agent round: try (b) first. Do not repeat:** deeper pinch, lower/higher grasp, steeper tilt, wider shelf margins, slower lift, sm re-seed, estimate freezing (all tried, no change).

## camera-twin forge 2026-12-10 11:00 (laptop, Opus, 20 gate runs / 12 dev runs), round 1 agent notes (copied before the gate finished)
Seed 0.1.4 on the camera twin: 0/20 (collision 15, ik_failure 4, grasp_slip 1).
Change:
Version 0.1.1 makes two changes, aimed at the first-grasp `grasp_slip`/`grasp_miss` that comes before the gate's collision chains. First, after the lift, when the camera record stays on the table but the measured finger width stays 5-62 mm, the skill carries on a hand-relative pose saved just before the close (`blind`, in `_stand` and `_relay`), instead of opening the hand on a domino it holds. Second, a domino lying on its long side at |y| < 0.16 is first tipped onto its broad face with a closed-gripper push (`_topple`: tcp at 24 mm, then 21 mm on a second try). Afterwards the hand rises to 0.25 m and waits 40 steps so the camera re-measures before re-planning. Probes showed why: every first side-lying pinch closed to 0 mm (missed) or 12 mm (no hold booked), and the topple tipped 2 of 4 test dominoes at 24 mm (one at 20 mm, where the others slid). Dev success is 0/12 before and 0/12 after (seeds 100000-100011); the remaining failures are arm-shelf collisions that this change does not touch. A variant that also toppled dominoes near the left shelf, with a sideways-leaning hand, added early hand-shelf_left, finger-table and object_dropped stops (seeds 100002, 100005, 100008), so it was reverted.
Why it still fails / next:
All 12 dev seeds still fail. 11 are `collision` and one is `ik_failure:franka_wall` (100009); the final events are arm links against the right shelves (link4-shelf_3 in 100000 and 100003, link4/link6-shelf_2 in 100001, link5-shelf_2 in 100005) and hand-shelf_left (100002, 100007), according to the dev_eval event lists. These come in the carry, retry and relay moves after one or more `grasp_miss`/`grasp_slip` on the first dominoes. Seeds 100001 and 100009 fail at identical steps (1175, 1219) in every variant, so they happen in the plan/relay of flat dominoes, before any code I changed runs. In 100007 the relay of domino_4 (flat, y 0.209) grasps it, releases it and then hits shelf_left: the 20 cm-wide hand, finger axis along y, reaches the left shelf (top 0.125 m) near y 0.2. Probes showed that the camera re-measures a moved domino only after the hand is up and still for about 2 s (12 steps at 0.12 m gave stale estimates, 40 steps at 0.25 m gave fresh ones), so every retry after a miss or slip that does not wait aims at a stale record. Next attempt: after every miss, slip or release, rise above 0.25 m and wait about 40 steps before re-planning; add the hand-body extent along the finger axis to the planner's shelf_left check (or turn the finger axis to x for |y| > 0.15); and cap the elbow (link3/link4) height near shelf_3.

## PRIORITY from the operator (2026-12-10, during real trials): fix grasp SLIPS first
The operator asked that the next rounds target the domino slipping out of the grasp before anything else (collisions come after slips: every collision chain in the camera-twin event lists starts with a `grasp_slip` or `grasp_miss`). What is known:
- Camera twin seed 0 (0.1.4): the side-lying domino_4 is closed on and lifted, then `grasp_slip` ~55-60 steps after each close, 6 times in a row; the domino creeps 2 -> 17 mm per retry. Lab twin (true poses) slips too: seeds 1, 2, 28.
- The first pick of a side-lying domino is a pinch across its LENGTH (fingers stop at ~45 mm on 50.9 mm); the camera perception does not book that as a hold (only ~20-31 mm counts), so the record stays on the table while the domino is in the hand.
- Already tried, no effect: deeper pinch, 2/5 mm lower or higher grasp, steeper 0.8 tilt, slower lift, settle hold before lift, `sm` re-seed, estimate freezing, carrying on when the fingers hold something (2026-12-10 morning).
- Not yet tried: gripping a lying domino across its WIDTH (25.6 mm) or THICKNESS (16.2 mm) instead of its length; turning a side-lying domino onto its broad face before picking it (tried only at |y| < 0.16 together with other changes); measuring the finger width over the lift and re-gripping (close again) when it opens; checking with dev_eval which phase the slip happens in (lift vs carry vs turn) before changing anything.
Measure first (log finger width and true pose through the lift on 2-3 slipping dev seeds), then change one thing.

## 2026-12-10 (lab PC): the twin now has the lab arm's motion limits; REAL ARM TRIAL 4 (lab_cell_0.1.4, seed 20, 0.05 m/s)
- Can trial 1 the same day: commands at the 1 rad/s joint cap, from rest at once and reversing within 0.1 s, made the real arm swing 0.1-0.3 rad around smooth targets. An in-air motion test (scripts/motion_test.py) measured clean tracking at 0.2-0.4 rad/s. The real runner now enforces `safety.lab_limits`: joints at most 0.4 rad/s and 1.5 rad/s^2, the hand turning at most 0.5 rad/s, the tool at the trial speed. Joint targets obey the tool speed too. `lab_twin.make_env_bashful` and `camera_twin.make_env_bashful` apply the same limits (`bashful_motion`), so motions take as long, and joints lag, as on the arm. lab_cell 0.1.4 under them: 24/50 on the lab twin (32/50 without).
- Trial 4, runs/real/20261210-161935-hw-*: the motion was clean under the limits (joint lag at most 0.11 rad while moving, no swinging). The hand came down on domino_4 (x 0.354 y 0.116, on its narrow side) to z 0.017; the operator saw it slip; the fingers closed to nothing. The skill re-planned with j6 at its 2.80 cap; ~15 s later franka-interface ended the skill, with j5/j7 lagging 0.47/0.36 rad (a reflex in that wrist pose, or the e-stop).
- The gripper's WIDTH READING was miscalibrated all of 2026-12-10 until it was re-homed: fully open read 49.5 mm with the fingers physically at 80 mm, so every width in trial 4 and can trial 1 is scaled by ~0.62. Re-homed at 16:25 (reads 80.2 mm open). Treat widths from those two sessions as scaled.

## CORRECTION to real trial 4 (operator, eyewitness, 2026-12-10): the domino was PICKED UP, then DROPPED
The trial-4 entry above says "the fingers closed to nothing". The operator watched it: the arm picked domino_4 up and it dropped out of the hand after the lift. Treat trial 4 as an in-hand slip/drop after the lift, not a missed grasp. (The width reading that day was miscalibrated by ~0.62x, which is why the log looked like an empty close.) This matches the camera twin: the first pick holds the domino, then it slips ~55-60 steps later. So: find out why the held domino leaves the fingers during or after the lift (grip axis, pad contact, lift or turn acceleration, re-open by the skill when the camera still shows it on the table) before working on anything else.

## camera-twin forge 2026-12-10 16:17-17:18 (laptop, old fast twin): round 1 = 1/20 (seed 0.1.4: 0/20), rejected by the gate (+1/-0, p=0.5); code in attempts/camera_round1_eve_2026-12-10_skill.py
## franka_rebuild_fallen_dominoes_lab 0.1.2 (from 0.1.1 at 0%)
Change: Version 0.1.2 stops the skill dropping dominoes it holds: when the camera record stays on the table after a lift but the measured finger width is 5-62 mm, the stand and relay carry on with the domino's pose taken from the hand (pre-close offset, rotation from the plan), and after a blind put-down the skill keeps its own belief of where the domino is until the camera agrees (within 1.5 cm) or a grasp there misses.
This targets the first-pick `grasp`→`release` chain that started most failures: a liftmiss probe showed 5/8 dev seeds lifting the domino at 12 mm width (or 45 mm in the relay) while the camera still read z 0.013, so the old check opened the hand (seeds 100002-100005, 100007; gate seeds 2, 3, 8 die this way at step ~300).
Smaller fixes: wait 40 steps at z 0.25 after every miss, rel
Why it still fails / next: All 8 dev seeds still fail and are tagged `collision`, but 6/8 now reach the push. A pre-push probe found that in 4 of those 6 the camera's records disagree with the skill's belief (ovr) about one or two dominoes: the camera shows a domino lying while the belief says it stands, and identities may be swapped (seed 100002: the camera puts domino_3 upright on domino_4's spot), so some blind put-downs did not really stand, or the camera records never recovered.
On seed 100007 the camera reports all four upright on their spots (x 0.44/0.474/0.52/0.553) and all four tip after the push, yet the run is not a success. My leading hypothesis, not checked against true poses: a blind carry takes the in-hand rotation from the camera's box quaternion, whose z sign may be ambiguous, so a domino can stand upside down by the env's body-z test and never count as `restood`, and it then falls the wrong way.
The remaining terminating collisions are link6/link4 against shelf_2/shelf_3 (100003, 100006) during later retries of domino_2/domino_1. Plans for these near spots, next to standing neighbours, cost 40-120 (hand-body overlap with the standing domino on the +x side, from the badplan probe).
Next: log the TRUE body-z sign of each placed domino (or `restood:` events) to test the upside-down hypothesis. If it holds, choose which end goes up from something the camera can see (the end that was the top before the fall, tracked from the first frames), and re-observe (do not trust ovr) before the push.
Gate: REJECTED (no significant gain vs 0.1.1: +1/-0 p=0.5 (alpha 0.1))


## READ THE FAILURE LABELS RIGHT (operator question, 2026-12-10 evening)
The gate's `collision` label is the LAST event of an episode, not its cause. On the camera twin the pick itself works (the domino is lifted, as on the real arm in trial 4); the domino then leaves the fingers, the skill re-plans a recovery, and that recovery drives the hand or elbow into a shelf (or to an unreachable pose: `ik_failure`). Real trial 4 is the same chain: picked up, dropped after the lift, re-plan with j6 at its cap, stopped by franka-interface. So 15 "collisions" are mostly 15 drops. Fix the in-hand drop after the lift first; do not spend the round on shelf clearances.

## camera-twin forge 2026-12-10 17:29-18:52 (laptop, speed-limited twin): round 1 = 0/20 (seed: 0/20); code in attempts/camera_limits_round1_2026-12-10_skill.py, also skills/lab_cell_0.1.6.py
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: Version 0.1.1 makes four changes, each aimed at a failure I measured with probes on dev seeds.
(1) The re-lay prefers a pinch across a short axis (a length pinch costs +8): in seeds 100000, 100003 and 100006 the length pinch (fingers stopped at 45 mm) let the domino fall out during the lift, and the stale width reading made the skill "carry" air. (2) A hold the camera has not booked is trusted only if the width stays put for 16 more steps (`_verify_hold`). (3) After a stand the hand rises 12 cm, then turns back to near pointing down (leaned 0.3 rad toward the base): with the arm frozen after its first stand, the arm touched a shelf in 5/8 seeds before this change and in 2/8 after it. (4) Put-down beliefs (`ovr`) are dropped once the camera has re-measured from above, because a pre-push pro
Why it still fails / next: All 20 dev seeds still fail, 17 tagged collision. The terminating contacts are link4-shelf_3 (100000, 100001, 100007, 100009), link6-shelf_2 (100002, 100008) and finger-table or hand-domino (100003, 100004), during the stand and retry of dominoes lying on the robot's right (y about -0.09 to -0.12, x 0.34-0.49), as the dev_eval event lists show.
Pre-push probes show that such a domino (e.g. domino_4 at 0.342, -0.122 in seed 100004) can use up all 6 attempts: each stand pinch slips (`grasp_slip`) or misses, and every retry swings the elbow toward shelf_3 or the wrist toward shelf_2.
Several runs also hit 8000 steps: under the lab motion limits the push starts only at t about 250-310 s, so each wasted retry (40-step re-measure, up to 70-step grip) costs the episode.
Next attempt: for dominoes at x < 0.40 and y < -0.08, first slide them with the closed gripper toward the centre (x 0.42, y 0) before any pinch. Also check the elbow (link3/link4) height against shelf_3 on the interpolated carry path, not only at waypoints.
Do not repeat the fixes in RATIONALE.md: they remove the false-hold and stale-belief chains, but they did not raise success on their own.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))


## 2026-12-10 evening (lab PC): fingertips and gripper calibration
- This arm's fingers are bare: no foam or sponge (the old arm had sponge). The lab domino task now says
  "fingertips": "rigid". Every domino skill up to 0.1.5 was forged with foam: grippy, soft pads that forgive
  a loose or off-centre pinch. 0.1.5 registers 26/50 on the lab twin with rigid tips. Restart the camera-twin
  forge from the rigid-tip task.
- Real trial 5 (0.1.5) is INVALID: the gripper's width calibration was off again (49 mm fully open, ~0 mm on
  every close, so loose grasps). A hard knock on the fingers (the can trials' table and rim force stops)
  seems to cause it. reset.sh now re-homes the gripper and checks it opens to ~80 mm before every trial.
  Trial 4's slip may have the same cause: treat it as weak evidence about the skill.
- Real trial 6 (0.1.5, seed 20, gripper calibrated: 80 mm open) ran ~130 s and was stopped by the operator; the
  runner saved no episode record, only the bridge log. Gripper widths: grasp 1 closed to ~34 mm and held for 23 s
  (picked, carried, put down), then two more closes went to ~4 mm and ~1 mm (nothing in the fingers). Operator:
  "it picked it up and placed it; when it picked it again it slipped and it didn't see the new position and went to
  the original position of the domino". 34 mm is outside the camera's hold band (19.6-30.6 mm), so the camera
  never booked that hold; the skill then works from its own put-down belief (`ovr`) and its smoothed estimate (`sm`),
  which can point at where the domino was, not where it is. After a slip, re-measure from above and trust the
  camera's fresh estimate, not a remembered pose.
- Trial 6 ended with the operator pressing the e-stop: "it started shaking again at the end". The bridge log
  shows no controller oscillation (measured joints track the commands within ~0.05 rad). At t ~118 s j6 sat
  at 2.80 rad (the wrist cap) and j4 at -2.97..-3.00 (near its -3.07 limit): the hand was pointed straight
  down close to the base. The skill then asked for poses the wrist could not give, so the IK made up for it
  with the whole arm: j5 swept 0 -> -2.4 rad, j7 1.1 -> 2.8 (its limit), and finally j1 and j3 swung in
  opposite directions (-0.03 -> -1.08 and 0.19 -> 1.14 rad in 3 s) while the tool barely moved. To the
  operator that looks like violent shaking. Keep every target pose away from the wrist cap and j4/j7 limits
  near the base, and abort a move (do not re-plan into it) when j6 is at the cap.
- Real trial 7 (0.1.5, seed 20, 2026-12-10 19:55; gripper calibrated 80 mm, camera re-levelled; operator
  e-stop at ~321 s because the hand went too close to the shelf; no video, the runner then lost Ctrl-C
  records, fixed since). Operator: "the grasps seem pretty weak". Bridge log: EVERY close ended at 0-8 mm
  (7.8 mm on the two that lifted something, 0-2 mm on the others). A domino held across its thickness
  reads ~16 mm, across its width ~26 mm, so the fingers never closed on a face: they caught an edge or
  corner, or nothing. At each close the TCP was 13-18 mm above the table with the hand tilted ~40 deg
  (hand z-axis about (-0.65, 0, -0.76)). With bare rigid pads a tilted pinch slides off the domino's
  edge. The last attempts were at y -0.19..-0.20, near the right shelf. Grasp lying dominoes so the pads
  close flat on two opposite faces (fingers square to those faces), and check the measured width against
  16/26 mm after the close: if it is far below, it is a miss, not a hold.
- Real trial 8 (0.1.6, seed 20, 2026-12-10 20:04): stopped by the force limit at step 319, on the FIRST
  pick. Going for domino_4 (on its narrow side), the hand descended to TCP z 24 mm within 8-10 mm of the
  domino's centre and hit domino_4 itself, knocking it (operator: "the arm hit one of the dominoes while
  going to pick the first"). Video: runs/real/20261210-200402-hw-*/video/episode_20.gif. The descent
  must keep the fingers and hand body clear of the domino it is about to pinch: open wide and centred,
  check the hand's lowest point against the domino's top (25.6 mm on its narrow side) before going down.
- Real trial 9 (0.1.6, seed 20, 2026-12-10 20:10): FIRST DOMINO DONE on the real arm: domino_4 picked
  (fingers at 33-35 mm, a real hold), carried and stood up near (0.37, 0.00). Then, going for the next
  domino, the skill drove the hand back toward the base, to about (0.32, 0.11, 0.15), with j4 at its limit
  (-3.00) and j6 at the wrist cap (2.80). The arm could not move (operator: "froze"), and ~7 s later
  franka-interface ended the skill (BridgeError: robot_ended_skill). Same trap as trial 6's end push. Plan
  every approach so that j4 stays > -2.8 and j6 < 2.6, e.g. approach dominoes near the base from farther
  out or with less tilt; if IK needs a joint at its limit, choose another approach instead of waiting.

## The lab arm's fingers cannot close below 17 mm (2026-12-10 20:40, measured)
The fingers are mounted 17 mm wide: fully closed the pads stay ~17 mm apart while the gripper READS 0, and
fully open they are ~96 mm apart at a reading of 80. This is mechanical; software cannot close it. Every
domino trial on this arm ran this way, so read old widths as reading + 17 mm (trial 7's "7.8 mm" holds were
the 25.6 mm width; trial 9's 33-35 mm was the 50.8 mm length). The twins now build the hand this way
(closed_pad_gap 0.017) and perception books holds on reading + 17 mm.
- A domino's 16.2 mm THICKNESS cannot be pinched at all (0.8 mm short). Its 25.6 mm WIDTH can (reads ~8.6 mm),
  and its 50.8 mm LENGTH can (reads ~34 mm, the weak end pinch).
- Lying FLAT: the width is horizontal, so pinch it from above across the width (pads on the two long edges).
- On its NARROW SIDE: the width is vertical, so from above only the thickness (impossible) or the length
  (weak) is reachable. Either tip it flat first with the closed gripper, then pinch across the width, or
  come in tilted so the pads close across the width.
- A hold across the width reads ~8.6 mm, NOT ~0: a close that ends at ~0 is a miss.

## Real trial 10 (lab_cell 0.1.6, seed 20, 2026-12-10 20:19; read from real_trials/2026-12-10/.../live.log by the laptop)
No episode record (only live.log and the launcher output). Gripper readings below are READINGS: add the 17 mm closed gap.
- The dry run before it already failed 0/3 with `ik_failure` and `safety:self_motion` on seeds 0-2: the twin predicted this trial.
- t 10-14 s: descent onto domino_4 (on its narrow side) at (0.371, 0.113), TCP z 0.018, j4 -2.20, j6 +2.04. Close: reading 3.5 -> 1.5 mm (pads ~18.5 mm apart, i.e. across the 16.2 mm THICKNESS: nothing held). Lifted to z 0.085 with nothing, opened (38.6 mm) at z 0.12.
- t 22-38 s: hovered at (0.40, 0.126, 0.17), then descended again at the same spot to z 0.066 and z 0.019.
- t 40-44 s: second close, reading 1.5 -> 0.0 mm: a miss again (the same thickness pinch on the same narrow-side domino). Lifted, opened.
- t 50-57 s: the TOOL STOOD STILL at (0.391, 0.125, 0.137) while j4 went -2.06 -> -2.54 and j6 +1.56 -> +2.39 in 6 s and still rising when the log ends (the self-motion trap of trials 6 and 9, a third time, here without any domino in hand).
So on this arm: (1) a narrow-side domino pinched straight from above is a thickness pinch and can never hold (two misses in a row at the same spot: do not retry the same pinch, tip it flat or pinch the length); (2) near (0.39, 0.12) with the hand pointing down, the IK keeps winding j4/j6 toward their limits while the tool stays put: reject any target whose IK solution needs j4 < -2.4 or j6 > 2.2 near the base, and approach that region from farther out or with the hand turned.

## camera-twin forge 2026-12-10 20:55-21:49 (laptop, 17 mm-gap twin, from 0.1.6): round 1 = 0/20 (seed 0/20); code in attempts/camera_gap_round1_2026-12-10_skill.py, also skills/lab_cell_0.1.7.py
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: Version 0.1.1 stops pinching a domino that lies on its narrow side across its 16.2 mm thickness. The lab fingers stop 17 mm apart, so `_plan` (`a_idx = 0`) and the relay's short-axis pinch could never hold it, and those pinches ended in `grasp_slip`. Such a domino now goes through `_relay(side=True)`: pinch it across its length (holds at a 32-33 mm reading in 6/6 probe seeds), roll the hand 0.9-1.1 rad about the finger axis, and drop it from 1 cm onto its broad face at a staging spot with its length along y. The stand then uses the 25.6 mm width pinch, which held at 8-9 mm in every probe, with the camera booking the hold. The grip-close test also now accepts the ~34 mm length reading. Dev success was 0/8 before and is 0/8 after (seeds 100000-100007): the slip is gone, but every episode now
Why it still fails / next: The remaining failures are in `_stand`'s carry-to-upright of a flat domino held by its width (mostly domino_4, whose spot at x 0.542 is stood first), not in the grasp. A `PROBE_STAND` run showed 5/8 dev seeds (100000-100002, 100005, 100007) holding the domino (width 7-9 mm, camera-booked hold) and then timing out in the carry `_goto` toward R1, 0.4-0.9 rad short, with j5 at its -2.85 limit (j1 -1.3, j3 +1.3) or j6 at the 2.8 cap; the retry then ends as `collision` (link4-shelf_3, finger-table). In 100003 and 100004 a side domino was carried (width 32 mm until release) and dropped, yet the camera still reported it on its side at its old spot, so the next pinches went to empty table (`grasp_miss` x3-4); I can't tell whether that record is stale or the domino really stayed. Already tried without effect: 25 runtime IK iterations, a z 0.22 turn waypoint before the hover, and staging every relay with its length along y (worse: early hand-shelf_left and wrist trips). Next attempt: plan the carry in joint space (solve the place hover with the planner's 40-iteration IK from the lift configuration, then interpolate the joints), or pick staging spots and headings whose lift→hover path keeps j5 and j6 off their limits. Also re-measure and search near the drop point when a dropped domino's camera record doesn't move.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))

- Real trial 11 (0.1.7, data run at bar 0, seed 20 layout accepted as is, 2026-12-10 22:14): ended at ~15 s
  on the FIRST pick. The hand went over domino_4 near the base, (0.34, 0.13, 0.06), with j6 at the 2.80 cap
  and j4 at -2.74. There the commanded hand jumped ~2 cm back and forth every 0.2 s (the IK at the wrist cap),
  then j1/j3 shook at 2.1-2.5 rad/s, 5x the commanded 0.4 rad/s, so the arm's own controller went unstable.
  franka-interface ended the skill. Operator: "it started jerking". The fourth time the near-base pose has
  ended a run (trials 6, 9, 10, 11). Domino_4's spot (0.353, 0.133) is reachable only with the wrist at
  its cap when the hand points straight down: approach it tilted AWAY from the base, from farther out, or
  push/roll it outward first; never plan a pose with j6 > 2.6 or j4 < -2.6. Video on the lab PC.

## The lab arm's wrist limit is now j6 2.70 (2026-12-10 22:30, from every real session today)
The runs that went wrong (domino trials 6, 7, 9, 11) held j6 at 2.70-2.80 for 3-21 s; every run that went
fine stayed at or below 2.65 (the successful can pyramid: 2.58). The domino skills cap j6 at 2.80 (`J6_RUN`)
to stay under the old 2.90 guard, and that pinned wrist is what swung, froze and shook the arm. The runner,
the dry run and both twins now stop at j6 >= 2.70 (`lab_limits().wrist_j6_max`). Plan with j6 <= 2.6; a pose
that needs more is the wrong approach (come in tilted away from the base, from farther out, or move the
domino outward first).
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: The gate's dominant failure (46/50) was `ik_failure:wrist_singularity`: the lab arm's guard now trips at j6 2.70, but the skill still capped j6 targets at 2.80 and planned with a 2.65 soft limit, so I lowered the runtime/plan cap to 2.64 and the plan soft limit to 2.45, and added a null-space bias in `_ik` that pulls j6 toward 2.35 without moving the tool (a plain 2.60 hard cap alone traded tool pose for j6 and drove fingers into the table).
I also added a joint-space carry (`_jgoto`, joint targets passed straight through `act`) that is used only when a carry goal with j6 <= 2.58, clear walls and a safe tool height exists; probes show it rarely applies, because the far place pose (domino_4's spot at x 0.542) needs j6 above the cap from every IK seed.
Wrist trips on dev fell from 28/30 to 0
Why it still fails / next: With the wrist guard respected, 0/100 dev seeds still fail: 82 `collision` and 15 `grasp_slip` (dev_eval summary), and the collisions are the last event of slip/miss-and-retry chains, not their first cause.
Two dev seeds collide in the very first relay of domino_4: in 100001 both fingers hit the table during the tilted relay descent at (0.38, 0.14) (also in the baseline), and in 100007 the hand hits shelf_left at step 86 relaying domino_4 at y 0.21 with a 0.4 rad tilted hand (plan cost 33), as step-75 probes showed.
A stand probe on 10 seeds found the first stand of domino_4 succeeding in 3 (100000, 100004, 100009); 2 others failed as `carryfail` (100003 stalled 0.37 rad short with j6 at the 2.64 cap, 100006 2.4 rad off), and 2 more as `liftmiss` thickness pinches of a narrow-side domino after its side relays (100002, 100005).
The far spot (x 0.542) cannot be reached in the planned orientation under the cap: the best IK from the start pose leaves 4 cm and 0.23 rad of error with j6 pinned at 2.64 (`jgoto none` log), so stands succeed only through the "close enough" rule and the tilt servo.
Each successful stand takes 74-91 s and the episode is 400 s, so four stands plus the push fit only if nothing is retried.
Next attempt: let the place yaw vary a little (or grasp the domino nearer its centre) so the far place pose fits under j6 2.6; add the hand's width along the finger axis to the relay planner's shelf_left check; and never stand a narrow-side domino with a thickness pinch 
Gate: REJECTED (no significant gain vs 0.1.0: +1/-0 p=0.5 (alpha 0.1))


## Every spot IS reachable within the 2.70 wrist limit (checked 2026-12-10 23:25, lab twin IK, no guard)
Holding a standing domino across its 25.6 mm width (fingers along world y, tool point at z 0.035 over the spot):
- tool z-axis tilted 0.3 rad TOWARD the base, z = (-0.30, 0, -0.96): j6 2.43 / 2.37 / 2.30 / 2.23 at spots
  x 0.440 / 0.474 / 0.508 / 0.542, j4 -2.35..-1.96. Inside the limit at every spot, best at domino_4 (x 0.542).
- tilted 0.3 or 0.5 rad AWAY from the base: j6 2.97-3.25 at every spot (over the limit).
So domino_4 at x 0.542 is not infeasible: place and stand dominoes with the hand leaning ~0.3 rad toward
the base (not away from it, not 0.5+), and seed the IK from that tilt. Do not cap the tool pose to save j6.
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: Version 0.1.1 targets the gate's dominant failure (46/50, `ik_failure:wrist_singularity`). The lab arm's guard now stops at j6 2.70, but the skill capped j6 targets at 2.80 and planned with a 2.65 soft limit.
I lowered the runtime and planning cap to 2.60 and the planning soft limit to 2.40. Above j6 2.30, the IK's exact null-space projector now pulls j6 back down (gain 0.5), so the other joints absorb the pose instead of the tool pose being traded away.
Dev success went from 0/30 (28 wrist trips) to 1/30 (1 wrist trip; the rest are 27 collisions and 1 grasp_slip). That is the same small gain the earlier 0.1.1 got, and the gate may again call it not significant.
None of the other variants beat it on dev, and each was run once on 30 seeds: shifting the row 2 cm toward the base, an unwind-to
Why it still fails / next: With j6 capped at 2.60, wrist trips fell from 28/30 to 1-2/30, but every episode still fails. The new last tags (`collision` with shelf_1/2/3, shelf_left or the table, and `grasp_slip`) are the ends of miss/slip retry chains, not their causes.
A `PROBE_STAND` run (10 dev seeds) shows the first cause in 4-6/10 seeds is a `liftmiss` on domino_4 or domino_3 that really lies on its NARROW side (true Rd row 2 = [0, ±1, 0], fingers closed to 0-2 mm). The program log shows the camera had called it FLAT, so `_stand` took the flat path (stage relay, then a short-axis pinch) and pinched across the 16.2 mm thickness, which the 17 mm closed lab fingers can never hold.
Two more seeds fail at once in the first relay of domino_4: 100007 hits `shelf_left` at step 86 with a hand tilted toward +y at y ≈ 0.2, and in 100001 the fingers hit the table at step 134 (raising the tilted relay pinch by 10 mm*sin(tilt) moves this to step 4346).
I tried and switched off (flags `SIDE_W_MM`, `TIP_MAX`) a fix that books a domino as side-lying when a short-axis close ends at ≤2 mm, then tips it flat with the closed fingers. Dev stayed 0/30, and the tip's start point on the shelf side put the fingers into shelf_1 (seeds 100000, 100009).
Next attempt: keep the close-width side detection, but tip from the table-centre side (push it toward the shelf, or roll it with a length pinch) and confirm the domino turned (re-pinch width ~8.6 mm) before the stand; also remove relay hands that lean toward +y near shelf_left
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))

- Real trial 12 (0.1.8 = the lab PC round-2 code with the wrist fix, data run at bar 0, seed 20, 2026-12-11
  00:32, operator stop at ~215 s; label grasp_miss; arrays + live.log kept, video lost). Readings are + 17 mm.
  - The WRIST FIX HELD on the real arm: j6 never above 2.60 (its own cap); no swing, freeze or shake.
  - t 14-62: three closes 7.5-8.4 cm ABOVE the table, near the base (0.34, 0.07) and (0.27-0.29, -0.03..-0.02),
    with j4 at -2.98..-3.00: the hand could not get down there with j6 held at 2.60, and it closed on air anyway.
    Never close unless the hand reached its grasp height; never plan picks at x < 0.32.
  - t 78-100: a LENGTH pinch held a domino (reading 32.9 = ~50 mm), carried it and stood it near (0.38, 0.00):
    standing in the live frame, but ~6 cm short of spot_domino_1 (x 0.44).
  - CORRECTED (the first write-up blamed a thickness pinch): t 115-180 were four closes at domino_4's START spot,
    which was EMPTY: domino_4 had been carried and stood up at t 78-100, but perception never booked that
    length pinch as a hold (it only knew the width band), so its record never moved, and the skill went back
    for it. Fixed in DominoTablePerception (a hold by the length counts too). Skill side: after a carry, check
    the camera's record moved with you; a close at ~0 where the record says a domino is means the record is
    stale: re-measure from above, do not retry the spot.
  - t 197-215: went to (0.55, -0.23) beside the right-hand shelf, where there is no domino, and closed on nothing:
    a ghost detection near the shelf. Ignore detections within ~4 cm of a shelf, or confirm them twice.


## lab PC run D, round 1 (2026-12-11 00:12-01:15, from the wrist-fixed seed): 0/50, rejected; code in skills/lab_cell_tilt_D1.py
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 0%)
Change: Version 0.1.1 fixes two motion failures found with probes (PROBE_STAND plus a new SIDEMISS/NOREACH dump). (1) Side relay: in 4 of 10 dev seeds (100003, 100005, 100008, 100009) the length-pinch relay of a narrow-side domino closed 7-26 cm away from it, in mid-air, with j6 at its 2.60 cap and j4 at -3.0. Fix: `_relay` now re-chooses the pinch's finger direction from the arm's current posture (`RELAY_FLIP`), allows 0.5 rad tilts (`SIDE_TILTS`) so the hand can lean toward the base, and never closes when the hand stalled short (`ARRIVE_GUARD`).
(2) Stand carry: in 4 of 10 seeds the carry of a staged domino reached the hover with the right approach axis but twisted 0.88 rad about it, with j7 pinned at 2.85. Fix: `_carry_flip` picks the pinch variant by following the whole pick→lift→carry IK chai
Why it still fails / next: The remaining 28/30 dev failures are almost all `collision`, and the probes show three different causes. First, a side-lying domino right next to the base (domino_4 at x 0.334 in 100003) still cannot be reached in the `_relay` length pinch even with a 0.5 rad lean (NOREACH probe: j6 2.60 at its cap, j4 -2.91), so its retries end in link6-shelf_2. Second, early fingertip-table hits in the tilted relay or stand pinch: 100001 at step 134 (pre-existing), 100006 at step 618 and 100008 at step 260 (both new with this version, probably the flipped relay pinch putting the lower pad corner down). Third, in 100002 the side relay's length pinch closes to 1 mm with the hand right over a domino the twin reports at z 0.024 (SIDEMISS probe); I could not explain that height for a side-lying domino. After the joint-space carry, failures move later, to link6-shelf_2 (100004, 100005) during a later domino or the retries, which only the dev_eval tags show, not a probe. Next attempt: push dominoes at x < 0.36 outward with the closed gripper before any pinch; check the lowest pad corner (tcp z − pad half-width·sin(tilt)) against the table for every relay hand, including the flipped one; and log the phase at each shelf_2 contact.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))


- Real trial 13 (0.1.8 + the length-hold perception fix, seed 20, 2026-12-11 01:32; stopped by the lab PC at
  ~60 s): the same start as trial 12. With j6 held at 2.60 and j4 at -3.00 the hand could not get down to
  domino_4 (x 0.36, y 0.11): it closed 10 cm above it, then near the base at (0.29, -0.05) 12 cm up, then
  went back and forth between the two. Run D's round 1 code (lab_cell_tilt_D1.py: ARRIVE_GUARD, RELAY_FLIP,
  0.5 rad tilts toward the base) targets exactly this but was not yet run on the arm. Video on the lab PC.


## Real trials 14-17 on the lab arm (lab_cell_night_A5_r2 = 0.4.2.A, 14/50 lab twin), 2026-12-11
FOCUS FOR THIS RUN: fix what the real arm showed below, starting from lab_cell_night_A5_r2 (keep TIP_FALLBACK,
ARRIVE_GUARD, JHOVER: they work on the arm). Measured on hardware; videos on the lab PC.
- What works on the arm: D4 near the base (0.36, 0.11) is freed by the tip fallback and carried to ~(0.34, 0.0)
  (trials 14, 17). Stands at spots 2 and 3 work: trial 14 stood one domino at (0.474, 0.008); trial 15 stood one at
  (0.512, 0.003) (spot 3) and one at (0.476, 0.0) (spot 2). The wrist stayed at j6 <= 2.60 throughout.
- 1. JOINT 4 LIMIT (trial 17, seed 20, ended at 51 s): after moving D4 to (0.33, 0.0) the skill went back toward the
  base at (0.329, 0.057, 0.154) and the real arm's controller ENDED THE SKILL (BridgeError robot_ended_skill) at
  j4 -2.99, j6 2.60. Earlier trials also died near j4 -3.0. Never command j4 below about -2.90 (the real arm
  stops before the URDF limit -3.07): choose another pose / IK branch, or leave a domino that needs it for later.
- 2. PHANTOM RECORDS / GHOSTS (trials 12, 14, 15): the skill grasps where the camera record says a domino is
  when nothing is there. Trial 14: ~2 minutes (175-290 s) of grasp/release at (0.577, -0.03), finger reading 0 mm
  (empty), domino_3's record stuck there; nothing was ever at that spot. Trial 15: the arm went to (0.43, -0.25)
  beside the right-hand shelf (ghost), operator e-stopped. Trial 12: (0.55, -0.23) beside the shelf. A close that
  reads ~0 mm where a record says a domino is means the record is wrong: re-observe with the hand clear of the
  view, drop it, do not retry the same spot. Ignore detections within ~4 cm of a shelf unless seen twice.
- 3. HAND OPENS IN THE AIR (trial 16, seed 28, all flat): held a domino over spot 4 at (0.536, 0.0, 0.12) with
  j6 pinned at 2.60 for ~25 s, could not get down to place it, then opened 13 cm up and dropped it. Never open
  above ~3 cm: if the place pose is unreachable, set it down where you are or at a reachable staging spot.
- 4. A deliberate posture change after a stand (joints 1-4 turning ~1 rad with the tool still) scores ~1.85 on
  the self-motion guard; the twin's guard trips at 1.8. Prefer posture changes with the hand moving, or slower.
- 5. STOP-GO JERKING (trial 18, seed 20, 2026-12-11 18:47, operator e-stopped at ~62 s): two descents to domino_4
  near the base (0.37, 0.10, z 0.034-0.039) with the hand open, no close; then over (0.388, 0.023, 0.118) the
  joint COMMAND alternated between two postures for the same hover, e.g. [0.002,-0.019,-0.083,-2.659,0.747,2.391,
  -1.600] and [0.025,0.042,-0.096,-2.652,0.800,2.429,-1.656], each jump ~0.05 rad in under 0.5 s, with 1-10 s
  holds between (44-46 s: sign flips on all joints). The arm jerked back and forth. Control cadence was steady
  (20 Hz); this is the skill re-planning between two IK solutions. Once a posture is chosen for a hover, keep it:
  do not re-solve from scratch every step or flip branches while the target is unchanged.
## franka_rebuild_fallen_dominoes_lab 0.1.1 (from 0.1.0 at 28%)
Change: This round did not improve the skill: only `version` changed to "0.1.1", so the behaviour is identical to lab_cell_night_A5_r2@0.1.0.
I tried two single-parameter changes aimed at the collision and grasp_slip chains: the j4 planning lower limit from -3.00 to -2.90 (the real-arm trial 17 stop), and HOLD_OFF from 0.016 to 0.012 (a deeper pinch).
On 30 dev seeds the baseline scored 7/30 (23%), the j4 change 4/30 (13%) and the HOLD_OFF change 3/30 (10%). Both were worse or within noise, so I reverted them.
I did not find a root cause for the dominant failures, which are `collision` (22 of 30 dev seeds).
Results are single dev runs with roughly ±8 points of noise.
Why it still fails / next: The remaining failures are mostly `collision` tags (22/30 dev, 34/50 gate), and the last tag is usually the end of a grasp_slip / grasp_miss retry chain on domino_2, domino_3 or domino_4, so it is not the cause. Typical last contacts are right_finger-table, hand-domino, and link4/5/6/7 against shelf_2, shelf_3 or shelf_left, as the dev event lists show. Seed 100008 fails at step 254 with left_finger-table in the first approach, before any grasp, which points at the first pick pose and not at the carry. Lowering the j4 limit to -2.90 and a deeper pinch (HOLD_OFF 0.012) both lowered dev success (4/30 and 3/30 against 7/30), so neither is the cause. The next attempt should log the phase and fingertip height at each finger-table force stop (seed 100008 first), then fix the first slip at its source, ahead of the later retry collisions.
Gate: REJECTED (no significant gain vs 0.1.0: +0/-0 p=1 (alpha 0.1))

- 6. RELEASED DOMINO NEVER RE-MEASURED (trial 19): after the relay, domino_4's record kept the hand's release height
  (22 mm; flat it is 8 mm) and the re-grasp closed above it twice. Fixed in DominoTablePerception (perception:settled).
- 7. SPOT 4 WORKS (trials 21-23, 25, seed 26): pick end to end near the base, stage at (0.39, 0), re-grip across the
  width (reading ~7.8), carry, stand on spot 4 (trial 22: 0.543, 0.002). Then leaving it, j1 and j3 turned against each
  other at the 0.4 rad/s cap and the real arm shuddered (measured j1 -2.1..+0.9 rad/s). The real arm now caps joints at
  0.25 rad/s (trial 20 did the same motion at 0.19-0.26 smoothly; trial 25 ran 6 min with no shudder).
- 8. OPEN FINGERS KNOCK A STANDING NEIGHBOUR (trial 25): re-gripping a domino lying at spot 3 with the fingers open
  ~97 mm knocked domino_4 off spot 4 (34 mm away). Near a standing domino open only part way (skills/lab_cell_A5_hwfix3.py).
- 9. JOINT 5 HELD (trials 23, 24): j5 stayed at -0.01 / 0.20 rad for ~30 s while commanded 0.7 / -0.69 (others within
  0.03 rad), folded near the base (j4 -2.75); audible; no cable snag; then recovered. Cause unknown.
