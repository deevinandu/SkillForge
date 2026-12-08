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
