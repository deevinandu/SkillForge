# Lab can pyramid: PlaceInOrder 0.2.2 from the camera-twin campaign (2026-11-29)

Sim only: the camera twin, i.e. the lab twin (slow gripper, 20 N force stop) seen through the lab's
D415 at its hand-eye calibrated pose (`T_world_cam.json` of 2026-11-27) with the lab's own
TablePerception and can estimator. Nothing here ran on the arm.

`place_in_order.py` is attempt v01 of the campaign's lab task (runs/campaigns/20261129T141434Z, not in
git), versioned 0.2.2.

**What it changes** (the worker's diagnosis): every drop was a `safety:force` stop while seating a can.
The gripper acts ~10 steps late and takes ~20 more to close, but 0.2.0 lifted after a 10-step settle,
so the fingers clamped a few mm into the lift, the can sat lower in the hand than booked, and the
insert pushed it into the table past 20 N. 0.2.2 holds grip and release commands for 32 steps
(`grip_settle`) and stops each insert 4 mm above the spot (`SeatAbove`), so the can drops the last bit.

| Version | Camera twin, seeds 0-99 |
|---|---|
| 0.2.0 (on the arm now) | 35/100 (54 dropped, 8 wrong placement, 3 grasp slip) |
| **0.2.2** | **85/100** (Wilson 95% 0.767-0.907) |

Accepted into the library at a lower-bound bar of **0.75**, by the user's decision (the default bar is
0.9). On the lab machine:

    python -m skillforge.real register tasks/franka_stack_can_pyramid_lab.json \
        --skill-file results/2026-11-29-camera-campaign/place_in_order.py:PlaceInOrder --version 0.2.2 \
        --env skillforge.real.camera_twin:make_env --seeds 0-99 --min-lower 0.75
    python -m skillforge.real approve tasks/franka_stack_can_pyramid_lab.json 0.2.2 --by "<name>"

then `SKILL=0.2.2` in run.sh, `./run.sh dry 0-4`, and a real trial. Untested on the arm.
