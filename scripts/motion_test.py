"""How this arm follows streamed joint targets: a few out-and-back joint moves in the air.

Real can trial 1 on iam-bashful (2026-12-10) oscillated: joints 2 and 4 swung 0.1-0.3 rad around
smooth commands at ~2 Hz and the hand came down to the table. A linear lag model fitted to the
recordings explains only about a third of the swing, so this measures the arm directly: each test
moves joint 2 and/or joint 4 from the bridge's home and back, with a hold at each end, and records
commanded vs measured joints at 20 Hz (the rate RealEnv streams at).

Every pose keeps the hand 0.37-0.67 m above the table (FK checked before sending). The bridge's own
limits (0.5 rad/s per joint, watchdog, franka-interface walls and reflexes) stay in force.

    # bridge running (as hardware_run.sh starts it), robot blue, someone at the e-stop:
    .venv/bin/python scripts/motion_test.py [--out runs/real/motion_test_<time>] [--only T1,T2]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from skillforge.real.franka_bridge import SIM_HOME, BridgeError, FrankaBridgeRobotIO

DT = 0.05  # s: RealEnv's control period


def profile(amp: float, vmax: float, amax: float | None) -> np.ndarray:
    """Positions (rad, from 0) for 0 -> amp -> 0 at peak speed vmax. amax None = instant speed changes
    (full speed at once, as at the start of can trial 1)."""
    hold = [0.0] * int(1.0 / DT)

    def leg(a):
        x, v, out = 0.0, 0.0, []
        sign = np.sign(a)
        while abs(x) < abs(a) - 1e-9:
            rem = abs(a) - abs(x)
            if amax is None:
                v = vmax
            else:
                vstop = np.sqrt(2 * amax * rem)  # brake in time to stop at the end
                v = min(v + amax * DT, vmax, vstop)
            x = sign * min(abs(x) + max(v, 1e-3) * DT, abs(a))
            out.append(x)
        return out

    up = leg(amp)
    back = [amp + d for d in leg(-amp)]
    end_hold = [0.0] * int(2.0 / DT)
    return np.array(hold + up + [amp] * int(2.0 / DT) + back + end_hold)


# name: (joint indices, amplitudes (rad), peak speed (rad/s), acceleration (rad/s^2) or None)
TESTS = {
    "T1": ((1,), (0.20,), 0.2, 1.0),         # joint 2, slow, smooth
    "T2": ((1,), (0.20,), 0.4, 1.0),         # joint 2, faster, smooth
    "T3": ((3,), (-0.30,), 0.2, 1.0),        # joint 4, slow, smooth
    "T4": ((3,), (-0.30,), 0.4, 1.0),        # joint 4, faster, smooth
    "T5": ((1, 3), (0.20, 0.25), 0.5, 2.0),  # joints 2+4 together (as the can start), 0.5 rad/s, smooth
    "T6": ((1, 3), (0.20, 0.25), 0.5, None),  # same, instant start and stop (full speed at once, as the can start)
}


def check_poses(home: np.ndarray) -> None:
    """Refuse a test pose whose hand would come below 0.30 m or near franka-interface's walls."""
    import json as _json

    from skillforge.contracts import TaskSpec
    from skillforge.real.controller import MujocoController

    task = TaskSpec.model_validate(_json.loads(Path("tasks/franka_stack_can_pyramid_bashful.json").read_text()))
    c = MujocoController(task)
    for name, (joints, amps, _, _) in TESTS.items():
        q = home.copy()
        for j, a in zip(joints, amps):  # noqa: B905
            q[j] += a
        p = c.fk(q)[0]
        assert p[2] > 0.30 and p[0] < 0.65 and abs(p[1]) < 0.3, f"{name}: hand at {p.round(3)} is too low/far"
        print(f"{name}: joints {[j + 1 for j in joints]} by {amps} rad, peak {TESTS[name][2]} rad/s, "
              f"{'instant start/stop' if TESTS[name][3] is None else f'accel {TESTS[name][3]} rad/s^2'}; "
              f"far end hand at {p.round(3)}")


def run_test(robot: FrankaBridgeRobotIO, home: np.ndarray, name: str) -> dict:
    joints, amps, vmax, amax = TESTS[name]
    prof = {j: profile(a, vmax, amax) for j, a in zip(joints, amps)}  # noqa: B905
    n = max(len(p) for p in prof.values())
    cmd, meas, ts = [], [], []
    t0 = time.monotonic()
    for i in range(n):
        q = home.copy()
        for j, p in prof.items():
            q[j] += p[min(i, len(p) - 1)]
        robot.send_joint_targets(q, 0.0)
        st = robot.read_state()
        cmd.append(q)
        meas.append(np.asarray(st.q, dtype=float))
        ts.append(time.monotonic() - t0)
        wait = t0 + (i + 1) * DT - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    cmd, meas = np.array(cmd), np.array(meas)
    err = cmd - meas
    hold = slice(n - int(1.5 / DT), n)  # the last 1.5 s: command still, does the arm ring?
    out = {"max_err": np.abs(err).max(0).round(4).tolist(),
           "ring_ptp_end": np.ptp(meas[hold], axis=0).round(4).tolist(),
           "final_err": np.abs(err[-1]).round(4).tolist()}
    return {"cmd": cmd, "meas": meas, "t": np.array(ts), "summary": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"runs/real/motion_test_{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument("--only", default="", help="comma-separated test names (default: all, in order)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    names = [s for s in a.only.split(",") if s] or list(TESTS)
    home = np.array(SIM_HOME, dtype=float)
    check_poses(home)
    if input("REAL ARM: table clear, someone at the e-stop, run these moves? [y/N] ").strip().lower() != "y":
        print("not run")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    with FrankaBridgeRobotIO(port=a.port) as robot:
        robot.home()
        for name in names:
            print(f"== {name} ...", flush=True)
            try:
                r = run_test(robot, home, name)
            except BridgeError as e:
                print(f"{name}: the robot ended the skill ({e}); stopping the test")
                summary[name] = {"error": str(e)}
                break
            np.savez_compressed(out / f"{name}.npz", cmd=r["cmd"], meas=r["meas"], t=r["t"])
            summary[name] = r["summary"]
            s = r["summary"]
            print(f"{name}: max |cmd-meas| j2 {s['max_err'][1]:.3f} j4 {s['max_err'][3]:.3f} rad; "
                  f"ringing at the end j2 {s['ring_ptp_end'][1]:.3f} j4 {s['ring_ptp_end'][3]:.3f} rad")
            robot.home()
        robot.stop()
    (out / "summary.json").write_text(json.dumps({"tests": {k: list(TESTS[k][:2]) + list(TESTS[k][2:]) for k in names},
                                                  "results": summary}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
