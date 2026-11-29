"""Side-by-side video: the same task, seed and skill on several arm twins (or several skills).

    # the original mug skill on both lab Frankas
    python scripts/record_twins.py --task tasks/franka_hang_mug.json --seed 2000 \
        --panel franka_lab_1=hang_mug --panel franka_lab_2=hang_mug

    # lab_2 before vs after the transfer (best skill of a run's 'scoped' condition)
    python scripts/record_twins.py --task tasks/franka_hang_mug.json --seed 2000 \
        --panel "franka_lab_2=hang_mug=original" \
        --panel "franka_lab_2=best:runs/transfer/<run>/library/franka_lab_2-scoped=after transfer"

Views (--view): front (default: from the far end of the table, facing the robot), front_high, side
(from the frame side), top, default; tune with --distance (smaller = closer) and --lookat.
--size W H sets pixels per panel (default 1280 720). --find-success N records the first seed from
--seed that succeeds on every panel.

A panel is ARM=SKILL[=LABEL]. ARM is a file in robots/ (franka_ideal, franka_lab_1, franka_lab_2), or
an env factory module:attr, e.g. skillforge.real.lab_twin:make_env (the lab cell's twin).
SKILL is a skillforge.skills module (hang_mug, place_in_order, dominoes:ToppleChain), a path.py[:Class],
or best:LIBRARY_DIR (the best accepted version for the task in a SkillLibrary, e.g. one of a
transfer run's library/ dirs). Each panel is captioned with the arm's quirks and, at the end,
the result. Writes an mp4 (needs imageio-ffmpeg) or else a GIF next to it.
Rendering is offscreen; on a laptop with a screen nothing special is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from skillforge.contracts import TaskSpec
from skillforge.eval.harness import run_episode
from skillforge.sim.arm_twin import load_quirks, make_env_for
from skillforge.skills.loader import load_skill


def skill_source(ref: str, task: TaskSpec):
    if ref.startswith("best:"):
        from skillforge.agents.library import SkillLibrary

        got = SkillLibrary(ref[5:]).best(task.id)
        if got is None:
            sys.exit(f"no accepted version of {task.id} in {ref[5:]}")
        return got[0]
    from skillforge.cli import load_seed_skill

    return load_seed_skill(ref)


VIEWS = {  # MuJoCo free camera: lookat (x, y, z), distance, azimuth, elevation. The robot base is at the origin facing +x.
    "front": ((0.45, 0.0, 0.10), 1.05, 180.0, -22.0),  # from the far end of the table, facing the robot
    "front_high": ((0.45, 0.0, 0.05), 1.15, 180.0, -40.0),
    "side": ((0.45, 0.0, 0.10), 1.05, 90.0, -20.0),  # from the frame side (+y), clear of the shelves
    "top": ((0.45, 0.0, 0.0), 1.0, 180.0, -80.0),
    "default": ((0.35, 0.0, 0.25), 2.1, 150.0, -25.0),  # MujocoEnv's own
}


def camera(view: str, lookat=None, distance=None, azimuth=None, elevation=None):
    import mujoco

    la, d, az, el = VIEWS[view]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat if lookat is not None else la
    cam.distance = distance if distance is not None else d
    cam.azimuth = azimuth if azimuth is not None else az
    cam.elevation = elevation if elevation is not None else el
    return cam


def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


CAPTIONS = True


def caption(img: np.ndarray, lines: list[str], ok: bool | None = None) -> np.ndarray:
    if not CAPTIONS:
        return img
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return img
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    size = max(14, im.height // 30)
    f = _font(size)
    pad = size // 2
    h = (size + pad) * len(lines) + pad
    d.rectangle([0, 0, im.width, h], fill=(0, 0, 0))
    for i, s in enumerate(lines):
        d.text((pad, pad + (size + pad) * i), s, fill=(255, 255, 255), font=f)
    if ok is not None:
        hb = size + 2 * pad
        d.rectangle([0, im.height - hb, im.width, im.height], fill=(20, 120, 40) if ok else (150, 30, 30))
        d.text((pad, im.height - hb + pad), "SUCCESS" if ok else "FAILED", fill=(255, 255, 255), font=f)
    return np.asarray(im)


def _enc(img: np.ndarray) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _dec(b: bytes) -> np.ndarray:
    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def env_factory(arm: str):
    """robots/<arm>.json, or an env factory 'module:attr' (e.g. skillforge.real.lab_twin:make_env)."""
    if ":" in arm:
        import importlib

        mod, _, attr = arm.partition(":")
        return getattr(importlib.import_module(mod), attr)
    return make_env_for(arm)


def quirk_line(name: str) -> str:
    if ":" in name:
        return "lab twin: gripper acts 0.5 s late, held cans booked as the lab camera does, 20 N stop" \
            if "lab_twin" in name else name
    q = load_quirks(name)
    b = np.round(np.asarray(q.tcp_bias) * 1000, 1)
    return f"gripper delay {q.grip_delay / 20:.2f} s, hand offset {b.tolist()} mm" + ("" if q.measured else " (assumed)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--panel", action="append", required=True, help="ARM=SKILL[=LABEL], repeatable")
    ap.add_argument("--every", type=int, default=2, help="render every N control steps")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--out", default=None, help="output .mp4 (default runs/videos/<task>-seed<seed>-<view>.mp4)")
    ap.add_argument("--view", choices=sorted(VIEWS), default="front")
    ap.add_argument("--lookat", type=float, nargs=3, default=None, help="override the view's look-at point (m)")
    ap.add_argument("--distance", type=float, default=None, help="override the view's distance (m): smaller = closer")
    ap.add_argument("--azimuth", type=float, default=None)
    ap.add_argument("--elevation", type=float, default=None)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"), help="pixels per panel")
    ap.add_argument("--no-caption", action="store_true", help="no text on the frames (result bar too)")
    ap.add_argument("--find-success", type=int, default=0, metavar="N",
                    help="try up to N seeds from --seed (no rendering) and record the first that succeeds on every panel")
    a = ap.parse_args()
    global CAPTIONS
    CAPTIONS = not a.no_caption
    task = TaskSpec.model_validate(json.loads(Path(a.task).read_text()))
    panels = []
    for spec in a.panel:
        arm, ref, *label = spec.split("=", 2)
        panels.append((arm, ref, label, skill_source(ref, task)))
    if a.find_success:
        for s in range(a.seed, a.seed + a.find_success):
            res = [run_episode(env_factory(arm)(task), load_skill(src), task, s).success for arm, _, _, src in panels]
            print(f"seed {s}: {res}", flush=True)
            if all(res):
                a.seed = s
                break
        else:
            sys.exit(f"no seed in {a.seed}..{a.seed + a.find_success - 1} succeeds on every panel")
    w, h = a.size
    cam = camera(a.view, a.lookat, a.distance, a.azimuth, a.elevation)
    columns = []  # per panel: JPEG-encoded frames (raw 1280x720 frames of a long episode do not fit in memory)
    for arm, ref, label, src in panels:
        env = env_factory(arm)(task, render_size=(h, w))
        inner = getattr(env, "env", env)
        inner.model.vis.global_.offwidth = max(int(inner.model.vis.global_.offwidth), w)
        inner.model.vis.global_.offheight = max(int(inner.model.vis.global_.offheight), h)
        name = arm.split(":")[0].rsplit(".", 1)[-1] if ":" in arm else arm
        head = [f"{name}: {label[0] if label else src.name + '@' + src.version}", quirk_line(arm)]
        frames: list[bytes] = []
        last: dict = {}

        def hook(e, i, frames=frames, head=head, last=last):
            if i % a.every == 0:
                img = e.render(cam)
                if img is not None:
                    last["raw"] = np.asarray(img)[..., :3].astype(np.uint8)
                    frames.append(_enc(caption(last["raw"], head)))

        ep = run_episode(env, load_skill(src), task, a.seed, on_step=hook)
        if not frames:
            sys.exit("no frames: offscreen rendering is unavailable here (see MUJOCO_GL)")
        frames += [_enc(caption(last["raw"], head, ep.success))] * int(a.fps * 1.5)  # hold the result
        print(f"{arm} {ref}: success={ep.success} steps={ep.n_steps} failure={ep.failure} frames={len(frames)}", flush=True)
        columns.append(frames)
    n = max(len(c) for c in columns)
    columns = [c + [c[-1]] * (n - len(c)) for c in columns]
    out = Path(a.out or f"runs/videos/{task.id}-seed{a.seed}-{a.view}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    def frame(i):
        return np.concatenate([_dec(c[i]) for c in columns], axis=1)

    try:
        with imageio.get_writer(out, fps=a.fps, macro_block_size=1, quality=9) as wr:
            for i in range(n):
                wr.append_data(frame(i))
    except Exception as e:  # no ffmpeg plugin: a GIF instead (smaller, 256 colours)
        out = out.with_suffix(".gif")
        imageio.mimwrite(out, [frame(i)[::2, ::2] for i in range(0, n, 2)], duration=2 / a.fps)
        print(f"(mp4 unavailable: {type(e).__name__}: {e}; wrote a half-size GIF. For mp4: pip install imageio-ffmpeg)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip interpreter teardown: GL contexts segfault there on some drivers
