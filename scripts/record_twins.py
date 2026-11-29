"""Side-by-side video: the same task, seed and skill on several arm twins (or several skills).

    # the original mug skill on both lab Frankas
    python scripts/record_twins.py --task tasks/franka_hang_mug.json --seed 2000 \
        --panel franka_lab_1=hang_mug --panel franka_lab_2=hang_mug

    # lab_2 before vs after the transfer (best skill of a run's 'scoped' condition)
    python scripts/record_twins.py --task tasks/franka_hang_mug.json --seed 2000 \
        --panel "franka_lab_2=hang_mug=original" \
        --panel "franka_lab_2=best:runs/transfer/<run>/library/franka_lab_2-scoped=after transfer"

A panel is ARM=SKILL[=LABEL]. ARM is a file in robots/ (franka_ideal, franka_lab_1, franka_lab_2).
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


def caption(img: np.ndarray, lines: list[str], ok: bool | None = None) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return img
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    h = 16 * len(lines) + 8
    d.rectangle([0, 0, im.width, h], fill=(0, 0, 0))
    for i, s in enumerate(lines):
        d.text((6, 4 + 16 * i), s, fill=(255, 255, 255))
    if ok is not None:
        d.rectangle([0, im.height - 26, im.width, im.height], fill=(20, 120, 40) if ok else (150, 30, 30))
        d.text((6, im.height - 20), "SUCCESS" if ok else "FAILED", fill=(255, 255, 255))
    return np.asarray(im)


def quirk_line(name: str) -> str:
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
    ap.add_argument("--out", default=None, help="output .mp4 (default runs/videos/<task>-seed<seed>.mp4)")
    a = ap.parse_args()
    task = TaskSpec.model_validate(json.loads(Path(a.task).read_text()))
    columns = []
    for spec in a.panel:
        arm, ref, *label = spec.split("=", 2)
        src = skill_source(ref, task)
        env = make_env_for(arm)(task)
        frames: list[np.ndarray] = []

        def hook(e, i, frames=frames):
            if i % a.every == 0:
                img = e.render()
                if img is not None:
                    frames.append(np.asarray(img)[..., :3].astype(np.uint8))

        ep = run_episode(env, load_skill(src), task, a.seed, on_step=hook)
        if not frames:
            sys.exit("no frames: offscreen rendering is unavailable here (see MUJOCO_GL)")
        head = [f"{arm}: {label[0] if label else src.name + '@' + src.version}", quirk_line(arm)]
        frames = [caption(f, head) for f in frames]
        frames.append(caption(frames[-1], head, ep.success))
        frames += [frames[-1]] * int(a.fps)  # hold the result for a second
        print(f"{arm} {ref}: success={ep.success} steps={ep.n_steps} failure={ep.failure} frames={len(frames)}")
        columns.append(frames)
    n = max(len(c) for c in columns)
    columns = [c + [c[-1]] * (n - len(c)) for c in columns]
    video = [np.concatenate([c[i] for c in columns], axis=1) for i in range(n)]
    out = Path(a.out or f"runs/videos/{task.id}-seed{a.seed}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    try:
        imageio.mimwrite(out, video, fps=a.fps, macro_block_size=1)
    except Exception as e:  # no ffmpeg plugin: a GIF instead
        out = out.with_suffix(".gif")
        imageio.mimwrite(out, video[::2], duration=2 / a.fps)
        print(f"(mp4 unavailable: {type(e).__name__}; wrote a GIF)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip interpreter teardown: GL contexts segfault there on some drivers
