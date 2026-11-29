"""T1: simulation backends. Every env implements contracts.SimEnv."""

import os
import sys


def default_mujoco_gl() -> None:
    """Pick a headless GL backend if none is set. MuJoCo reads MUJOCO_GL once, at import.

    Linux without a DISPLAY (a server, or the evaluation sandbox, which drops DISPLAY): osmesa if
    libOSMesa is installed, else egl if libEGL is (a desktop with a GPU driver has it, often not
    libosmesa6: `import mujoco` then failed in the sandbox with 'NoneType has no attribute
    glGetError', 2026-11-29), else osmesa as before. Set MUJOCO_GL yourself to choose.
    """
    if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
        from ctypes.util import find_library

        if find_library("OSMesa"):
            os.environ["MUJOCO_GL"] = "osmesa"
        elif find_library("EGL"):
            os.environ["MUJOCO_GL"] = "egl"
        else:
            os.environ["MUJOCO_GL"] = "osmesa"


default_mujoco_gl()

from .stub_env import StubEnv  # noqa: E402
from .success import is_success  # noqa: E402

PHYSICS_SOURCES = ("menagerie:", "mjcf:", "urdf:")


def make_env(task, **kwargs):
    """Pick a backend from task.scene.robot.source.

    'stub' -> StubEnv; 'menagerie:<dir>[/<file>]', 'mjcf:<path>', 'urdf:<path>' -> MujocoEnv
    (needs the `sim` extra; menagerie models are fetched into assets/cache/ on first use).
    """
    src = task.scene.robot.source
    if src == "stub":
        return StubEnv(task)
    if src.startswith(PHYSICS_SOURCES):
        from .mujoco_env import MujocoEnv  # lazy: mujoco is an optional dependency

        return MujocoEnv(task, **kwargs)
    raise NotImplementedError(f"no sim backend for robot source '{src}'")


__all__ = ["StubEnv", "default_mujoco_gl", "is_success", "make_env"]
