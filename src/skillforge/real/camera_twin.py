"""T7: the lab twin seen through the lab's camera: the skill gets what the real arm's perception gives it.

`LabTwinEnv` (lab_twin.py) reproduces the lab arm (slow gripper, force stop, force hidden from the
skill), but hands the skill every can's TRUE position. On the arm the skill only knows what the
lab's perception reports. `CameraTwinEnv` closes that gap:

- **The camera**: one fixed RealSense D415 named "fixed", as in the lab (`real/lab.py`), rendered by
  MuJoCo at the hand-eye calibrated pose: position (0.549, 0.397, 0.530) m in the base frame
  (calibrated 2026-11-27, tag rms 1.4 mm, HANDOVER). If the calibration file is present
  (`LAB_EXTRINSICS`, or `extrinsics=`), its full pose (rotation included) is used; otherwise the
  camera looks from that position at the work area (`LOOK_AT`), level, which is the calibration's
  position but only an approximation of its rotation. Focal length from the measured D415
  intrinsics (fy 608.0 px at 640x480). Depth noise grows with distance squared, as a stereo depth
  camera's does (`depth_noise` at 1 m; an assumption, not a measurement).
- **The perception**: the lab's own stack, unchanged: `TablePerception` over
  `IdenticalCylinderEstimator` (measure the table when the view is clear, carry held cans by
  bookkeeping, a can the arm hides is unknown, not moved). It runs synchronously on SIM time (the
  lab runs it in a thread on the wall clock), so the same seed gives the same episode
  (CLAUDE.md). The lab's ~0.3 s measurement latency is not modelled.
- **The arm**: `LabTwinEnv` underneath (grip delay, 20 N force stop, no contact force for the skill).

Success, termination and the failure events still come from the TRUE sim state. Perception events
(`perception:slip:<can>`) are added to the step's events.

Known gap this reproduces: the lab perception reports every can UPRIGHT (it does not estimate
orientation), so a knocked-over can is never seen lying down; a recovery skill that stands cans
up cannot work through it until the perception estimates orientation.

For a campaign or forge run: `--env skillforge.real.camera_twin:make_env`. Needs a GL backend.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np

from skillforge.contracts import Action, ObjectState, Observation, StepInfo, TaskSpec
from skillforge.perception import CameraFrame, SimFrameSource

CAMERA = "fixed"
LAB_CAMERA_POS = (0.549, 0.397, 0.530)  # metres, base frame: hand-eye calibration 2026-11-27
LOOK_AT = (0.48, -0.05, 0.03)  # the start area and the pyramid spots, between them
D415_FY, D415_SIZE = 608.0, (480, 640)  # measured intrinsics at 640x480 (fx 608.7, cx 331.2, cy 246.5)
LAB_EXTRINSICS = os.environ.get("SKILLFORGE_LAB_EXTRINSICS", "runs/real/handeye/2026-11-27/T_world_cam.json")
DEPTH_NOISE = 0.004  # m at 1 m, x z^2 (assumed: a D415 at ~0.7 m)


def look_at_pose(eye, target) -> np.ndarray:
    """T_world_cam (OpenCV axes: x right, y down, z forward) of a level camera at `eye` looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def lab_camera_pose(extrinsics: str | Path | None = None) -> tuple[np.ndarray, str]:
    """The lab camera's pose and where it came from ('calibration' or 'position + look-at')."""
    path = Path(extrinsics or LAB_EXTRINSICS)
    if path.exists():
        from .realsense import load_extrinsics

        return np.asarray(load_extrinsics(path), float), "calibration"
    return look_at_pose(LAB_CAMERA_POS, LOOK_AT), "position + look-at"


class PosedSimCamera(SimFrameSource):
    """`SimFrameSource` with one camera at an explicit pose `T_world_cam` and focal length `fy`
    (at `size`): the renderer's camera is placed exactly there, roll included."""

    def __init__(self, env, T_world_cam: np.ndarray, *, name: str = CAMERA, fy: float = D415_FY,
                 size: tuple[int, int] = D415_SIZE, depth_noise: float = DEPTH_NOISE, **kw):
        from skillforge.perception.frames import VirtualCamera

        self.T = np.asarray(T_world_cam, float)
        self.fovy = float(np.degrees(2 * np.arctan((size[0] / 2) / fy)))
        super().__init__(env, size=size, virtual=(VirtualCamera(name, (0.5, 0.0, 0.0), 1.0, 180.0, -45.0),),
                         depth_noise=depth_noise, **kw)
        self.name = name

    def capture(self, camera: str) -> CameraFrame | None:
        if camera != self.name:
            return None
        r = self._get_renderer()
        if r is None:
            return None
        mj, data = self._mj, self.env.data
        h, w = self.size
        cam, _ = self._camera(camera)
        r.update_scene(data, camera=cam, scene_option=self._opt)
        R, p = self.T[:3, :3], self.T[:3, 3]
        for eye in r.scene.camera:  # both GL eyes at the calibrated pose; frustum from the focal length
            eye.pos[:] = p
            eye.forward[:] = R[:, 2]
            eye.up[:] = -R[:, 1]
            top = eye.frustum_near * np.tan(np.radians(self.fovy) / 2)
            eye.frustum_top, eye.frustum_bottom = top, -top
            eye.frustum_width = top * w / h
            eye.frustum_center = 0.0
        f = (h / 2) / np.tan(np.radians(self.fovy) / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        rgb = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        depth[depth > self.max_depth] = 0.0
        if self.depth_noise > 0:
            noise = self._rng.normal(0.0, 1.0, depth.shape).astype(np.float32)
            depth = np.where(depth > 0, depth + self.depth_noise * depth * depth * noise, 0.0).astype(np.float32)
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        is_geom = seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
        masks = {n: is_geom & (seg[:, :, 0] == gid) for gid, n in self._geom_to_obj.items()}
        return CameraFrame(rgb=rgb, depth=depth, K=K, T_world_cam=self.T.copy(), t=float(data.time), name=camera, masks=masks)


class CameraTwinEnv:
    """`contracts.SimEnv`: `LabTwinEnv`, with object poses replaced by the lab perception's estimates."""

    def __init__(self, task: TaskSpec, *, extrinsics: str | Path | None = None, depth_noise: float = DEPTH_NOISE,
                 table_kw: dict | None = None, **twin_kw):
        from .background import TablePerception
        from .cans import IdenticalCylinderEstimator
        from .lab_twin import LabTwinEnv

        self.twin = LabTwinEnv(task, **twin_kw)
        self.task = task
        self.T, self.pose_source = lab_camera_pose(extrinsics)
        self.frames = PosedSimCamera(self._mujoco(), self.T, depth_noise=depth_noise)
        self._t = 0.0
        from .dominoes import DominoEstimator, DominoTablePerception, identical_boxes

        bx, by = task.scene.robot.base_pose.pos[:2]
        if identical_boxes(task):  # dominoes
            inner, kind = DominoEstimator(), DominoTablePerception
        else:
            inner, kind = IdenticalCylinderEstimator(), TablePerception
        inner.reset(task)
        self.table = kind(inner, self.frames, CAMERA, sync=True, clock=lambda: self._t,
                          base_xy=(bx, by), **(table_kw or {}))

    def _mujoco(self):
        """The MujocoEnv inside the wrappers (they forward attribute lookups, so unwrap by type)."""
        from skillforge.sim.mujoco_env import MujocoEnv

        env = self.twin
        while not isinstance(env, MujocoEnv):
            env = env.env
        return env

    def __getattr__(self, name):  # randomization_sample, render, close of the twin ...
        return getattr(self.twin, name)

    def _view(self, obs: Observation) -> Observation:
        self._t = float(obs.t)
        est = self.table.estimate(None, obs)
        out = copy.copy(obs)
        objs = dict(obs.objects)
        for n, e in est.items():
            if n in objs and e.found:
                objs[n] = ObjectState(pos=np.asarray(e.pos, float).copy(), quat=np.asarray(e.quat, float).copy())
        out.objects = objs
        return out

    def reset(self, seed: int) -> Observation:
        obs = self.twin.reset(seed)
        self.frames.reseed(seed)
        if self.task.scene.scatter is not None:  # name the dominoes from where this seed starts them
            from .core import draw_placement, start_estimator

            _, targets = draw_placement(self.task, seed)
            start_estimator(self.table, {n: (t.pos, t.quat) for n, t in targets.items()})
        self.table.reset(self.task)
        self._t = float(obs.t)
        return self._view(obs)

    def step(self, action: Action) -> tuple[Observation, StepInfo]:
        obs, info = self.twin.step(action)
        obs = self._view(obs)
        if self.table.events:
            info = StepInfo(success=info.success, terminated=info.terminated, events=list(info.events) + self.table.events)
            self.table.events = []
        return obs, info

    def randomization_sample(self) -> dict[str, float]:
        s = dict(self.twin.randomization_sample())
        s["camera.calibrated_pose"] = 1.0 if self.pose_source == "calibration" else 0.0
        s["camera.measures"] = float(self.table.n_measures)
        return s

    def close(self) -> None:
        self.table.close()
        self.frames.close()
        self.twin.close()


def make_env(task: TaskSpec, **kwargs) -> CameraTwinEnv:
    return CameraTwinEnv(task, **kwargs)
