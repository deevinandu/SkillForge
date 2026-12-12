import sys, json, numpy as np, cv2
from pathlib import Path
from skillforge.contracts import TaskSpec
from skillforge.perception import CameraFrame
from skillforge.real.core import draw_placement
from skillforge.real.dominoes import DominoEstimator
from skillforge.real.runner import lying_mismatch
d, seed = sys.argv[1], int(sys.argv[2])
z = np.load(f"{d}/frame.npz"); K = z["K"]; T = z["T_world_cam"]
task = TaskSpec.model_validate(json.loads(Path("tasks/franka_rebuild_fallen_dominoes_lab.json").read_text()))
_, P = draw_placement(task, seed)
f = CameraFrame(rgb=z["rgb"], depth=z["depth"], K=K, T_world_cam=T)
est = DominoEstimator(); est.reset(task); est.refs = {}
dets = [b for b in est.detect([f]) if b.n_points >= 300]
dep = z["depth"].astype(float); dep = dep/1000 if dep.max() > 100 else dep
v, u = np.nonzero(dep > 0); Z = dep[v, u]
X = (u-K[0, 2])*Z/K[0, 0]; Y = (v-K[1, 2])*Z/K[1, 1]
Pw = (T @ np.vstack([X, Y, Z, np.ones_like(Z)]))[:3].T
for n, t in P.items():
    xy = np.array([t.pos[0], min(t.pos[1], 0.120)])
    m = (np.hypot(Pw[:, 0]-xy[0], Pw[:, 1]-xy[1]) < 0.03) & (Pw[:, 2] > 0.005) & (Pw[:, 2] < 0.05)
    h = np.percentile(Pw[m, 2], 95)*1000 if m.sum() > 100 else float("nan")
    want = "narrow side (~26 mm)" if np.argmax(np.abs(np.array(t.quat))) and abs(np.asarray(t.quat)[0]) < 0.9 else ""
    b = min(dets, key=lambda b: np.linalg.norm(b.xy - xy)) if dets else None
    off = np.linalg.norm(b.xy - xy)*1000 if b is not None else float("nan")
    turn = lying_mismatch(t, b.quat) if b is not None else "not seen"
    print(f"{n.replace('domino_','D')}: {off:.0f} mm off, depth height {h:.1f} mm, check: {turn or 'OK'}")
