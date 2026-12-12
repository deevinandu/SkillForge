import sys, json, numpy as np, cv2
from pathlib import Path
from skillforge.contracts import TaskSpec
from skillforge.real.core import draw_placement
d, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
z = np.load(f"{d}/frame.npz"); K = z["K"]; T = z["T_world_cam"]; img = cv2.cvtColor(z["rgb"][..., :3].copy(), cv2.COLOR_RGB2BGR)
task = TaskSpec.model_validate(json.loads(Path("tasks/franka_rebuild_fallen_dominoes_lab.json").read_text()))
_, P = draw_placement(task, seed)
size = {o.name: np.array(o.size) for o in task.scene.objects}
Tc = np.linalg.inv(T)
def proj(p):
    pc = Tc @ np.r_[p, 1]; return (K @ pc[:3])[:2] / pc[2]
def R(q):
    w, x, y, z_ = q
    return np.array([[1-2*(y*y+z_*z_), 2*(x*y-w*z_), 2*(x*z_+w*y)], [2*(x*y+w*z_), 1-2*(x*x+z_*z_), 2*(y*z_-w*x)], [2*(x*z_-w*y), 2*(y*z_+w*x), 1-2*(x*x+y*y)]])
for n, t in P.items():
    h = size[n]; Rm = R(t.quat); c = np.array(t.pos)
    pts = [proj(c + Rm @ (h * np.array(s))) for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
    hull = cv2.convexHull(np.array(pts, np.float32)).astype(np.int32)
    cv2.polylines(img, [hull], True, (0, 255, 0), 2)
    lab = n.replace("domino_", "D") + (" FLAT" if abs(Rm[2, 0]) > 0.9 else " SIDE")
    u, v = proj(c + np.array([0, 0, 0.03])).astype(int)
    cv2.putText(img, lab, (u - 30, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, lab, (u - 30, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv2.imwrite(out, img)
