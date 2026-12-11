#!/usr/bin/env bash
# Move the arm to frankapy's home and open the gripper, then check it actually got there.
#   home joints: [0, -pi/4, 0, -3pi/4, 0, pi/2, pi/4]   (the lab handout's home, used before power-down)
#
#   ./reset.sh            home + open gripper
#   ./reset.sh --close    home + close gripper
#
# Needs: control stack running (./run.sh stack), robot BLUE, someone at the e-stop.
# Whatever the gripper holds is released: hold it first.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
FRANKAPY=$HOME/Documents/frankapy

# Only one frankapy program may run at a time (fixed node name /franka_arm_client).
if pgrep -f frankapy_bridge_server.py >/dev/null; then
    echo "The frankapy bridge is running; a second frankapy program would kill its ROS link." >&2
    echo "Stop ./run.sh real (Ctrl-C) first, then rerun ./reset.sh." >&2
    exit 1
fi

set +u
# shellcheck disable=SC1091
source "$FRANKAPY/catkin_ws/devel/setup.bash"
set -u
export PYTHONPATH=$FRANKAPY:${PYTHONPATH:-}

args=()
[[ ${1:-} == --close ]] && args+=(-c)

echo "Homing the arm (frankapy reset_arm.py) ..."
/usr/bin/python3 "$FRANKAPY/scripts/reset_arm.py" "${args[@]}"

# frankapy can report a move finished before it is; wait for the joints themselves.
/usr/bin/python3 - <<'EOF'
import math, sys, time
import rospy
from franka_interface_msgs.msg import RobotState

HOME = [0, -math.pi/4, 0, -3*math.pi/4, 0, math.pi/2, math.pi/4]
rospy.init_node("reset_check", anonymous=True)
deadline = time.time() + 15
while True:
    q = rospy.wait_for_message("/robot_state_publisher_node_1/robot_state", RobotState, timeout=5).q
    err = max(abs(a - b) for a, b in zip(q, HOME))
    if err < 0.01 or time.time() > deadline:
        break
    time.sleep(0.2)
if err < 0.01:
    print(f"arm at frankapy home (max joint error {err:.4f} rad)")
else:
    print(f"arm NOT at home: max joint error {err:.3f} rad (wall, reflex or e-stop?)", file=sys.stderr)
    print("joints:", [round(x, 3) for x in q], file=sys.stderr)
    sys.exit(1)
EOF

# Home the gripper once the arm is home, clear of the table: homing closes the fingers fully, and
# with an object between them (2026-12-10: a can the skill had just set down) it calibrates wrong.
# A hard knock on the fingers (a table or rim force stop) can throw off
# its width calibration: on 2026-12-10 it then read 49 mm fully open and ~0 mm on a loose grip,
# twice. Homing closes the fingers fully and reopens them: keep the space between them empty.
if [[ ${1:-} != --close ]]; then  # homing ends with the fingers open
echo "Homing the gripper (franka_gripper homing) ..."
/usr/bin/python3 - <<'EOF'
import sys
import actionlib, rospy
from franka_gripper.msg import HomingAction, HomingGoal
rospy.init_node("reset_gripper_homing", anonymous=True)
from franka_gripper.msg import MoveAction, MoveGoal
# open first: a skill that ended holding an object (2026-12-10, can trial 3) made homing fail
m = actionlib.SimpleActionClient("/franka_gripper_1/move", MoveAction)
if m.wait_for_server(rospy.Duration(10)):
    m.send_goal(MoveGoal(width=0.08, speed=0.05))
    m.wait_for_result(rospy.Duration(15))
c = actionlib.SimpleActionClient("/franka_gripper_1/homing", HomingAction)
if not c.wait_for_server(rospy.Duration(10)):
    sys.exit("gripper homing action not available: is the control stack running?")
c.send_goal(HomingGoal())
if not c.wait_for_result(rospy.Duration(40)) or not c.get_result().success:
    sys.exit(f"gripper homing failed: {c.get_result()}")
EOF
fi

# The opened gripper must read its full 80 mm; a short reading means the calibration is off.
if [[ ${1:-} != --close ]]; then
/usr/bin/python3 - <<'EOF'
import sys, time
import rospy
from sensor_msgs.msg import JointState
rospy.init_node("reset_gripper_check", anonymous=True)
deadline = time.time() + 10
while True:
    w = sum(rospy.wait_for_message("/franka_gripper_1/joint_states", JointState, timeout=5).position)
    if w >= 0.075 or time.time() > deadline:
        break
    time.sleep(0.2)
if w < 0.075:
    sys.exit(f"gripper reads {w*1000:.1f} mm open, expected ~80 mm: re-home it (fingers clear) before a trial")
print(f"gripper open {w*1000:.1f} mm")
EOF
fi
