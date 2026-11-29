# SkillForge skill library

Library hash `e3b0c44298fc` (promoted entries only). Built on ASPIRE's skill library (docs/LESSONS.md); generated from the lesson store, do not edit by hand.

| File | Covers |
|---|---|
| [grasp.md](grasp.md) | Choosing and closing a grasp: approach, finger axis, grip force, checking the hold. |
| [transport.md](transport.md) | Moving a held object: speed and acceleration, carry height, clearance from neighbours. |
| [place.md](place.md) | Putting an object down exactly: alignment, descent, release, settling. |
| [recover.md](recover.md) | Noticing that something went wrong and getting back: re-grasp, stand up, rebuild. |
| [perception.md](perception.md) | Seeing the scene: which object is which, where it is, when an estimate is stale or blocked. |
| [control.md](control.md) | Arm and controller behaviour: IK reach, tracking lag, timeouts, step budgets. |
| [other.md](other.md) | Anything that does not fit above. |

## Entries

| Entry | Topic | Status | Scope | From | Transfer (useful / bad elsewhere) |
|---|---|---|---|---|---|
| `L001-gentle-speed-ramp-when-carrying-an-uprig` Gentle speed ramp when carrying an upright cylinder | transport | proposed | - | franka_panda/franka_stack_cylinder_pyramid | 0 / 0 |
| `L002-carry-tall-objects-high-enough-to-clear-` Carry tall objects high enough to clear standing neighbours | transport | proposed | - | franka_panda/franka_stack_cylinder_pyramid | 0 / 0 |
| `L003-stand-a-lying-cylinder-up-with-a-low-fee` Stand a lying cylinder up with a low, feedback-loosened gravity swing | recover | proposed | - | franka_panda/franka_stack_cylinder_pyramid_knocked | 0 / 0 |
| `L004-check-the-open-hand-fits-before-picking-` Check the open hand fits before picking a lying cylinder | grasp | proposed | - | franka_panda/franka_stack_cylinder_pyramid_knocked | 0 / 0 |
| `L005-re-place-a-cylinder-just-outside-its-spo` Re-place a cylinder just outside its spot before building on it | place | proposed | - | franka_panda/franka_stack_cylinder_pyramid_knocked | 0 / 0 |
| `L006-ramp-a-loaded-motion-on-an-advancing-ref` Ramp a loaded motion on an advancing reference, not ahead of the measured hand | control | proposed | - | franka_panda/franka_stack_cylinder_pyramid_knocked | 0 / 0 |

## How an entry gets here

Nothing is written here by the agent that discovered it. An entry arrives only by this route, and
every step is on disk:

    worker proposes  ->  verifier reproduces the fix  ->  coordinator promotes
    (skill_report.json)  from the proposal ALONE          (lesson JSON -> these files)
                         (verification_report.json)

The verifier gets the library and the proposal, and is denied the proposer's program, findings and
attempts. An entry here means: written down, on its own, this was enough for an agent that had never
seen the solution. It does NOT mean the entry generalizes: that evidence is the **Transfer** line,
filled in as later tasks grade the entry `useful` (or not) in their own reports.
