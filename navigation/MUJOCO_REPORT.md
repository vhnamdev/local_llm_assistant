# MuJoCo 3D mobile manipulator demo

For the subsequent multi-waypoint/obstacle scene and live command terminal, see
[MUJOCO_CONSOLE.md](MUJOCO_CONSOLE.md). The one-shot demo evidence below remains
separate from the interactive route demonstration.

2026-12-06. Owner chose MuJoCo instead of Gazebo/PyBullet and requested a robot
arm. Implemented a live physics/controller loop and a six-servo concept arm.
This follows the initial Matplotlib2D replay; it is not a conversion of old
2D success rates into3D results. No training or physical motor execution.

## Run and view

From the repository root, in the existing Python environment:

```bash
python -m pip install -r navigation/requirements-simulation.txt
cargo build --locked --manifest-path skills/Cargo.toml --bin nimo_skill_bridge
PYTHONPATH=brain python -m navigation.mujoco_sim --hybrid --gui \
  --report-dir navigation/runs/my_mujoco_demo
```

Choose a fresh report directory. The default English command is
`Go forward 100 cm.` and the scene contains a static cylinder at(.5,0), radius.1m.
`--text` changes the command; omit `--hybrid` for constrained SLM alone.
The interactive viewer runs the episode in real time, then keeps the final
scene open for camera inspection until closed. It does not automatically replay
or clear E-stop. Run again with a new report directory to repeat the physics.

For a standalone GIF and final PNG, without the interactive viewer:

```bash
PYTHONPATH=brain python -m navigation.mujoco_sim --hybrid --gif \
  --report-dir navigation/runs/my_mujoco_recording
```

The current output is at `runs/mujoco_demo_v1/arm_final/simulation.gif` and
`final.png`. `arm_interactive/` records the run opened on the desktop. GUI and
offscreen rendering need working OpenGL/display support; tested here on Linux
with DISPLAY=:0. MuJoCo3.17.0 is pinned in the optional simulation requirements.
The 2D replay remains available via `python -m navigation.visualize`; the3D
runner does not replay a precomputed planar path.

## Actual model and control

`scenes/nimo_planar.xml` defines a3D scene with two planar slide joints and one
yaw hinge for the base. MuJoCo integrates mass, inertia, actuator forces and
obstacle contact at2ms; the existing controller updates at100ms. Metric state
comes from MuJoCo joint positions/velocities, transformed into the policy's body
frame. Obstacles are ground-truth static circles matching the3D cylinders.
This is not a LiDAR/perception simulation or sensor-noise validation.

```text
English command → frozen SLM [optional Decision guidance]
  → strict validation → real Rust Skills/Tools → metric task
  → PF/OA/Coordinator → MPC → final pose control → motor-only Safety
  → body-to-world velocity reference → MuJoCo velocity servo actuators
  → forces / contact dynamics → MuJoCo state feedback
```

No per-step position teleportation or precomputed trajectory drives the base.
The existing frozen bundle is loaded under an explicitly recorded physics
transfer. It was trained in the previous simulator, not MuJoCo.

The arm has five positioning joints (base yaw, shoulder, elbow, wrist pitch,
wrist roll) and one simplified translating gripper DOF, representing a gripper
servo/linkage. Position actuators hold all six at their zero pose. Joint ranges,
mass/inertia and effort bounds exist; dimensions, gains, masses and servo limits
are provisional concept values, not measured MG996R/real-arm specifications.
Wheels are visual proxies. The base is constrained to a level plane; it has no
roll/pitch, suspension, wheel-ground drive or individual Mecanum roller physics.
Arm collision is disabled and there is no self-collision, IK, grasp execution
or SLM-to-arm skill connection. Arm availability remains false for task planning
until executable manipulation capability is integrated. A visible arm is not
evidence of a working pick/fetch task or whole-robot safety supervisor.

The nominal base mass is5kg; the concept arm adds.61kg. After an initial failed
arm run, the arm base was centred and base servo gains/effort bounds were scaled
from MuJoCo's nominal generalized inertia. Linear servo time constants remain
50ms and angular20ms; force bounds use nominal inertia times configured per-axis
acceleration. These are simulation actuator settings, not physical wheel PID
calibration or guarantees for arbitrary configurations/coupled loads.

## Measured outcomes and retained failures

| New MuJoCo configuration, same central obstacle | Outcome | Simulated time | Collision |
| --- | --- | --- | --- |
| Base without arm, first physics run | Complete | 9.6s | No |
| Added offset arm, old base servo settings | Timeout | 30s | No |
| Arm centred, old servo settings | Timeout | 30s | No |
| Centred arm + inertia-scaled base servo | Complete | 9.6s | No |

Failed runs stalled near the obstacle rather than reaching the waypoint. Their
traces are retained in `arm_demo/` and `arm_centered/`. The corrected run reaches
approximately(0.9971,-0.0082)m, uses74 policy ticks over96 control ticks, has
minimum footprint clearance0.0830m and near-zero final base velocity. The arm
stays close to its commanded zero pose. `arm_mass_servo/`, `arm_final/` and
`arm_interactive/` record the corrected configuration. This is one demonstrated
scenario, not a held-out comparison proving a particular fix generalizes or
establishing99–100% reliability. No neural weights were changed or retrained.

Each run retains scene XML, source/model identities, actual servo contract,
result and trace with applied reference, actuator forces and contact flags.
The runtime-derived servo settings are in `manifest.json`; the generated XML
records scene geometry/default actuators. Reproduction uses the Python runner,
not just opening that XML in a standalone viewer.

Fresh checks:63 navigation tests +24 inference/Decision/data tests =87 passed.
The six new MuJoCo checks exercise servo lag rather than teleportation, body
frame conversion, braking, deliberate obstacle contact, invalid scene rejection,
arm actuation/joint bounds and Rust-task completion/timeout in physics. The last
test uses a deterministic language double; the demo itself uses the actual
frozen SLM, Decision and Rust executable. Two added tests also cover2D replay.

```bash
PYTHONPATH=brain MPLBACKEND=Agg python -m unittest discover -s navigation -t .
PYTHONPATH=brain python -m unittest inference.test_navigation inference.test_rust_skills \
  decision.test_nimo_v5 decision.test_nimo_v5_step3 data.test_nimo_v5_development
```

Next: measured mechanical/servo parameters, arm collision and joint supervisor,
IK/trajectory/verified grasp skills, sensor modelling, larger MuJoCo development
and independent evaluation cohorts, then calibrated physical transfer. Historical
2D1000-case navigation and42-case language integration results remain separate.

API references: [MuJoCo Python viewer/rendering](https://mujoco.readthedocs.io/en/stable/python.html)
and [MJCF actuator reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html).
