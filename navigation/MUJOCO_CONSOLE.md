# MuJoCo3D + command terminal

Optional Ear/Mouth audio (2026-12-07): add `--audio` to use native whisper.cpp
input and nonverbal WAV output. Enter `/listen 4`, `/hear FILE.wav` or
`/emotion happy`. Capture is explicit; no always-listening service or spoken/TTS
output. ASR text goes through SLM/Rust with fresh observations. STOP cancels
recognition and cannot be undone by an old transcript. See
[Ear/Mouth report](../EAR_MOUTH_REPORT.md) for setup, evidence and current limits.

The current interactive app shows9 waypoints and10 static obstacles, the robot
with held concept arm, waypoint labels, the planned route, a robot-to-current-goal
line, and the travelled path. The physics loop runs independently of stdin and
SLM/Rust request processing. The terminal prints the generated action, Rust
request, normalized PF/OA proposals, Coordinator weights, MPC candidate/status,
motor reference and measured pose. Precision-control phases show no PF/OA/MPC
output because those ticks use the final pose controller.

From repository root:

```bash
cargo build --locked --manifest-path skills/Cargo.toml --bin nimo_skill_bridge
PYTHONPATH=brain python -m navigation.mujoco_console \
  --report-dir navigation/runs/my_interactive_session
```

Use a fresh directory. Leave this terminal open and enter commands there; the
MuJoCo window renders the physics and lets you inspect the camera. No task starts
automatically unless `--autoroute` is explicitly supplied. A desktop terminal
and viewer were opened together for this session. The Python loop owns stepping;
use terminal controls rather than the viewer's generic Reset/Run controls.

| Terminal input | Behavior |
| --- | --- |
| `/route` | Run all9 configured world-coordinate waypoints in order |
| `/wp 3` | Navigate to waypoint3 from the current pose |
| `Go forward 50 cm.` | Actual SLM generation → Rust move skill → controller |
| `Turn left 90 degrees.` | Actual SLM generation → Rust turn skill → pose control |
| `/stop` or `Stop!` | Latch independent E-stop; cancel route and old requests |
| `/clear` | Explicitly clear E-stop; no automatic restart |
| `/reset` | Cancel, explicitly clear E-stop and reset simulation pose/arm |
| `/status` | Print current pose, task, selected waypoint and stop state |
| `/help` | Show commands |
| `/quit` | Stop, simulate braking and close the app |

Orange is robot → active target, blue connects waypoints, teal is the travelled
path. Some points share coordinates because the route returns over them; their
labels can overlap. World geometry and route are defined in `mujoco_console.py`.
Obstacle contact latches E-stop. A failed/timed-out waypoint stops the sequence;
it is never skipped and counted as reached. STOP works during a pending language
or Rust request. Other commands are refused while one request is pending.

`/route` and `/wp` are explicit operator controls, not inferred SLM intents.
They use a separate `operator_goal` IPC envelope → Rust `navigate_to` skill →
metric waypoint Tool → `MotionTasks.navigate_to` → the same RL/MPC controller.
Finite XY coordinates are bounded to the5m demo map and endpoint clearance is
checked. The trained SLM schema/checkpoints remain unchanged; these additions
do not claim learned Vietnamese routing or arbitrary-language navigation.
Arm availability remains false; the visible arm holds its pose without IK/grasp.

Literal forward displacement targets the endpoint along the current heading,
not a guaranteed clear point. From the initial pose, `go forward 50 cm` ends at
the central cylinder: the actual live session correctly decoded it but rejected
the blocked endpoint after Rust dispatch. `/route` instead follows the explicitly
configured path around the cluster.

## Evidence

First dense6-waypoint scene timed out on the first target without collision;
the trace is retained in `runs/mujoco_console_v1/route_first/`. It is not relabelled
as successful avoidance. A separate operator-designed outer route has9 waypoints
and10 obstacles. `route_outer/`, `route_verified/`, and `route_final/` each completed
1–9 in approximately69 simulated seconds with no collision. Minimum footprint
clearance in `route_final/` is0.18145m; final pose is approximately
(-0.00135,-0.00912)m. These are demonstrated development scenarios, not independent
99% validation or evidence that the earlier blocked scene was solved.

`interactive_session/` retains the actual user's commands/results and live trace.
`route_overview.png` illustrates an actual recorded route state; it is a static
render, not another physics evaluation. Each app run writes its source/model
manifest, scene, events, per-tick trace, and a summary when closed. Session-end
E-stop is an intentional shutdown action; waypoint success is recorded separately
in `WAYPOINT_END` and `completed_waypoints`.

Fresh verification:64 navigation +26 inference/Decision/data =90 Python tests;
5 Rust Skills +2 Tools =7 Rust tests; all pass. Clippy all-targets with warnings
denied passes. Added tests cover the separate Rust operator contract, invalid
waypoints, stale input, E-stop blocking, absence of SLM calls on operator routes,
and visible waypoint/path annotations. Existing schema-parity tests still pass.

```bash
PYTHONPATH=brain MPLBACKEND=Agg python -m unittest discover -s navigation -t .
PYTHONPATH=brain python -m unittest inference.test_navigation inference.test_rust_skills \
  decision.test_nimo_v5 decision.test_nimo_v5_step3 data.test_nimo_v5_development
cargo test --locked --manifest-path skills/Cargo.toml
cargo test --locked --manifest-path tools/Cargo.toml
cargo clippy --locked --manifest-path skills/Cargo.toml --all-targets -- -D warnings
PYTHONPATH=brain python -m navigation.mujoco_console --headless --autoroute \
  --report-dir navigation/runs/my_route_check
```

All [MuJoCo model limitations](MUJOCO_REPORT.md) still apply: constrained planar
base, visual wheels, provisional arm/servo parameters, disabled arm collision,
ground-truth sensing and no physical motor transport. No model training occurred.
