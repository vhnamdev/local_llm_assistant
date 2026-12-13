# SLM → Rust Skills/Tools → RL + MPC

2026-12-06. Implemented the requested Rust handoff. Neural models and navigation
weights remain frozen; no training, physical actuation or network publishing.
This supersedes the earlier Python-only handoff for normal language requests.

## Actual pipeline

```text
User text
  → frozen SLM [optional frozen Decision category guidance]
  → Python schema / capability / observation validation
  → local nimo_skill_bridge executable
  → Rust dispatcher → navigation skill → metric navigation Tool
  → Python MotionTasks / feedback → PF/OA/Coordinator → MPC
  → final pose control → motor-only Safety → simulation
```

For example, Rust converts `move(backward,50cm)` to
`{"kind":"move","distance_m":-0.5}` and `turn(right,180degrees)` to
`{"kind":"turn","angle_rad":-pi}`. These are controller requests, not direct
motor velocities or claims of completed tasks. Coarse RL/MPC, heading hold,
final pose control, motor dynamics and physical stopping semantics are unchanged.
Pure turns and short10cm moves still use classical pose control without RL.

Rust source: `skills/src/dispatch.rs`, `skills/src/navigation.rs`,
`skills/src/bin/nimo_skill_bridge.rs`, `tools/src/motion/navigation.rs`.
Python IPC: `brain/inference/rust_skills.py`; default `LanguageNavigation`
requires Rust dispatch for every generated structured action. It no longer
converts distance/angle directly in Python or falls back to that path on Rust
failure. The explicit API collaborator injection is used for fault/concurrency
tests, not an automatic production fallback.

Rust validates action fields, exact enumerated arguments, types and arm
capability. `skills/action_schema.json` mirrors the existing V2–V5 schema; an
automated parity check detects registry drift. `serde_json` provides JSON parsing;
Cargo lockfiles retain resolved dependencies. Motion skills delegate to new
metric tools instead of the existing open-loop speed/duration mocks. Existing
greet/express/find_object/status implementations remain; their live inputs and
complete semantic mapping are not added by this motion integration. For example,
SLM `gentle` is not silently relabelled as a different existing Rust emotion.
Unconnected generated skills return `skill_not_connected`; arm/vision success
is never fabricated from absent sensors.

The baseline Rust crate failed to compile: motion module filename `mode.rs`
was not wired, `move_backward` had `debug`/`boo` typos, a missing semicolon,
malformed result construction and missing result field, and `rotate` declared
`durationL` instead of `duration`. Minimal repairs let the existing crate compile;
no unrelated open-loop mock/frame semantics were changed. Compiling these mocks
does not validate their motor behavior.

## Failure and stop contract

The local executable receives one JSON request via stdin, responds with one
JSON object on stdout, and never writes motors. Input is limited to16KiB. Python
uses an argument list, no shell, and a100ms process timeout. Missing/crashed/hung
Rust or malformed output fails closed: the previous task was already cancelled
and no new task starts. Freshness250ms covers language plus Rust execution.
Control ticks must continue separately from blocking submission in a future
runtime. Repeated process startup is a simple prototype choice; measure Pi load
before considering persistent IPC.

Exact STOP interrupts immediately latch the independent stop path without
waiting for SLM or Rust. Model-generated stop/stay pass through Rust skills.
Concurrent old inference/dispatch cannot resume motion after cancellation or
STOP. Clearing E-stop is explicit. Motor-limited braking is simulated; this is
not a physical hardwired emergency-stop validation.

## Fresh evidence

The identical42 cases from the preceding Python-only integration plan were
frozen before running real Rust dispatch in both language configurations.
Expected labels were never passed to inference. Every neural-path submission
records `execution.backend=rust_skills`, including refused/unconnected/blocked
requests; the one exact STOP records `independent_stop`.

| Language configuration, actual Rust dispatch | Checks | Exact model output | Motion completion | Collision |
| --- | --- | --- | --- | --- |
| Constrained SLM | 42/42 | 41/41 | 26/26 | 0 |
| SLM + frozen Decision guidance | 42/42 | 41/41 | 26/26 | 0 |

This authored known-schema regression may overlap training phrases. Correct
refusals count as checks, not successful physical tasks. It is not independent
99–100% language accuracy and does not complete V5 human/ASR evaluation.

Artifacts: `runs/slm_rust_navigation_v1/integration_regression/` contains the
prior-plan hash, Rust binary/schema/source/lockfile hashes, Python source snapshot,
per-case traces and results. `cli_forward/` and `cli_hybrid_turn/` demonstrate the
actual CLI. `stop_sequence/` starts motion via SLM+Rust, interrupts the moving
simulation, brakes and confirms E-stop latch/subsequent-motion rejection.

Validation:79 Python tests (55 navigation +24 inference/Decision/data),6 Rust
tests (4 Skills +2 Tools), and Skills/all-targets Clippy with warnings denied.
New checks exercise real executable dispatch, strict types/capabilities,
registry parity, missing/broken executable, process timeout, freshness including
Rust latency and STOP racing with Rust dispatch. Frozen language/policy hashes
and integration source identities are checked again after evaluation.

```bash
cargo build --locked --manifest-path skills/Cargo.toml --bin nimo_skill_bridge
cargo test --locked --manifest-path skills/Cargo.toml
cargo test --locked --manifest-path tools/Cargo.toml
cargo clippy --locked --manifest-path skills/Cargo.toml --all-targets -- -D warnings
python -m unittest discover -s navigation -t .
PYTHONPATH=brain python -m unittest inference.test_navigation inference.test_rust_skills \
  decision.test_nimo_v5 decision.test_nimo_v5_step3 data.test_nimo_v5_development
PYTHONPATH=brain python -m inference.run_navigation --text 'Go forward 50 cm.' \
  --report-dir navigation/runs/my_rust_demo
```

Rebuild after changing Rust/schema sources; runtime does not compile on demand.
The Rust executable currently validates/dispatches and returns metric requests;
Python retains the controller/task-feedback lifecycle. A complete persistent
Rust task engine, ROS2/STM32 drivers, real sensor/motor calibration, Pi latency,
vision/arm execution and physical robot tests remain pending. Safety remains
deterministic motor-only, and the learned Decision four-way router is not added.
