# Frozen language → navigation reference integration

Run from the repository root:

```bash
cargo build --locked --manifest-path skills/Cargo.toml --bin nimo_skill_bridge
PYTHONPATH=brain python -m inference.run_navigation \
  --text 'Go forward 50 cm.' \
  --report-dir navigation/runs/my_forward_demo
```

Choose a new report directory on every run. `--hybrid` adds the existing frozen
Decision category guidance. It is not a newly trained four-way router. Reports
contain model/bundle identities, source hashes, generated action and trajectory.
This CLI only runs simulation; it has no actuator transport.
For live3D physics with the same Rust handoff and a concept arm, see
[MuJoCo run instructions](../../navigation/MUJOCO_REPORT.md).
Rebuild the Rust executable after Rust source/schema changes. Runtime never
silently substitutes Python dispatch for a missing or broken Rust executable.

`LanguagePlanner` loads the frozen V5 plan and generates `{skill, args}` with the
existing autoregressive SLM and constrained grammar. `LanguageNavigation`
validates the schema, capability and fresh metric observation, then calls the
local `nimo_skill_bridge` executable. Rust validates against the frozen action
registry and calls navigation skills -> metric tools. Their numerical requests
go to Python `MotionTasks` for RL/MPC and feedback. The executable does not
report successful movement merely because a request was accepted. It accepts
stop/stay and rejects `no_action`. With optional `WavMouth`, greet/express now
resolve through Rust to nonverbal WAV output. Without audio configured they
remain unconnected; other unsupported sensor/arm skills also return
`skill_not_connected`. No spoken/TTS response is produced. See
[Ear/Mouth report](../../EAR_MOUTH_REPORT.md) for file/microphone input and audio.

```text
Text → frozen SLM [optional frozen Decision guidance]
     → schema / capability / freshness validation
     → Rust Skills → Rust Tools: metric displacement or signed rotation
     → Python numerical task / feedback
     → coarse PF/OA → Coordinator → MPC
     → final pose control
     → motor-only Safety → simulated motor dynamics / feedback
```

Move means signed displacement along the initial body heading, transformed to
world coordinates. The initial heading is retained as a control target before
MPC; detours may make the travelled path longer than the requested displacement.
Coarse navigation uses the existing 12cm waypoint radius. Final control requires
position within 1cm, heading within 1 degree and low measured velocity for three
ticks. Short 10cm moves and pure turns use pose control directly; they do not
exercise RL. Turns integrate signed unwrapped yaw, including left/right180°.
These tolerances are simulation settings, not physical calibration results.

The final pose controller forecasts obstacle clearance before motor Safety.
Mobile obstacle decisions remain in navigation/control. Safety is not learned
and does not arbitrate obstacles. The default bundle retains frozen policies
with explicitly recorded MPC transfer; no model training occurs here.

Exact `stop`, `halt`, `emergency stop` commands (case insensitive, optional final
`.`/`!`) bypass inference and Rust IPC and latch E-stop. A new request cancels the previous
task before inference. Generation tickets prevent older inference from
restarting motion after interruption. Clearing E-stop requires an explicit API
call. Rust subprocess execution is bounded to100ms; missing executable, timeout,
crash or invalid response reject motion. Feedback must be refreshed within250ms,
including language and Rust time; expired snapshots reject motion. In a future runtime, call control
ticks independently of blocking `submit` so braking continues during inference.
Zero stop reference still requires physical braking under acceleration limits.

`simulate` reports completion of the **generated action**. Correctness against
the user's intent requires separately specified expected labels. Structural
validation cannot detect every semantically wrong but valid generated command.
Current language coverage is the existing English closed schema; Vietnamese,
phone/bottle fetch, vision, tracking, arm, ROS2 and hardware execution are pending.

See [Rust integration results](../../navigation/RUST_SKILLS_INTEGRATION_REPORT.md)
and the [earlier Python-only stage](../../navigation/SLM_INTEGRATION_REPORT.md). This suite
does not complete the independent human/ASR V5 evaluation or validate Pi latency.
