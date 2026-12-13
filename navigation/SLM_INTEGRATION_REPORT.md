# SLM + RL + MPC reference integration

Historical Python-only stage. Default dispatch subsequently moved through actual
Rust Skills/Tools; see [current Rust report](RUST_SKILLS_INTEGRATION_REPORT.md).
The earlier results/source snapshots below remain unchanged historical evidence.

2026-12-06. Implemented and evaluated in local simulation. No training, physical
motor execution, Rust Skills changes, ROS2 publishing or deployment.

The frozen custom SLM now generates structured move/turn/stop/stay requests for
the existing numerical navigation stack. Optional frozen Decision guidance uses
the V5 category prior; a full Direct Tool/SLM/Skill/Reject router remains pending.
SLM and Decision remain4,881,920 and77,736 parameters respectively. Navigation
policies remain separate, frozen specialized controllers.

## Execution contract

Text → SLM (+optional Decision) → schema/capability/freshness validation →
numerical motion task → PF/OA/Coordinator + MPC → pose completion control →
motor-only Safety → simulation with motor dynamics and feedback.

The primary accepted bundle remains
`runs/control_campaign_v4/candidate_bundle.json`: frozen PF/OA/Coordinator with
explicit MPC transfer. The MPC-trained alternative is not silently substituted.
Hashes and per-checkpoint execution contracts are checked when loading.

Move requests hold the initial heading and target a signed body-frame
displacement, converted to world coordinates. `heading_target` is an optional
navigation-controller argument; existing callers retain their previous behavior.
The task applies that yaw reference before MPC. Coarse navigation retains the
12cm waypoint radius. Final pose control uses1cm/1degree tolerance, low velocity
and three stable ticks. Pure turns and short10cm moves use classical pose control
without RL. Signed yaw accumulation handles180degree wrap. Endpoint checks and
final-control obstacle forecasting happen before Safety; Safety stays motor-only.

Exact stop interrupts bypass the model and latch E-stop; concurrency tickets
prevent old inference from resuming a cancelled task. New requests preempt old
motion before inference. Invalid/unavailable/unconnected requests cannot leave
the old task running. Observation expiry during inference prevents starting a
motion from stale state. Control ticks must run separately from blocking language
submission in a future real runtime. Simulated timeout cancellation includes a
bounded braking tail and remains a failure, even after the robot stops.

## Measured regression results

The same42 authored known-schema cases were frozen before both runs. Expected
labels are not fed to inference. This is integration regression; phrases may
overlap training. It is not an independent human/ASR language benchmark.

| Configuration | Integration checks | Exact neural outputs | Motion completion | Collisions |
| --- | --- | --- | --- | --- |
| Frozen SLM, constrained decoding | 42/42 | 41/41 | 26/26 | 0 |
| Same SLM + frozen Decision guidance | 42/42 | 41/41 | 26/26 | 0 |

One exact STOP case bypasses inference and is excluded from neural accuracy.
The26 motion cases cover forward/backward10–100cm, left/right15–180degrees,
rotated initial frames, two central-obstacle detours and paraphrases. Remaining
cases check braking, holding, unavailable/ambiguous/unsafe/non-command outputs,
unconnected skills and a blocked endpoint. Rejecting an unconnected skill is a
successful integration check, not successful execution of that skill.

First run:41/42 checks and25/26 motion cases in both configurations, no collision.
Backward1m around a central obstacle timed out because unconstrained RL yaw
produced alternating advice and MPC made little progress. Retaining the move
heading before MPC fixed this regression without changing weights or test cases.
Both attempts and source snapshots are preserved:

- Initial failure: `runs/slm_navigation_v1/integration_regression/`.
- Corrected same-case run: `runs/slm_navigation_v1/integration_regression_v2/`.
  `plan.json` links the previous plan hash; `summary.json`, per-mode records and
  traces retain the measurements. Rerunning requires a fresh output directory.
- Final CLI runs: `cli_final_forward/`, `cli_final_hybrid_turn/` under
  `runs/slm_navigation_v1/`.
- `stop_sequence/`: actual model starts motion, direct STOP interrupts a moving
  robot, motor dynamics brake, E-stop stays latched and subsequent motion is
  refused until explicit clear.

## Validation and limits

73 tests passed:55 navigation tests and18 language/Decision/data tests. Tests
cover strict schema and capability boundaries, interruption during inference,
stale observations, task precision, signed turns, timeout braking, the backward
obstacle regression, swept collision and parity with the previous environment's
state/observation/reward integration, including retained array aliases.

```bash
python -m unittest discover -s navigation -t .
PYTHONPATH=brain python -m unittest inference.test_navigation \
  decision.test_nimo_v5 decision.test_nimo_v5_step3 data.test_nimo_v5_development
```

Shared physics was extracted into `advance_kinematics`; callers supply an already
limited velocity, preserving previous environment semantics. Historical source
snapshots and experiment results remain historical: the integration changes
controller/core/environment source, so old source hashes are not presented as
hashes of the current code. Frozen model/bundle identities remain unchanged.

This establishes a working Python simulation handoff, not a complete Rust skill
engine or whole-robot reliability score. Real LiDAR/odometry, wheel control and
calibration, Pi performance, ROS2/STM32 transport, perception and manipulation
remain untested here. A valid but misunderstood language request can still
produce the wrong numerical task. Independent V5 human/ASR evaluation remains
pending. Historical1000-case navigation scores do not establish99% language or
physical-robot reliability. MPC's benefit over a classical-only controller is
not established by this integration suite.
