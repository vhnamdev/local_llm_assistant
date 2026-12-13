# NIMO vehicle control — campaign v1

Historical **shared-reward** baseline. Policy-specific USV rewards were added
and retrained afterward; see REWARDS.md and `runs/policy_reward_campaign_v1/`.
The new paired cohort30001–30032 gives Coordinator29/32 for both profiles;
do not compare that directly to this document's earlier27/32 cohort as a gain.

2026-12-06 KST. Pipeline requested by owner:

**user → frozen SLM + Decision Model → Skill → RL + control → Safety → UGV motor**.

Only the RL/control portion was trained in this campaign. Rust Skill adapters,
ROS2/motor transport and real sensor calibration are not integrated here. There
is no end-to-end user-text-to-motor success claim. No disturbance policy.

## Frozen experiment and artifacts

`runs/control_campaign_v1/plan.json` was saved before training. Fresh PF, OA,
then Coordinator:150 episodes/stage, horizon300, batch64, warmup1000, seed42.
Coordinator uses inference-only frozen PF/OA; expert hashes checked unchanged.
Final checkpoints, not chosen using test results. Existing SLM and Decision
weights remain unchanged. NumPy/PyTorch CPU execution; no new dependencies.

| Branch | Environment steps | Gradient updates | Last30 training successes |
|---|---:|---:|---:|
| PF | 15,211 | 15,148 | 30/30 |
| OA | 19,069 | 19,006 | 26/30 |
| Coordinator | 19,030 | 18,967 | 25/30 |

Training successes are stochastic training outcomes, not test accuracy.
Clear-route PF development seeds15001–15012:12/12 completed.

## Paired fixed evaluation

Predeclared seeds20001–20032, horizon300. Same static-circle scenarios,
two mandatory waypoints, initial pose zero, same uncalibrated robot parameters
and Safety in every arm. This is one training seed and32 simple simulator
cases, not a physical/independent-scene generalization guarantee.

| Mode | Success | Collision | Timeout | Mean duration | Mean CTE RMSE |
|---|---:|---:|---:|---:|---:|
| PF only | 21/32 (65.63%) | 0/32 | 11/32 | 15.81s | .0302m |
| OA only | 26/32 (81.25%) | 0/32 | 6/32 | 12.95s | .0930m |
| Equal fusion | 25/32 (78.13%) | 0/32 | 7/32 | 13.61s | .0506m |
| Learned Coordinator | 27/32 (84.38%) | 0/32 | 5/32 | 12.19s | .0392m |

Coordinator minimum recorded footprint clearance .08076m. Safety was active;
collision0 alone does not establish learned avoidance. Timeouts at seeds20001,
20004,20010,20011,20024 had226/271/262/261/249 guard interventions. They
stagnated near an obstacle at .0897–.0949m minimum clearance. Do not weaken the
guard or tune against these fixed outcomes and still call them untouched tests.

All three learned checkpoints were also loaded into NavigationController.
One1m clear-route rollout completed within the configured12cm acceptance:
position error .09297m. This only checks actual learned-controller/Safety
integration in kinematics. It is not a precise1m motor-displacement result.

## Skill/pipeline limits that must not be hidden

Current waypoint radius is12cm. A10cm target is accepted at reset without
motion; `short_command_limit.json` records this mismatch. Therefore this
campaign **does not validate move10cm**, other exact-distance skills, heading-
preserving backward motion or turn-in-place. Before those Skills execute on
the vehicle, add explicit per-task positional/yaw tolerances, appropriate
training coverage and feedback control, and test against the reviewed Skill
meaning. Do not count coarse waypoint completion as exact command success.

The declared routes always start at the origin and mostly proceed in+x, with
one static obstacle. Dynamic/multiple-obstacle scenes, arbitrary starting yaw,
wheel slip, perception errors and real braking are not covered by this result.
The full requested pipeline needs its own command-to-task tests, calibrated
Rust/ROS2 adapter, external watchdog and physical stop path before deployment.

## Where to load the trained models

- PF: `runs/control_campaign_v1/pf/final.pt`
- OA: `runs/control_campaign_v1/oa/final.pt`
- Coordinator: `runs/control_campaign_v1/coordinator/final.pt`
- Component paths/hashes and pending motor backend: `pipeline_manifest.json`
  in the campaign directory. SLM+Decision remain frozen, experimental language
  errors such as praise→follow have not disappeared through RL training.
- Paired predictions/traces: campaign `evaluation/summary.json` and trace files.
- Source/config/expert hashes and full episode logs are preserved per stage.

25 unit/regression tests pass (15 navigation+10 existing language-data/Decision
tests). Policy quality remains below the proposed95% physical-task aspiration;
do not deploy these checkpoints to the UGV. Next work is precise Skill/control
semantics and expanded training-domain coverage, then independent simulation
and hardware validation. Campaign v1 remains preserved as evidence.
