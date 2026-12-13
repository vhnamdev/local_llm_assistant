# NIMO navigation — port status

2026-12-06 KST. Owner requested USV multi-policy architecture for NIMO waypoint
following/collision avoidance/coordinator, excluding disturbance.

## Latest: exact MPC-trained checkpoint control removal evaluated

New matched1000 scenes, fixed weights: trained Coordinator seed42/5k alone
873 successes/125 collisions/2 timeouts; same policy+MPC1000/0/0; goal-only
MPC1000/0/0; recorded initial Coordinator alone939/58/3. Standalone fine-tuning
net-66 successes (-6.6pp), fixing25/regressing91 cases. Policy depends on MPC;
SAC currently has no direct MPC-command imitation target. This is an explicit
inference shift, not a weakened checkpoint guard. No causal attribution to
one training factor or claims about all MPC-assisted methods. No training,
checkpoint search, model/source changes or hardware execution. Hashes, seeds
and no-control/control step counts verified. See MPC_REMOVAL_REPORT.md and
runs/mpc_removal_v1/. Retain MPC for this trained execution contract.

## Historical: full sequential control campaign completed

All6 requested software/experiment steps run;36 snapshots/18 jobs,56 tests,
shared PID/MPC runtime+training seam and sealed1000-case evaluation. Same cases:
raw RL936/61/3, PID941/57/2, MPC transfer1000/0/0, MPC-trained1000/0/0,
goal-only MPC1000/0/0 successes/collisions/timeouts. This demonstrates control
contribution in an idealized static-circle simulator, not neural-only99% or
hardware readiness. OA recovery/whole command variants failed development
selection; preserve failed trials. Per-axis-v4 comparator954/31/15 on final
was not promoted after the test. Primary remains explicit MPC transfer by
predeclared tie behavior; trained-control bundle exported separately.

See CONTROL_CAMPAIGN_REPORT.md, CONTROL_PIPELINE.md and
runs/control_campaign_v4/{candidate_bundle,trained_control_bundle}.json.
No old model/bundle, SLM/Decision or Rust Skill was overwritten. Safety remains
motor-only. Physical motor/encoder calibration, Pi latency and real scenarios
remain unverified. The1000-scene cohort is now historical; use new final sets
for further improvements.

## Historical: OA and Coordinator improvement completed

v2 from-scratch anticipatory OA training failed (all0/128 dev successes) and
was stopped before final tests; artifacts retained. v3 warm-start retry selects
OA seed123/10k and Coordinator seed42/60k on development. Fresh256 paired cases:
old bundle234 successes/22 collisions/0 timeouts; new242/14/0 (94.53%). OA alone
improves230/26/0 to240/3/13. Fine-tuned authority removes24 transfer-only
timeouts but still collides14 times, versus3 for OA alone.12 Coordinator
collisions occur where OA alone succeeds; arbitration remains a safety concern.
49 tests pass; hashes/budgets/actual model controller parity checked. No neural
Safety or motor execution. See AVOIDANCE_AUTHORITY_REPORT.md and
runs/avoidance_authority_v3/candidate_bundle.json. Not99% or hardware-ready.

## Historical: matched-network, equal-update state ablation completed

Six trainings, seeds42/7/123 for full47 and masked30 information, each40,440
updates/40,503 steps, same initial weights per seed. Frozen PF/OA, reward and
motor-only Safety. Development selects full47 seed7/masked30 seed42 before
fresh final128 cases: full47=117 successes/9 collisions/2 timeouts, masked30
and historical Coordinator=109/17/2, OA=111/17/0. Gains vary across seeds;
selected candidate improves by8 successes (+6.25pp), still not99%/motor-ready.
41 tests pass. See STATE_ABLATION_REPORT.md and
runs/coordinator_state_ablation_v1/candidate_bundle.json. No old bundle or
checkpoint was replaced. Initial state-v2 result below is historical.

## Initial explicit Coordinator environment state v2


Coordinator input47 replaces30; shared train/controller builder adds17 causal
environment/braking cues while preserving PF9/OA24. Safety remains motor-only.
300 episodes seed42 with frozen motor_role_campaign_v1 experts completed;
32,542 updates. New paired seeds70001–70064: old30=59 successes/5 collisions,
new47=53/11, OA=55/9; no timeouts. Candidate underperforms, not recommended
for promotion or motors.31 navigation +10 brain/data tests pass. See
COORDINATOR_STATE.md and runs/coordinator_environment_v2/ for evidence.

## Historical Coordinator optimization (predictive Safety)

Three new300-episode seeds with frozen experts/reward/Safety completed.
Development successes baseline55/64, seed42=53, seed7=56, seed123=54; all0
collisions. Seed7 frozen before final128 cases: baseline106/128 (82.81%) vs
candidate111/128 (86.72%), fixed8/regressed3, no collisions in either arm,
timeouts22→17, Safety interventions5320→4063. No comparisons across different
cohort denominators as if the model had worsened from older29/32.

Checkpoint `runs/coordinator_improvement_v1/seed7/final.pt`; full plan/selection/
training/final artifacts in the same directory.33 tests pass. Architecture,
physics, source rewards and Safety were unchanged; extra training and seed
selection are additional compute. Still not99%, not motor-ready, and precise
Skill tolerances remain pending. Preserve all historical baselines.

## Latest: separate source-derived rewards implemented and retrained

Reward profile `usv_policy_v1` is now default: PF tracking/progress/bonuses,
OA proximity/heading/action/turn/progress/collision/success, Coordinator
tracking/distance/clearance/stall/reference/conflict/recovery/STOP terms with
source mode gates. Risk-OA stays off by source default. Full equations and
holonomic/clearance/unit adaptations are in REWARDS.md. No disturbance terms.
Legacy shared profile remains available for historical results; checkpoint
profile guards prevent old-expert/new-Coordinator training mixtures.

New150-episode stages all complete. Fresh shared seeds30001–30032 yield legacy
vs new successes: PF27→28, OA30→31, equal29→29, Coordinator29→29 out of32;
all0 collisions. New Coordinator3 timeouts. No model/weight tuning after test.
This cohort is different from the earlier27/32 report below. One training seed,
no physical validation.32 tests pass;270 archived transition parities and3,500
actual reward telemetry sums checked. `runs/policy_reward_campaign_v1/`
preserves plans, source hashes, checkpoints, all reward terms and comparison.

Migration complete; not a successful fix of all control limitations. In
particular coarse waypoint tolerance and motor/Skill adapter work remain pending.

## Latest training — control campaign v1

Owner confirmed pipeline user→SLM+Decision→Skill→RL+control→Safety→UGV motor.
Fresh150-episode PF/OA/Coordinator stages completed,53,310 environment steps
and53,121 gradient updates total. Frozen language models unchanged. PF clear-
route development12/12; fixed32-seed obstacle evaluation: PF21, OA26,
equal-fusion25, learned Coordinator27 successes; zero collisions in every arm,
5 Coordinator timeouts. All metrics include independent Safety in simulator.

Actual trained-controller1m rollout completed with .09297m endpoint error under
12cm tolerance. Verified limitation:10cm goals already complete at reset, so
precise movement/turn Skills and end-to-end motor execution are NOT validated.
No real motor commands sent. Trained models are no longer merely2-episode
smoke checkpoints, but still not deployable.25 tests pass. See TRAINING_REPORT.md
and `runs/control_campaign_v1/`; the older smoke evidence below is preserved.

| Requirement | Delivered | Evidence / limit |
|---|---|---|
| PF / OA / Coordinator SAC | Separate9→3,24→3,30→9 agents; sequential training | Actual forward/backward/replay/entropy/targets, three-stage smoke |
| No disturbance | No residual expert, gates, dynamics or runtime imports | Source uses only local navigation/numpy/torch/std library |
| Mecanum interface | vx/vy/wz body frame; circular footprint; bounded acceleration | Kinematic simulator only, real wheel dynamics uncalibrated |
| Waypoint following | Mandatory ordered targets, signed CTE and goal-relative inputs | Complete2-waypoint feedback unit test; not learned-policy quality |
| Collision avoidance | OA expert input + independent swept-circle guard | Static crossing/moving collision tests; no hardware guarantee |
| Runtime stop / freshness | Cancel/E-stop latch, expired sensor/inference/task timeout | Invalid input and cancellation-during-inference tests |
| Reproducible experiments | Fresh run-dir, final checkpoints, config/source/expert hashes, paired ablations | Smoke v2 paths below; no optimizer/replay resume |
| Original project preservation | Source repo and all USV weights untouched | source_manifest.json records commit/hashes and empty tracked diff |

Code: core.py, controller.py, environment.py, original Actor/Critic model.py,
SAC adaptation sac.py, train.py and evaluate.py. No Gym dependency added.

15 navigation unit/integration tests pass; 10 existing data/Decision Model
tests also pass in the combined25-test run. One cancellation bug was reproduced
then fixed; a default scenario generator could place mandatory waypoints inside
obstacle envelopes and was fixed with a50-seed regression check. Preserve
port_smoke_v1 as preliminary evidence; v2 uses the corrected generator and
current config including30s route timeout.

Final-source smoke: `runs/port_smoke_v2/`. Each PF/OA/Coordinator trained2
episodes x64 steps with batch16/warmup16, producing113 gradient updates/stage.
Frozen PF/OA hashes remained unchanged during Coordinator training. Loaded all
three checkpoints into NavigationController; finite bounded command returned.
Actor parameter counts PF5,190 / OA6,150 / Coordinator7,314 =18,654, separate
from language/Decision budget. Critics and training storage are additional.

Paired smoke evaluation: seeds10001–10003, horizon300, same routes/obstacles
and Safety in all modes. PF-only, OA-only, equal fusion and learned coordinator
each produced0/3 success,0/3 collision,3/3 timeout. These short-trained weights
are not useful navigation policies yet. Zero collisions with full timeout is
not proof of robust avoidance. No final success/accuracy claim.

Not implemented/verified: ROS2 publisher/subscriber or Python↔Rust IPC,
hardware control, metric perception bridge, wheel calibration, map/localizer,
global path planner, physical E-stop/watchdog integration, full training and
independent navigation benchmark. Existing Rust modules are still owner-written
mock interfaces; no Rust sources were modified or compiled in this task.

Next: calibrate/check real mecanum/odometry/metric-obstacle contracts; train
PF and OA sufficiently on declared training scenarios; freeze experts, train
Coordinator and evaluate paired held-out scenarios with success/collision/
timeout/clearance/progress/CTE. Connect verified Rust/ROS2 adapter and independent
hardware stop only after simulation/control validation. Do not deploy smoke
checkpoints. Source repo disturbance remains intact; it was not ported to NIMO.
