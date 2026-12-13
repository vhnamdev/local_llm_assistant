# Sequential arbitration, recovery and control campaign

Completed2026-12-06. All requested software/experiment steps were executed.
On the same1000 new simulated scenarios, RL alone completes936 tasks (93.6%),
RL+PID941 (94.1%), and both RL+MPC transfer and MPC-trained RL1000 (100%),
without collisions/timeouts in the MPC arms. Goal-reference MPC without neural
policies also completes1000. The improvement is principally demonstrated for
the control layer in this benchmark, not a99% neural-policy result or proof
that RL is necessary for this simple task.

## Scope and locked protocol

Artifacts: runs/control_campaign_v4/. plan.json fixes development110001–110256
and final120001–121000 before training. final_addendum.json predeclares three
additional architecture/reward comparisons; additional_final_selection.json
chooses them from development before final_selection.json and any final test.
The primary choice never changes after final outcomes. Old256-case tests remain
historical and were not mined for training or reused as the final cohort.

Three training seeds42/7/123. Same47-input/9-output actor architecture for both
fusion rules, same initial actor/critic checkpoint for the factorial, actor
LR0.0001, alpha reset0.05, fresh optimizers/replay and exact update budgets.
Both torch and replay sampling RNGs are seeded. Training alternates3 nominal
resets with1 generated feasible encounter from separate seed ranges. This is
weights-only fine-tuning, not an optimizer/replay resume. PF and original new
OA remain immutable during the fusion/reward studies. Snapshots, logs, job
configs and source hashes are retained, including failed candidates.

Important limitation: the shared starting checkpoint was trained for per-axis
fusion. Switching to a discontinuous whole-command decoder is therefore a
fine-tuning/decoder-transition comparison, not proof that an optimally trained
categorical whole-policy coordinator is intrinsically worse. SAC here still
uses nine continuous scores and a critic; whole-command mode averages expert
scores and takes argmax. No categorical-SAC claim is made.

## Step-by-step outcomes

| Step | Work and evidence | Outcome |
| --- | --- | --- |
| 1. Freeze experts | PF/OA hashes fixed; new cohorts locked; incumbent development245 successes/11 collisions/0 timeouts | Confirmed |
| 2. Compare fusion | Axis/whole,3 seeds each,10k/20k snapshots, same initial weights and experts | Confirmed comparison; whole did not win development |
| 3. Applied-command recovery reward | New explicit motor_progress_recovery_v4, both fusion modes and matched budgets; actual motor-limited action/advice, progress and persistent-safe-stall shaping | Implemented/trained; no candidate selected over incumbent by predeclared guard |
| 4. OA timeout recovery | Three OA seeds,10k/30k snapshots; compare success and collision against fixed OA | Attempts completed; improvement failed selection, retain original OA |
| 5. PID/MPC control | Shared controller/environment execution; PID lagged-plant tests and transfer arm; MPC transfer plus3 trained seeds,5k/10k snapshots | Software/simulation confirmed; physical wheel control unverified |
| 6. Locked final evaluation | Eleven arms on identical1000 new scenes; hashes, seed identity and unique geometry checked | Confirmed; MPC pipeline reaches observed100%, neural-only does not |

Development fusion bests (success/collision/timeout out of256): original245/11/0;
axis v3 fine-tune best242/12/2; whole v3 best228/13/15; axis v4 best244/5/7;
whole v4 best230/22/4. Selection requires at least incumbent successes and no
more incumbent collisions, then ranks success/fewer collisions/timeouts with
incumbent-first ties. Safer but slightly less successful candidates did not
replace the incumbent. All factorial outcomes are preserved in step2/step3.

OA development incumbent249/1/6. New v4 snapshots:

| Seed | 10k success/collision/timeout | 30k success/collision/timeout |
| --- | --- | --- |
| 42 | 138/58/60 | 237/19/0 |
| 7 | 164/4/88 | 182/6/68 |
| 123 | 18/51/187 | 97/11/148 |

The zero-timeout candidate increased collisions sharply. No OA candidate met
the guard, so original OA remains. Coordinator re-adaptation to a changed OA
was conditionally unnecessary because the selected expert did not change;
this skip condition was in the plan, not an omitted experiment. Do not claim
that standalone OA's timeout problem has been solved.

Every one of the six MPC-trained snapshots and the direct-transfer MPC arm
scored256/0/0 on development. Incumbent-first ties retained old RL+MPC transfer
as primary. The best trained-control model is separately frozen/exported as
seed42/5k. No choice was switched based on final results.

## Final matched1000-case results

Each row uses the exact same1000 seeds and unmodified physical configuration.
Success means reaching both mandatory waypoints within0.12m, without contact,
within300 steps/30 simulated seconds. It is task completion, not positional
accuracy below12cm or language-command accuracy. The eight planned arms plus
three predeclared factor comparisons are:

| Arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Original RL / development-selected raw RL | 936/1000 (93.6%) | 61 | 3 |
| Fixed OA / OA retained after recovery trials | 924/1000 (92.4%) | 17 | 59 |
| Whole-command v3 factor | 866/1000 (86.6%) | 48 | 86 |
| Whole-command v4 factor | 885/1000 (88.5%) | 98 | 17 |
| Per-axis v4 reward factor | 954/1000 (95.4%) | 31 | 15 |
| RL+body-velocity PID, explicit transfer | 941/1000 (94.1%) | 57 | 2 |
| RL+MPC, explicit transfer, primary frozen choice | 1000/1000 (100%) | 0 | 0 |
| RL trained with MPC in loop, seed42/5k | 1000/1000 (100%) | 0 | 0 |
| Goal-reference MPC, no neural action selection | 1000/1000 (100%) | 0 | 0 |

Original/selected raw-RL rows and fixed/retained OA rows are duplicate model
specifications; their individual JSON arms are intentionally retained but not
counted as independent evidence. There are1000 unique geometries, not11000
independent situations. Geometry hashes and cases are exported. No raw-RL
checkpoint was promoted after observing the better per-axis-v4 final result:
that model was not selected on development. Its95.4% is a recorded comparator,
not a final-test-based new choice or an isolated causal effect of reward alone.

Against original RL, per-axis v4 fixes40 failures/regresses22 successes; PID
fixes9/regresses4. Both MPC arms fix all64 original failures with no regressions
in this cohort. MPC training does not demonstrate a success-rate benefit over
unchanged-policy MPC transfer or goal-only MPC: all three have identical task
success. Their trajectories differ; total simulated steps are93,400 transfer,
92,647 trained and91,320 goal-only. Do not infer physical speed/energy gains.

MPC often chooses an alternative to the exact RL-reference candidate:4,905 of
93,400 transfer steps and5,456 of92,647 trained steps choose candidate0. Other
candidates still depend on the reference tracking cost, so these counts are
not a causal percentage of RL contribution. The goal-only arm is the stronger
ablation showing that control can solve this particular benchmark without RL.

## Implemented control and reward boundaries

Full equations, execution contracts and assumptions: CONTROL_PIPELINE.md.
The pipeline is RL/PF/OA/Coordinator -> optional control -> motor-only Safety
-> body-velocity output seam. Driver/motor transport remains absent.

VelocityPID uses measured body vx/vy/wz, feedforward plus PID correction,
anti-windup and reset on route/reset/cancel. It was verified on a separate toy
first-order lagged plant and through the same runtime/simulator seam. These
are not measured wheel dynamics, tuned motor gains or an encoder/RPM loop.

Finite-shooting MPC evaluates34 trajectories over20*0.1s, including RL tracking,
world directions at full/half speed and braking. It models vector acceleration,
yaw acceleration, ordered mandatory waypoints, projected measured circles and
swept footprint clearance. The first feasible command is applied and replanned
from feedback. Cost balances remaining route, reference tracking and command
change. Infeasible forecasts request physically limited braking, not an
instantaneous zero that hides a collision. A regression test starts from an
unavoidable state and verifies that contact is still exposed. All final MPC
arms had zero infeasible-control steps in this benchmark.

Reward v4 remains separate per policy. It uses reachable motor-limited advice
and actual applied action for alignment, actual waypoint progress, reduced
prediction cost and safe progress/stall recovery. PF reward and all old
profiles remain unchanged. Safety remains deterministic motor_only with no
obstacle selection or learned Safety model. E-stop/watchdog/freshness/deadlines
still bypass/reject stale or cancelled neural/control results.

## Exports, reproduction and verification

Primary candidate_bundle.json points to unchanged previous PF/OA/Coordinator
and explicit MPC transfer, as frozen on development. trained_control_bundle.json
points to the same frozen experts and mpc_seed42/updates5000.pt, whose execution
contract records MPC in training. Both include per-component profile, paths,
hashes, runtime execution and no motor backend. No existing bundle/checkpoint
was overwritten. The primary is not falsely labelled control-trained.

CLI reproduction for the actual trained-control bundle, with a fresh output:

```bash
python -m navigation.evaluate \
  --pf navigation/runs/motor_role_campaign_v1/pf/final.pt \
  --oa navigation/runs/avoidance_authority_v3/oa_seed123/updates10000.pt \
  --coordinator navigation/runs/control_campaign_v4/mpc_seed42/updates5000.pt \
  --reward-profile motor_progress_recovery_v4 --mpc \
  --episodes 1000 --seed 120001 \
  --report-dir navigation/runs/control_v4_replay_1000
```

Replaying a frozen test is reproducibility, not permission to tune on it. The
CLI evaluates four fusion/expert arms with the selected control; campaign JSON
has the full named study. An explicit transfer uses the campaign spec rather
than silently mislabelling the old policy's saved execution contract.

Fresh checks passed:46 navigation +10 brain/data tests; CLI whole-command+MPC
training with5 real updates and evaluation;80 randomized control-limit states;
all36 training snapshots,18 jobs,360,000 updates/361,134 steps; finite weights,
shared initial actor hash, frozen experts and source/snapshot hashes. Runtime
and simulator commands match for actual trained-control and primary models.
Fifteen measured PC calls averaged approximately1.46ms, max1.6ms; Raspberry Pi
latency remains unmeasured. Six step files and both status/goal updates exist.
verification.json, preverification.json and audit.py retain evidence.

## Limits and remaining work

Observed navigation success exceeds99% with MPC on this generated idealized
single-static-circle task. It is not proof of perfect/general performance,
99% SLM/Decision accuracy or hardware readiness. Tests use exact pose/velocity,
metric circles, idealized circular footprint and kinematics. Multiple/moving
obstacles, sensor noise/occlusion/latency, slip, true motor dynamics and physical
braking are not validated. No ROS2/Rust motor driver, wheel RPM/current/thermal
interlock or real encoder calibration was added or tested; no motor commands
were sent.

Standalone OA still has timeouts and the selected neural Coordinator still
has collisions. Goal-only MPC matching the full stack means unique RL benefit
is unproven here. Further neural work needs development-only recovery studies
and an appropriate discrete-policy trainer if whole-command selection is
pursued; the current observation also lacks explicit remaining task time.
These are next research questions, not validated explanations or completed
hardware features. Preserve this1000-case cohort as historical evidence and
use new held-out cases for subsequent model selection/claims.
