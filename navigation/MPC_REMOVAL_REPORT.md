# MPC-trained policy evaluated with and without MPC

Completed2026-12-06. The exact same MPC-trained Coordinator reaches873/1000
successes (87.3%) when MPC is removed, versus1000/1000 with MPC. Goal-only MPC
also succeeds1000/1000. The Coordinator's pre-fine-tuning checkpoint succeeds
939/1000 (93.9%) without MPC. For this checkpoint, training in the MPC-controlled
environment did not produce standalone control ability equivalent to MPC;
its autonomous evaluation is worse than its starting policy.

## Frozen model and protocol

Artifacts: runs/mpc_removal_v1/. Plan, source snapshot, run.py, per-arm JSON/logs,
result.json and verification.json are retained. No source, architecture, reward,
model weights, checkpoint selection or physical settings were changed.

MPC-trained Coordinator: control_campaign_v4/mpc_seed42/updates5000.pt,
SHA25635dc13055a8c7c947a922972d1f901d6c3ecd68f4ed9febeaf84f9aff41cb4e6.
The trained_control_bundle.json from the previous campaign supplies the exact
PF/OA/Coordinator paths, hashes and MPC settings. Metadata confirms5000
Coordinator fine-tuning updates, fixed PF/OA hashes and the MPC execution
contract. Actor weights differ from the recorded initial checkpoint, proving
this is the fine-tuned model, not an accidentally reused pre-training model.
PF and OA were frozen during that training; only Coordinator was fine-tuned.

The primary three arms are:

1. Same PF/OA and MPC-trained Coordinator, no control layer, motor-only Safety.
2. Identical learned weights, recorded MPC control, motor-only Safety.
3. Goal-reference MPC with no neural action selection, motor-only Safety.

A fourth reference uses the initial Coordinator recorded inside the trained
checkpoint metadata, with the same PF/OA and no MPC. This is
avoidance_authority_v3/coordinator_seed42/updates60000.pt, verified against
its recorded initial-checkpoint hash.

All arms share1000 fresh scenarios, seeds130001–131000, separate from previous
recorded development/final ranges. No retraining or candidate search. The MPC
removal is explicitly marked as inference execution/configuration shift; the
normal loader still validates the policy's recorded training execution.
This ablation does not weaken the global checkpoint-contract guard.

Physical configuration and task are unchanged: single static circle, exact
state/obstacle information, mecanum body kinematics, ordered mandatory waypoints,
completion radius0.12m,300 steps/30s. Motor speed/acceleration limits remain in
all arms. There is no predictive Safety gate or hidden MPC in the no-control
arms. Goal-only evaluation bypasses learned action selection.

## Matched evaluation results

| Arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| MPC-trained RL alone, MPC removed | 873/1000 (87.3%) | 125 | 2 |
| Same MPC-trained RL + MPC | 1000/1000 (100%) | 0 | 0 |
| Goal-only MPC | 1000/1000 (100%) | 0 | 0 |
| Initial RL before MPC fine-tuning, alone | 939/1000 (93.9%) | 58 | 3 |

MPC fixes all127 failures of the trained standalone policy, with no regressions
in this cohort. Comparing standalone before/after fine-tuning, the new policy
fixes25 old failures but regresses91 old successes: net66 fewer successes
(-6.6 percentage points) and67 more collisions. This comparison is within the
same new cohort; do not compare these rates directly with prior cohorts.

The standalone result is a deliberate deployment-shift test: the policy was
trained with control but evaluated without it. It does not contradict its100%
with-control performance. It answers whether the current learned policy can
replace MPC: this checkpoint cannot do so reliably.

## Interpretation

The current training optimizes SAC reward from the environment after control
has corrected the proposed command. There is no supervised/distillation loss
teaching Coordinator to reproduce MPC's executed velocity or command sequence.
Training with MPC therefore does not automatically copy MPC behavior into the
neural policy. MPC also changes the states visited during training; removing
it changes closed-loop state distribution. The measured dependence is clear,
but these observations do not isolate one sole cause or prove that every
MPC-assisted RL method would regress. Reward/profile changes, fresh optimizers,
exploration and extra fine-tuning also differ from the initial checkpoint.

Retain MPC for this MPC-trained execution contract. Do not relabel the earlier
100% pipeline result as99% standalone RL accuracy. Goal-only MPC still matching
the full stack provides no success-rate evidence for a unique RL contribution
on this simple task. No replacement checkpoint is selected from these final
results; future autonomous-policy improvement needs a new development protocol
and a new final cohort. Learning corrected actions/intervention costs would
be a separate training change, not something performed in this evaluation.

## Verification and limits

Plan and verification check identical trained-checkpoint hashes in the two
requested policy arms, unchanged all weights/PF/OA/bundle/source files, matching
1000 seed IDs and exclusive success/collision/timeout outcomes. Every step in
the no-control arms has control_steps0; every step of MPC arms is accounted as
controlled. No collision_guard appears in motor-only execution. The recorded
initial actor is verified and differs from the fine-tuned actor.

All checks passed; four evaluations completed. No model or old artifact was
overwritten. PROJECT_STATUS.md and GOAL.md reflect the dependency result.
This remains generated single-obstacle kinematic simulation, not language-model
accuracy or hardware evidence. No real motor, driver, encoder, sensor noise,
wheel slip or physical braking was tested. The new1000-case cohort is now
historical evidence, not a new training/selection set.
