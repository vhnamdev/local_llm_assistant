# OA and authority improvement — 2026-12-06

The selected new bundle completes242/256 paired final tasks (94.53%) versus
234/256 (91.41%) for the previous bundle; collisions decrease22 to14. OA itself
improves230 to240 successes and26 to3 collisions, but introduces13 timeouts.
Coordinator removes those timeouts while colliding more than OA alone. Neither
candidate is ready for motors;99% has not been reached.

## Changes and preserved contracts

- PF and SLM/Decision weights remain unchanged. OA input24, Coordinator input47,
  authority output9 and Gaussian-tanh SAC architecture are retained; combined
  actor count remains19,742, separate from the language/decision budget.
- New explicit profile motor_anticipatory_v3 preserves policy-specific USV
  source objectives and adds reward-only projected-command risk. OA prediction
  cost is1*q², additional terminal collision cost100 (total200), step cost0.02.
  Coordinator prediction cost1*q²; its terminal cost remains300. Relative-expert
  alignment replaces motor-v1's simple proximity-based OA alignment. Full
  formula/version compatibility is in REWARDS.md.
- Forecasts use pre-action state, current obstacle measurements and motor-limited
  advice, with a constant-velocity horizon. They are uncalibrated training
  scores, not future simulator labels, calibrated probabilities or runtime
  command overrides. STOP/PF/OA authority is still learned through reward.
- Safety remains motor_only: finite/speed/acceleration bounds, controller
  freshness/deadlines/E-stop/cancel. No learned Safety or obstacle shield.

## Failed first configuration retained

runs/avoidance_authority_v2/ contains the initial80k-update OA trials. Reward
prediction coefficient8 with extra collision cost200, training from scratch,
produced zero development successes for all three seeds. Seed42/7 each had128
timeouts; seed123 had2 collisions/126 timeouts. This configuration failed.
Incumbent OA was retained and early Coordinator jobs were stopped before final
evaluation. stopped.json records the interruption and original source snapshots
are preserved. No result is reported for unfinished Coordinator trials.

The evidence identifies excessive caution/stalling in that configuration; it
does not isolate the reward coefficient as its sole cause. The retry also
changes initialization, training rate and curriculum.

## Retry protocol and development selection

runs/avoidance_authority_v3/ contains plan.json, all18 training snapshots,
source_snapshot/, logs, selections, final.json, verification.json and
candidate_bundle.json. Three seeds42/7/123 per stage. Actor/critics/targets start
from the previous OA or full47 seed7 Coordinator, with fresh replay/optimizers,
alpha reset0.05 and actor LR0.0001. This is weights-only fine-tuning, not an
optimizer/replay resume. Snapshots10k/30k/60k updates are declared in advance;
each has update_count+63 environment steps, batch64. Exploration uses the loaded
stochastic actor. Three nominal scenes alternate with one feasible static
encounter. Encounters have forward speed0.12–0.28m/s, randomized obstacle offset,
clear mandatory waypoints and enough initial stopping clearance. Training seed
ranges are separate from development/final scenes.

Development91001–91128 is intentionally reused for the retry after the v2
failure. Select OA first, freeze it, then train Coordinators. Candidate bundle
selection includes the incumbent and unchanged Coordinator with new OA. Require
at least incumbent successes and no more incumbent collisions; rank by success,
then fewer collisions/timeouts, insertion order ties. Final93001–93256 was never
examined by v2; bundle_selection.json freezes paths/hashes before final tests.

| Seed | OA10k / 30k / 60k successes | Coordinator10k / 30k / 60k successes |
| --- | --- | --- |
| 42 | 21 / 62 / 71 | 103 / 104 / 123 |
| 7 | 76 / 96 / 115 | 86 / 111 / 117 |
| 123 | 120 / 114 / 111 | 107 / 105 / 117 |

OA baseline109/19/0 successes/collisions/timeouts; selected OA seed123/10k
scores120/3/5. Coordinator baseline with old OA111/14/3; unchanged Coordinator
with selected OA108/8/12. Selected Coordinator seed42/60k scores123/5/0 with
selected OA. These are development outcomes, not held-out accuracy. Later
training did not consistently improve results; all snapshots were retained.

## Frozen final comparison

All arms share256 new nominal scenarios, seeds93001–93256, same physics,
mandatory waypoints, obstacle draws and motor-only Safety.

| Arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Previous OA only | 230/256 (89.84%) | 26 | 0 |
| Selected OA only | 240/256 (93.75%) | 3 | 13 |
| Previous OA + previous Coordinator | 234/256 (91.41%) | 22 | 0 |
| Selected OA + previous Coordinator | 218/256 (85.16%) | 14 | 24 |
| Selected OA + fine-tuned Coordinator | 242/256 (94.53%) | 14 | 0 |

The complete bundle gains8 successes (+3.125 percentage points) and reduces
collisions by8 against the incumbent. It fixes17 incumbent failures and
regresses9 incumbent successes. Against the same new OA with unchanged
Coordinator, fine-tuned authority gains24 successes and removes24 timeouts;
collision count remains14. Swapping OA without adapting Coordinator regresses
completion substantially, demonstrating the need to evaluate the composition.

The selected Coordinator is not safer than running the selected OA alone:
3 versus14 collisions, offset by0 versus13 timeouts, for only2 extra successes.
It rescues14 OA failures but turns12 OA successes into collisions. Of its14
collisions, OA alone succeeds in12, collides in1 and times out in1. These paired
outcomes make remaining arbitration failures a priority; they do not alone
identify which authority/time step caused each collision. No final-result-based
checkpoint switch or additional tuning was performed.

## Candidate, verification and next work

- PF: motor_role_campaign_v1/pf/final.pt (motor_arbitration_v1).
- OA: avoidance_authority_v3/oa_seed123/updates10000.pt (motor_anticipatory_v3).
- Coordinator: avoidance_authority_v3/coordinator_seed42/updates60000.pt
  (motor_anticipatory_v3).

Paths/hashes/config/schema/per-component profiles are recorded in the new
candidate_bundle.json. No existing model/bundle was overwritten, and no motor
transport was enabled. CLI evaluation must explicitly use
--reward-profile motor_anticipatory_v3 with these paths and a fresh report dir.
Default training reward remains motor_arbitration_v1 for compatibility.

39 navigation and10 brain/data regression tests pass. All18 snapshots' budgets,
profiles, source/snapshot hashes and warm-start hashes were checked. Baseline
models remain unchanged, selected paths match final checkpoints, and the actual
selected models produce the same command in controller and simulator. Failed
v2 snapshots were verified and no v2 final set was evaluated.

Next prioritize reducing Coordinator collisions without buying completion by
undoing OA's avoidance. Train on analogous development/generated encounters,
not these final seeds; the final cohort now remains historical evidence. OA's
remaining stall cases also need improvement. Results cover sampled static
single-obstacle kinematic scenes only; moving/multiple obstacles, physical
sensors, wheel braking, motor-current/RPM/thermal checks and ROS2 integration
remain unvalidated. Task completion is not language-model accuracy.99% and
hardware readiness remain unachieved.
