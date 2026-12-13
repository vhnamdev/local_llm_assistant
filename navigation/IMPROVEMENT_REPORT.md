# Coordinator improvement v1 — completed

Optimize simulation task success, not language accuracy or motor precision.
PF/OA weights, source-derived rewards, Safety, physics and model size remained
fixed. Three fresh Coordinator seeds42/7/123 trained300 episodes each. This
uses more compute than the150-episode baseline, not an equal-compute ablation.

Frozen plan: `runs/coordinator_improvement_v1/plan.json`. Final checkpoint per
seed; select on64 new development scenarios40001–40064, no extra collisions
or success regression, baseline on ties. Freeze before128 final scenarios
50001–50128. Earlier failures were diagnostic, not reused for final selection.

| Development model | Success /64 | Collision |
|---|---:|---:|
| Baseline | 55 | 0 |
| Seed42 | 53 | 0 |
| Seed7 | 56 | 0 |
| Seed123 | 54 | 0 |

Seed7 was selected and frozen before final scoring:

| Final model | Success | Collision | Timeout | Safety interventions | Mean duration |
|---|---:|---:|---:|---:|---:|
| Baseline | 106/128 (82.81%) | 0 | 22 | 5,320 | 12.78s |
| Selected seed7 | 111/128 (86.72%) | 0 | 17 | 4,063 | 11.71s |

Fixed8/regressed3, net+5 successes, +3.91 percentage points. Selected minimum
recorded footprint clearance .08060m. This is a point improvement in this
simulator, not evidence of statistical significance,99% generalization or
physical safety. Older29/32 and this128-case result are different cohorts.

Post-hoc frozen OA-only reference on the same128 cases:117/128 (91.41%),
0 collisions,11 timeouts. It did not change the frozen Coordinator selection.
The new Coordinator still trails OA here. Do not hide that result, weaken
Safety or silently remove Coordinator from the requested architecture.

Checkpoint: `runs/coordinator_improvement_v1/seed7/final.pt`; frozen experts
remain `runs/policy_reward_campaign_v1/{pf,oa}/final.pt`. candidate_bundle.json
records component hashes and motor_backend=null. Preserved plan, all training
logs/configs/models, selection.json, final.json, oa_reference_posthoc.json and
audit.json are in the campaign directory.33 tests pass; source/expert/selected
hashes and paired accounting verified. No final-test tuning.

No language retraining, disturbance or real motor/ROS2 execution. Coarse12cm
waypoint acceptance,10cm/turn Skill fidelity, real sensor/wheel/braking
calibration and independent physical validation remain pending. Not deployable.
