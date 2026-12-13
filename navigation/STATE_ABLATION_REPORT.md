# Equal-update Coordinator information ablation

Completed2026-12-06. The first extra-state candidate failed to improve;
this experiment separates information effects from network size and matches
learning budgets. Reward, PF/OA and motor-only Safety were unchanged.

Both arms use the same47-input/hidden64 SAC architecture and identical initial
actor weights per seed42/7/123. full47 receives all environmental features;
masked30 sets indices30:47 to zero during both replay and inference. Each gets
exactly40,440 updates and40,503 environment steps, batch64, warmup256.
Episode counts and experienced trajectories can differ. This is an information
ablation, not an exact reproduction of the historical smaller30-input network.
The source snapshot, initialization/step checks, checkpoint/expert hashes and
fixed plan are in runs/coordinator_state_ablation_v1/.

## Development and selection

Each final training checkpoint was evaluated on seeds81001–81064. Selection
was fixed in advance: most successes, then fewer collisions/timeouts, then seed
order42,7,123. Choices were written before examining final scenarios.

| Training seed | masked30 success/collision/timeout | full47 success/collision/timeout |
| --- | --- | --- |
| 42 | 59 / 3 / 2 | 58 / 6 / 0 |
| 7 | 52 / 4 / 8 | 62 / 2 / 0 |
| 123 | 58 / 6 / 0 | 58 / 6 / 0 |

Selected masked30 seed42 and full47 seed7. Across these seeds, full47 wins
one comparison, ties one and loses one by success count. Mean development
success is90.63% masked30 versus92.71% full47; three seeds do not establish a
universal benefit or pinpoint the sole cause of the earlier regression.

## Frozen final comparison

All arms used the same128 new scenarios, seeds82001–82128. No final-set
checkpoint tuning or reward changes followed these results.

| Arm | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Selected masked30 seed42 | 109/128 (85.16%) | 17 | 2 |
| Selected full47 seed7 | 117/128 (91.41%) | 9 | 2 |
| Historical30-input Coordinator | 109/128 (85.16%) | 17 | 2 |
| Frozen OA only | 111/128 (86.72%) | 17 | 0 |

Full47 gains8 successes (+6.25 percentage points) over masked30 and the
historical Coordinator. Against either Coordinator comparator it fixes12
failures and regresses4 successes. Masked30 and historical30 have equal
aggregate counts but different trajectories/cases. Against OA, full47 fixes8
failures and regresses2 successes. Collisions decrease17 to9 but remain
unacceptable for hardware; two timeouts remain. This is task success, not SLM
language accuracy. Do not compare rates directly across previous64-case cohorts.

Of the full47 failures,7 collisions and2 timeouts occur on scenarios where OA
also fails;2 collisions occur where OA alone succeeds. These paired outcomes
identify useful investigation groups, not proof that OA caused all shared
failures. Further training should sample analogous cases from development;
do not recycle the final evaluation seeds into model selection/training.

## Candidate and limits

Offline candidate: runs/coordinator_state_ablation_v1/full47_seed7/final.pt.
Frozen experts remain motor_role_campaign_v1/{pf,oa}/final.pt. Standard
Coordinator schema oa_advice_environment_v2, reward motor_arbitration_v1,
safety motor_only. A candidate_bundle.json records paths and hashes without
replacing any prior bundle or enabling hardware. Masked checkpoints deliberately
have a research-only stage/schema that the normal SAC loader rejects.

Retain environment state. Equal-update multi-seed training produced a better
selected candidate in this evaluation; it does not prove that adding state
always helps or that update count alone explains the earlier failure. Next
priority is OA's shared failure scenarios and the Coordinator's remaining
arbitration failures, using a separate development cohort and unchanged
motor-only Safety role.99% remains unachieved.

31 navigation and10 brain/data tests pass. Mask/input/selection self-checks,
identical initialization, exact update/step budgets and source/expert hashes
were checked. This is uncalibrated kinematic simulation; moving-obstacle
performance, real sensors, wheel dynamics, motor hardware and ROS2 integration
remain unvalidated. No motor commands were sent.
