# Motor-only Safety and Coordinator-specific learning

Owner correction implemented: **Safety is a deterministic motor-command gate,
not an RL policy, navigation arbiter or collision predictor**.

`core.motor_limits(command,current_velocity,config)` has no obstacle input. It
checks finite values and bounds body vx/vy/wz speed/acceleration. Controller
cancel/E-stop, command freshness and task/inference deadlines remain. These are
body-command checks; actual per-wheel RPM/current/thermal feedback and physical
watchdog require the still-unimplemented motor driver/calibration.

Default `Config.safety_mode='motor_only'`. OA/Coordinator now bear responsibility
for avoiding obstacles. Simulator detects actual swept collisions, terminates
episodes and supplies collision penalties; it does not replace an unsafe
policy action with zero. `predictive` remains explicitly selectable only to
reproduce historical results. Legacy checkpoints without a safety_mode field
are identified as predictive; normal motor-only load rejects that mismatch.

## Coordinator's new reward

New profile `motor_arbitration_v1`: PF and OA retain their separate source-derived
reward formulas. Coordinator retains its USV-derived task/clearance/collision/
recovery objective plus:

`-0.5 * rho * mean((a_coordinator - a_OA)^2)`

`-0.1 * (1-rho) * mean((a_coordinator - a_PF)^2)`

`rho=clip((4-(1+clearance/0.1))/3,0,1)` is the existing clearance-risk fraction.
Near obstacles the soft objective discourages breaking OA advice; in clear
space it discourages departing from PF. It only affects the training reward:
no forced action/authority switch at inference. This is an explicitly versioned
NIMO addition, not claimed to be verbatim USV reward code. No Safety network,
Safety optimizer, disturbance policy or real motor commands were introduced.

## Verified implementation and training

37 tests pass, including motor commands passing an obstacle without a hidden
shield, actual simulator collision/penalty, bounds/stale/E-stop behavior,
Coordinator soft alignment and rejection of implicit checkpoint Safety changes.
Pre-change source snapshot preserved with the previous improvement campaign.

Fresh PF/OA/Coordinator300 episodes each, seed42, horizon300, batch64 and
warmup1000. Plan/source/script hashes and fixed final seeds60001–60064 were
saved before training. All evaluation steps assert their Safety reason is
only ok/motor_limited. Three stages' gradient updates31412/46105/40440.

| Mode,64 same motor-only cases | Old frozen models transferred | Retrained motor-only models |
|---|---:|---:|
| PF success / collision | 49 / 15 | 52 / 12 |
| OA success / collision | 55 / 9 | 57 / 7 |
| Equal fusion success / collision | 52 / 12 | 57 / 7 |
| Coordinator success / collision | 52 / 12 | 57 / 7 |

All arms0 timeouts. New Coordinator89.06% success,10.94% collision. Fixed6,
regressed1 vs old transferred Coordinator. OA ties it; no claim of Coordinator
superiority. Old models were loaded with their own recorded config and then
explicitly evaluated under the changed motor-only environment. They were
previously trained with collision shielding; this comparison includes changed
training conditions, new expert weights and budget, not a causal ablation of
the two added reward terms alone.

Evidence: `runs/motor_role_campaign_v1/plan.json`, run.py, all stage configs/logs,
`result.json`, `audit.json` and `bundle.json`. Models at
`{pf,oa,coordinator}/final.pt` in that directory. No post-test tuning, no driver
connection; seven actual simulated collisions mean these weights must not be
deployed. Old shielded percentages/zero collisions cannot be compared directly.
Coarse12cm waypoint tolerance and precise10cm/turn Skill issues remain pending.
