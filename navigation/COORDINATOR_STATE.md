# Coordinator environment state v2

Requested 2026-12-06: expose environment state directly to Coordinator.
PF9/OA24 and their checkpoints remain unchanged. Coordinator now takes47
inputs instead of30, with the same9 authority outputs [PF,OA,STOP] per axis.
`core.coordinator_observation` supplies both simulator training and controller
inference. Schema: `oa_advice_environment_v2`. Old Coordinator checkpoints
are explicitly rejected by the normal loader and need retraining.

The first30 inputs retain OA24 + PF advice3 + OA advice3. OA24 already includes
route/body velocity and relative obstacle geometry/velocity. The added17 are:

| Slice (zero based) | Meaning |
| --- | --- |
| 30:35,35:40,40:45 | Three nearest obstacle records: present, surface clearance, signed closing speed, estimated TTC, braking reserve |
| 45 | Current robot stopping distance including sensor-timeout allowance |
| 46 | Current robot stopping time |

Obstacles are ordered by center distance minus obstacle radius, as in OA.
Each absent record is [0,1,0,1,1]. Derived quantities use only current measured
pose/velocity, obstacle circles/velocities and configured scales. They use no
future simulator state, success labels, collision labels or policy oracle.

For world offset r, relative velocity u = obstacle velocity - robot velocity,
combined radius R = robot radius + obstacle radius:

- gap = ||r|| - R; closing = -r·u/max(||r||,1e-9), positive when approaching.
- TTC solves ||r+t*u||=R for the first future intersection under constant
  velocity. Already overlapping gives0; receding/missing trajectory gives the
  observation horizon. Horizon = sensor_range/max_speed. TTC uses footprint
  contact, without an added margin.
- braking reserve = gap - margin - c*sensor_timeout - c²/(2*acceleration),
  with c=max(closing,0).
- robot stopping distance = speed*sensor_timeout + speed²/(2*acceleration);
  stopping time = speed/acceleration.

Gap/reserve/distance divide by sensor_range, closing by max_speed,
TTC/stopping time by horizon; added values clip to[-1,1], with nonnegative
TTC/braking fields. A TTC value1 means outside horizon or no predicted contact,
not a guaranteed clear trajectory. Radial braking reserve is a learned-policy
cue: it cannot guarantee avoidance of independently moving obstacles.

Safety remains deterministic motor-only limiting. These calculations are
Coordinator inputs, not an obstacle override of motor commands. No disturbance
policy, new dependency or change to the SLM/Decision Model was introduced.

Verification covers approaching/receding/crossing/overlapping obstacles,
empty records, braking scales, rotation invariance, matching train/controller
observations and checkpoint-schema handling. Historical runs are preserved;
reproduction of30-input experiments requires their stored source snapshot.
A paired old30/new47 comparison explicitly loads the historical30-input actor
only in its experiment adapter; normal deployment does not accept it.

Limits: three obstacle records, circle geometry, constant-velocity TTC and
uncalibrated kinematics. This work does not establish real sensor accuracy,
actual wheel/motor braking or physical-robot safety.

## Follow-up with matched update budgets

A subsequent matched-network/matched-initialization experiment compared full47
and masked30 information at40,440 updates per training seed42/7/123. Selected
on development, full47 seed7 achieved117/128 on a new final cohort, versus
masked30 and historical Coordinator109/128;9 collisions/2 timeouts remain.
See [STATE_ABLATION_REPORT.md](STATE_ABLATION_REPORT.md). The initial single-
seed300-episode result below is retained as historical evidence.

## First controlled run

Artifacts: `runs/coordinator_environment_v2/` (plan.json, compare.py,
coordinator/config.json, episodes.jsonl, final.pt, result.json, traces.jsonl,
source_snapshot). The comparison script explicitly adapts old observations
with obs[:30] for the original Actor30 only. Both Coordinator arms otherwise
use the same environment, frozen PF/OA, motor-only Safety and reward profile
motor_arbitration_v1. Experts' and training source hashes were verified.

Coordinator was initialized fresh, seed42,300 episodes,32,605 steps and32,542
updates. Historical baseline also used300 episodes/seed42 but40,440 updates;
trajectory lengths differ. Final checkpoint chosen without test-based tuning.
On64 paired scenarios with seeds70001–70064:

| Policy | Success | Collision | Timeout |
| --- | --- | --- | --- |
| Old30 Coordinator | 59/64 (92.19%) | 5 | 0 |
| New47 Coordinator | 53/64 (82.81%) | 11 | 0 |
| OA only | 55/64 (85.94%) | 9 | 0 |

New47 fixes1 baseline failure and regresses7 baseline successes. This run
underperforms; extra state is not evidence of improved avoidance. It does not
reach99% and is not recommended for promotion. This is one training seed,
with different network input size and gradient-update counts. Further tuning
needs a separate development cohort; this evaluation must not become a
checkpoint-selection set. Do not compare its92.19% baseline directly with
57/64 from the earlier60001–60064 cohort as if they were the same cases.

31 navigation tests and10 brain/data regression tests pass. New Coordinator
actor has8,402 parameters; all three actors total19,742, accounted separately
from the SLM/Decision budget. No hardware or ROS2/motor integration was tested.
