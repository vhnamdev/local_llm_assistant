# Control pipeline and sequential campaign

Implementation2026-12-06. RL policy outputs are body-velocity references, then
an explicit optional control layer refines them before deterministic motor-only
Safety. No neural output is written to hardware. User-owned Rust Skills/Tools,
SLM/Decision and historical checkpoints remain unchanged.

## Execution and compatibility

Execution is versioned separately from physical Config:
`{'fusion':'axis'|'whole','control':None|control_contract}`. Physics Config stays
unchanged so historical PF/OA/body-action checkpoints remain compatible. SAC
saves execution and rejects loading with a different expected fusion/control.
Missing execution in old checkpoints means axis/no-control. New CLI flags
`--fusion axis|whole` and `--mpc` explicitly select the same execution in
navigation.train and navigation.evaluate. An explicitly labelled transfer
experiment may append control to an old policy; it must not be described as a
policy trained with control in its loop.

Environment and NavigationController share fusion and control code. Timing,
perception freshness, cancellation and E-stop checks still surround inference
and control. MPC computation is included in the inference deadline. Safety
remains motor_limits through motor_only protect; predictive Safety exists only
for historical reproduction. Control may reason about obstacles, whereas the
motor-only Safety layer does not.

## Whole-command authority

The original47-input/9-output actor remains unchanged for the comparison.
axis mode softmaxes three [PF,OA,STOP] rows and mixes each velocity axis.
whole mode averages the three rows' expert scores, takes argmax, and executes
one complete PF/OA/zero proposal. All three authority rows are the same one-hot
vector. Ties choose the first expert (PF). This is a continuous-score SAC action
with a discontinuous whole-command decoder, not a claim of categorical SAC.
Keeping the same actor architecture and initial weights isolates the action
interpretation better than simultaneously changing the network dimensions.
Critics still approximate action values; a discontinuous decoder can be hard
to optimize. Per-axis and whole-command results must be reported even if one
fails to improve.

## Applied-command recovery reward v4

Explicit profile motor_progress_recovery_v4 preserves separate source PF/OA/
Coordinator objectives; PF is unchanged. Compared with v3:

- Command-risk coefficient decreases1 to0.5; collision penalties stay OA200
  total and Coordinator300. This avoids simply increasing aversion to motion.
- Reward action is the actual motor-limited command divided by body scales,
  after optional control. Expert alignment uses each expert's motor-limited
  reachable advice from the pre-action velocity. Progress comes from the actual
  simulated motion against the waypoint that was active before the action.
- Safe progress adds0.5*max(progress/0.1m,0) when command risk<0.1 and target
  distance>0.12m. Ten consecutive safe low-translation/low-progress steps add
  stall penalty0.3: speed<0.03m/s and progress/0.1m<0.01. Moving detours/backing
  away are not labelled stationary stalls. Counter resets after recovery or
  risk. The0.12m threshold matches the current simulator waypoint radius.

All old profiles retain their old action/reward semantics. Existing forecast
risk is a constant-velocity, motor-limited training cue, not a calibrated
probability or future-state label. Neither these rewards nor authority targets
replace an action at runtime. The dedicated control layer has its own explicit
role and ablation.

## PID velocity feedback

control.VelocityPID computes body-velocity feedback using measured vx/vy/wz:
request = reference + kp*error + ki*integral + kd*error_derivative.
Default kp0.5, ki0.1, kd0; derivative is available but disabled. Integral is
bounded by one second of configured velocity scale and conditional integration
prevents winding further into saturation. Memory resets at environment reset,
new route and cancellation/E-stop. Output passes through motor-only Safety.

Tests use a separate first-order lagged plant to verify better initial tracking
than feedforward alone, bounded integral and reset. In the navigation simulator
velocity follows kinematic commands with acceleration limits; it is not a
measured motor/wheel transfer function. No encoder interface, wheel RPM PID,
mecanum inverse kinematics, physical motor gains or real timing calibration is
claimed. Nominal PID sample period is Config.dt and must be measured for real
hardware. PID tracking alone does not resolve a bad navigation reference.

## Finite-shooting MPC

control.ShootingMPC recomputes a finite set of34 candidate trajectories each
step: RL reference,16 world directions at full speed,16 at half speed and
braking/STOP. Alternatives hold their world direction for the first three
quarters of a20-step horizon and then head toward the active mandatory waypoint.
The reference candidate tracks the fixed current body reference; yaw references
are tracked with yaw acceleration limits. Completed candidate routes command
zero. Candidates advance waypoints in order and retain remaining route length.

The rollout uses the same Euler body/world kinematics, vector acceleration and
yaw-rate/acceleration bounds as the simulator. All measured circles move with
their current world velocity; the closest relative segment is checked at each
rollout interval. A candidate violates feasibility if any predicted footprint
gap is below Config.margin. Default horizon is20*0.1s=2s. This is approximate
finite-shooting receding-horizon control, not a continuous optimal solver.

Cost combines terminal remaining route length with weight4/max_speed,
body-reference tracking weight0.12 averaged over the horizon, initial command
change weight0.03 and a small near-margin proximity cost0.02. Only the first
motor-feasible command of the best candidate is applied, then current measured
state is used to replan. No feasible trajectory returns acceleration-limited
braking with status infeasible_braking; it can still collide if the state cannot
be stopped in time. Tests demonstrate this rather than hiding contact behind
an instantaneous zero command. Out-of-bound measured velocity also falls back
to bounded braking instead of trusting an invalid rollout.

MPC can contribute navigation work beyond the RL reference. Therefore compare
RL alone, RL+PID, RL+MPC transfer, RL+MPC trained in loop, and goal-reference MPC
without neural policies. Do not attribute a99% pipeline result to RL itself if
the control-only arm performs equally well.

## Sequential experiment

`python -m navigation.control_campaign` creates a fresh, non-overwriting
runs/control_campaign_v4/. The plan fixes development110001–110256 and final
120001–121000 before training. No historical256-case final seeds are used.
Three seeds42/7/123, fresh optimizers/replay, actor LR0.0001, initial alpha0.05,
and exact update budgets with training steps=updates+63 are recorded.

1. Freeze PF and existing new OA by hash; measure incumbent on new development.
2. Compare axis/whole command authority under v3, fixed experts/common initial
   actor/critic checkpoint; snapshots10k/20k updates per seed.
3. Repeat both interpretations from the same initial weights/budgets with v4
   applied-command/progress/recovery semantics. Report the whole factorial.
4. Fine-tune OA with v4, snapshots10k/30k, select against incumbent on development.
   If OA changes, adapt Coordinator with fixed selected OA; preserve a better
   old composition if transfer/adaptation regresses.
5. Train selected Coordinator with MPC inside every environment step, snapshots
   5k/10k, and compare with unchanged-policy MPC transfer. Freeze all final arms
   and the primary development choice before final cases.
6. Evaluate each arm on the same1000 new scenarios, including previous/new OA,
   previous/new RL, PID, MPC transfer/trained and goal-only MPC. Report successes,
   collisions and timeouts separately, including failures and regressions.

Each step writes stepN.json and appends a result to PROJECT_STATUS.md and
GOAL.md. Selection uses an incumbent-first non-regression guard on development
success and collisions, then success/fewer collisions/timeouts/insertion order.
These are research candidates, not hardware release criteria. Source snapshots,
job configs, checkpoint/expert hashes, logs and final selections are retained.
Results are limited to sampled single-static-circle, ideal-odometry kinematic
scenes; real sensors, wheel slip, multiple/moving obstacles and hardware latency
require separate validation. Motor transport remains absent.


## Completed results

All six steps finished;56 tests pass. On the same1000 new scenes: selected raw
RL936 successes/61 collisions/3 timeouts, PID941/57/2, MPC transfer1000/0/0,
MPC-trained1000/0/0, goal-only MPC1000/0/0. OA recovery trials did not pass the
replacement guard and the standalone problem remains open. These results show
control benefit on a scoped simulator, not99% neural accuracy or verified
hardware control. Full evidence and selected/transfer/trained distinctions:
[CONTROL_CAMPAIGN_REPORT.md](CONTROL_CAMPAIGN_REPORT.md).
