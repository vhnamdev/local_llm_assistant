# Fetch and arm foundation v1 — 2026-12-12

Owner authorized development and estimates5–6 servos including the gripper.
The physical DOF/geometry/limits remain unidentified. This pass implements and
tests a **PC simulation/reference prototype**, not physical fetching.

## Verified behavior

- Bounded A* generates an obstacle-clearing ordered route from a known circle
  map, then actual Rust waypoint dispatch delegates to existing frozen
  PF/OA/Coordinator+MPC. Detector pixels are not metric obstacle data.
- Default `guarded_verified.json`:178 base ticks,65 native policy/MPC ticks,
  reaches approach, computes FK/position-only IK and a70-sample bounded joint
  trajectory candidate, then **waits for a verified arm backend**. No grasp is
  assumed. Existing pose settling/freshness/stop limits remain enforced.
- Explicit `mock_verified.json`:322 numerical base ticks,135 native RL/MPC
  ticks; search→approach→grasp→return→place→complete only after mocked
  held/stowed/released/delivered acknowledgements. Actual frozen checkpoint
  identities and a PF/OA/authority/MPC telemetry sample are retained.
- One static-circle scene: no numerical base collision; minimum footprint
  clearance0.080605m (configured margin.08m), return
  XY error0.009593m. This is one scripted layout,
  not a collision-avoidance success rate, dynamic-scene test or hardware claim.
- MuJoCo concept arm has five positioning joints and one gripper proxy. FK/IK
  loads actual XML axes/limits and named-frame transforms; target base height
  is explicit. Numerical position residual0.00000479m is
  solver consistency, not physical accuracy. Orientation, acceleration, contact,
  self/environment collision, carried payload and actuator execution are not
  validated. Arm executor/collision certification remain unavailable.
- 46 fresh PC checks pass, covering planner segment clearance and disconnected
  maps, coordinate limits, FK known pose/IK roundtrip, joint rates, stationary
  base interlock, stale/wrong/moving targets, grasp/stow/release verification,
  return heading, cancel/deadline, existing RL/motion and Rust/voice guards.

## Scope and preserved failures

The first fixture search point (.7,0) violated the configured footprint+margin
around the obstacle at(.4,0), so planning correctly rejected it. The fixture was
changed to(.85,0); `guarded_initial.log` preserves that failed setup.
Generated A* coordinates then reproduced a Python/Rust JSON float echo mismatch:
0.10000000000000009→0.10000000000000007. Both failed logs are retained. The
Python adapter now accepts only≤1e-12m absolute serialization roundoff while
retaining coordinate/frame bounds; a regression rejects a1e-7m changed goal.
Rust source/binaries and learned models were not changed or retrained.

The object/colour/world pose in the demo are **oracle inputs**, not YOLO output.
Grasp/place are **explicit mocks**, not contact physics. The default guarded
path does not invoke those mocks. A new operator envelope
`nimo.fetch.operator.v1` permits research label`box`; it does not extend the
frozen SLM schema or reinterpret`block`. This is reference Python mission
orchestration, not a connected production Rust fetch skill. Existing speech
fetch/pick capability remains unavailable on the real robot.

No Pi source deployment, motor/servo commands, ROS ownership changes, arm RL
training or global Python dependency installation. The existing Ear/SLM/CV
runtime remains as previously installed. Four-module runtime/control deadlines
have not been measured. Physical geometry, live metric grounding, calibration,
collision-aware grasping and outcome feedback are blockers to a real fetch.

[Run instructions and arm/RL decision](../../FETCH_DEVELOPMENT.md).
Artifacts: final tests, guarded/mock JSON and logs, retained failed trials,
source snapshots and SHA256 identities, `verification.json`.
