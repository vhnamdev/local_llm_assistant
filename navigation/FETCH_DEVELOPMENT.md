# Fetch/arm development v1 — 2026-12-12

Owner authorized development after the resident Ear/SLM/CV work. The physical
arm is unidentified; the owner estimates5–6 servos including the gripper.
That does not establish5–6 positioning DOF: with one servo per independent
joint and one gripper servo it would mean4–5 positioning joints. A read-only
search of the connected MentorPi description found base URDFs, not a verified
model identifying this arm. No servo commands or hardware takeover were issued.

## Implemented reference slice

- `route_planner.py`: bounded A* over a supplied known metric map of circles,
  inflated by footprint and margin; segment checks prevent diagonal corner cuts.
  Ordered route points feed the existing Rust waypoint tool and frozen
  PF/OA/Coordinator+MPC. It is not SLAM, autonomous exploration, an occupancy-map
  builder or a predictor of moving obstacles. Map bounds delimit allowed centre
  coordinates. Local avoidance continues to require fresh metric feedback.
- `fetch.py`: separate `nimo.fetch.operator.v1` research request and mission
  states search→approach→grasp→return→place→complete. Saves the return pose,
  validates freshness, refreshes the target before grasp, rejects changed targets,
  requires a stopped base, verified held/stowed outcomes before returning and
  verified release/delivery before completion. Cancel, timeout, search exhaustion,
  failed grasp and wrong return heading do not report successful delivery.
- `arm.py`: MuJoCo-derived FK and bounded damped-least-squares **position-only**
  IK. Joint names/limits come from the model, not from counting servo motors.
  The existing concept XML supplies5 positioning joints plus1 gripper proxy;
  this is a provisional simulation model, not the owner's calibrated arm.
  A joint-interpolated candidate respects position/velocity bounds and refuses
  a moving base. It does not certify acceleration, orientation, self/environment
  collision, payload, servo tracking or physical grasp stability. No actuator
  executor is exposed; `hardware_ready` and `collision_certified` stay false.
- `fetch_demo.py`: actual frozen base policies, actual Rust waypoint dispatcher,
  numerical base dynamics, synthetic circles and explicitly oracle-provided box
  pose/colour. No camera grounding or physical arm adapter is implied. It does
  not run the Ear/SLM path, change frozen training schemas, or install on Pi.

The positioning model uses a named base frame, with explicit world-to-base
height in the mission. Bounding-box pixels must never be passed as metric world
coordinates. Real integration needs camera intrinsics/extrinsics, depth/metric
pose, colour/object classification, identity tracking and target refresh.
The new operator label `box` is separate from the frozen SLM's `block` label.
The production SLM/Rust fetch skill remains unconnected/unavailable, and the
robot arm flag stays false. Python orchestration here is a simulation reference,
not a replacement production Rust Skills engine.

## Run

Use the existing simulation environment, from repository root with `brain` on
`PYTHONPATH` and the existing Rust executable/checkpoints present:

```bash
PYTHONPATH=brain python -m navigation.fetch_demo --report /tmp/fetch_guarded01.json
PYTHONPATH=brain python -m navigation.fetch_demo --mock-manipulation --report /tmp/fetch_mock01.json
```

Choose new report filenames. Default execution stops at
`waiting_for_verified_arm_backend` after reaching the approach pose and computing
an IK/trajectory candidate. Only explicit `--mock-manipulation` supplies artificial
held/stowed/released/delivered acknowledgements and completes the return leg.
The arm does not execute contact dynamics even in that mode. Reports set
`physical_fetch_verified=false`, `hardware_arm_available=false` and arm
`executed=false`. These are not physical pick/place success measurements.

Recorded outcomes and retained startup failures are in
[runs/fetch_v1/REPORT.md](runs/fetch_v1/REPORT.md). Existing neural weights,
SLM/Decision budget, Rust source, sensor250ms gate and motor limits are unchanged.
The Python Rust waypoint adapter accepts only≤1e-12m numerical roundoff in JSON
coordinate echoes; a real changed goal still rejects. A new native-Rust regression
covers the previously rejected one-ULP difference on A* grid coordinates.

## Why no arm RL training yet

First identify/calibrate the actual chain, servo mapping, zero/sign/limits,
link lengths, gripper travel, feedback, payload and workspace. Then implement
orientation-aware and collision-aware planning, stable low-level execution,
vision-to-arm transforms, contact/grasp verification and measured pick/place.
Use this baseline to decide whether a learned grasp correction policy helps.
The established decomposition of IK, planning scene and collision checking is
illustrated by [MoveIt](https://moveit.picknik.ai/main/api/html/planning_scene_overview.html).
Human-guided RL is a later option; [LeRobot HIL-SERL](https://huggingface.co/docs/lerobot/main/en/hilserl)
requires interaction, feedback and a training workflow, rather than making an
unidentified uncalibrated arm ready by changing the model alone. No MoveIt or
LeRobot dependency was installed and no arm policy was trained in this pass.

Before physical fetch, also validate planning/replanning with live LiDAR/odometry,
carried-payload footprint and stopping behaviour, live object grounding and the
full Ear+SLM+CV+RL/MPC load. The earlier three-module load test does not cover that
expanded workload. Camera freshness acceptance remains open.
