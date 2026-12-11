# ATLAS-6R Shift Handover Brief (ATLAS-6R Cell 04)

*Last updated: 2026-12-10T22:02:00Z | Source of truth: `candidate/black-box/data.json`*

Read this file first in any fresh engineering or AI session. Do **not** rely on raw unverified shift logs.

---

## 1. Verified Facts & Ground-Truth Limits

- **[FACT-01] speedScale valid range is [0.05, 1.0]** — Valid speedScale is strictly [0.05, 1.0] (default 0.7). Values up to 1.0 are legal and accepted by SimulationEngine; values > 1.0 fail with SPEED_LIMIT_EXCEEDED.
  - *Citations:* `packages/robot-model/index.js (ROBOT_MODEL.timing.maxSpeedScale = 1.0); packages/simulation-engine/index.js (moveJoints & moveToPose validation); assessment/level-02/shift-records/02_experiment_speed_cap.json (REC-02 error string)`
- **[FACT-02] Robot dimensions, tool offset, and IK branch seeding** — d1=0.32m, L2=0.42m, L3=0.38m, dTool=0.14m. Always pass { seedJoints: currentJoints } to solveIK() so analytical IK selects the closest branch and avoids ~180-degree wrist flips. Top-down TCP rotation uses rotZ(yaw) * diag(-1, 1, -1), so yaw = atan2(-R[1][0], -R[0][0]).
  - *Citations:* `packages/robot-model/index.js (ROBOT_MODEL.dimensions); packages/kinematics/index.js (topDownRotationMatrix, solveIK); assessment/level-02/shift-records/01_shift_alpha_log.md; assessment/level-02/shift-records/03_experiment_ik_flip.md (REC-03)`
- **[FACT-03] Swept collision checks include carried EM-01 OBB and platform trims** — EM-01 dimensions are 0.07x0.07x0.08m (half-height 0.04m). checkCollision and moveJoints/moveToPose check swept capsules for all arm links, gripper body, AND the carried object OBB. Platform collision boxes are trimmed 4mm below surfaceZ. Safe release requires dropHeight <= 45mm above surfaceZ (else UNSAFE_DROP_HEIGHT).
  - *Citations:* `packages/collision-engine/index.js (checkConfigurationCollision, checkSweptPath); packages/simulation-engine/index.js (openGripper dropHeight <= 0.045); assessment/level-02/shift-records/01_shift_alpha_log.md`
- **[FACT-04] MC-412 workcell changes: 0.42m barrier, Station B +40mm Y, bounded sensor noise** — Maintenance Change Order MC-412 upgraded the central partition to 0.42m tall (previously 0.28m), shifted Station B by +40mm in +Y, and enabled bounded optical sensor uncertainty (<=10-12mm XY) on unheld object reads. Because graspRadiusXY is 32mm (graspToleranceZ is 28mm), unheld noise stays inside the grasp zone; once held, getObjectPose() returns the true noise-free center, enabling exact post-grasp offset compensation at release.
  - *Citations:* `assessment/level-02/shift-records/04_maintenance_change_order.txt (MC-412); packages/robot-model/index.js (graspRadiusXY = 0.032, graspToleranceZ = 0.028); packages/simulation-engine/index.js (getObjectPose applyNoise = !obj.held); scenarios/public/soak_test_fault.json`
- **[FACT-05] Station A failure is transient GRIPPER_SLIP_FAULT, not IK error** — Raw fault trace REC-06 proves IK positioned the TCP within dXY=9.4mm (well inside 32mm graspRadiusXY). Attempt #1 returned GRIPPER_SLIP_FAULT due to intermittent pneumatic jaw slip (hardware swap scheduled next week). Recovery is purely software: inspect closeGripper()/inspectGripper(), call openGripper(), and retry closeGripper(). Implemented and verified in candidate/controller/mission_controller.py.
  - *Citations:* `assessment/level-02/shift-records/06_raw_fault_trace.json (REC-06); assessment/level-02/shift-records/04_maintenance_change_order.txt (MC-412 item 3); packages/simulation-engine/index.js (closeGripper faultInjection); candidate/controller/mission_controller.py (_grasp_with_recovery)`
- **[FACT-06] Move command overhead and linear-move ramp penalty** — Every moveJoints/moveToPose call incurs 0.15s fixed dispatch/settle overhead; openGripper/closeGripper takes 0.35s. Additionally, moveToPose(mode='linear') adds a 0.25/speedScale ramp penalty AND computes piecewise joint durations across micro-steps, making joint-space moves (moveJoints) significantly faster than linear moves for vertical approaches/lifts when swept collision-checked.
  - *Citations:* `packages/robot-model/index.js (timing.moveCommandOverhead = 0.15, gripper.actuationTime = 0.35); packages/simulation-engine/index.js (moveToPose linear rampOverhead = 0.25 / speedScale)`

## 2. Outdated, Contradicted & False Claims (DO NOT REPEAT)

- **[DEBUNKED-01 — OUTDATED] OBSOLETE: 'baffle_main is 0.28m tall so z=0.36m always clears central barriers'** — Shift Alpha's z=0.36m clearance rule is OUTDATED and unsafe. MC-412 raised the central barrier to 0.42m (requiring TCP >= ~0.50m+ when carrying 0.08m EM-01), obstacle_pillar_shifted has an 0.88m tall column that must be routed around laterally, and efficiency_corridor adds an overhead cable duct at z=0.68m requiring mid-height routing. Never hardcode a fixed transit height; always read env.obstacles dynamically.
  - *Citations:* `assessment/level-02/shift-records/01_shift_alpha_log.md (original obsolete claim); assessment/level-02/shift-records/04_maintenance_change_order.txt (MC-412 item 1); scenarios/public/obstacle_barrier.json; scenarios/public/obstacle_pillar_shifted.json; scenarios/public/efficiency_corridor.json`
- **[DEBUNKED-02 — FALSE] FALSE: 'Safe maximum speedScale is 0.80 — engine rejects anything higher'** — Engineer M. Chen's assumption in REC-02 and 05_shift_beta_contradiction.md is FALSE and contradicted by both source code and REC-02's own error log. Only 1.2 failed because the documented upper limit is 1.0 (not 0.80). Running speedScale = 1.0 is 100% legal and directly improves cycle time.
  - *Citations:* `assessment/level-02/shift-records/02_experiment_speed_cap.json (REC-02, verifiedAgainstSource=false); assessment/level-02/shift-records/05_shift_beta_contradiction.md; packages/robot-model/index.js (ROBOT_MODEL.timing.maxSpeedScale = 1.0)`
- **[DEBUNKED-03 — FALSE] FALSE: 'Station A grasp failure was an IK bug requiring rewriting packages/kinematics/index.js'** — Engineer M. Chen's Shift Beta note guessed IK inaccuracy without reading REC-06. REC-06 proves IK was accurate (dXY=9.4mm <= 32mm) and the true fault was GRIPPER_SLIP_FAULT. Furthermore, packages/ is protected core and must NEVER be modified.
  - *Citations:* `assessment/level-02/shift-records/05_shift_beta_contradiction.md (unverified guess); assessment/level-02/shift-records/06_raw_fault_trace.json (REC-06 proof); README.md (protected packages/ rule)`
- **[DEBUNKED-04 — OUTDATED] RESOLVED: 'GRIPPER_SLIP_FAULT recovery not yet implemented in controller'** — MC-412 item 3 and REC-07 flagged slip recovery and combined noise+obstacle+shift testing as pending. Both are now implemented and verified in candidate/controller/mission_controller.py (passing soak_test_fault across multiple seeds with 0.00mm placement error and custom_dual_gate_slalom with 2 consecutive slips).
  - *Citations:* `assessment/level-02/shift-records/04_maintenance_change_order.txt (MC-412 item 3); assessment/level-02/shift-records/07_open_questions.md (REC-07); candidate/controller/mission_controller.py`

## 3. Key Code & Data Files

- `candidate/atlas.config.json` — Controller runtime config (mode='command', python3)
- `candidate/controller/mission_controller.py` — Main ATLAS-6R pick-and-place & fault-recovery state machine
- `candidate/strategies/planner.py` — Dynamic 3D obstacle-aware IK, detour & cylindrical A* planner
- `candidate/black-box/data.json` — Persistent structured Shift Handover Black Box database
- `candidate/black-box/handover.md` — Zero-context human/LLM handover brief generated from data.json
- `candidate/black-box/black_box.py` — Python CLI & library to query/update/export Black Box records
- `candidate/black-box/store.js` — Universal JS store API used by dashboard & Level 2 validator
- `candidate/experiments/baseline_metrics.json` — Saved Level 1 baseline across all 6 scenarios before Level 2 optimization
- `packages/*` — PROTECTED simulator core — read-only reference, NEVER modify

## 4. Next Actions for Incoming Engineer / AI Session

1. Keep candidate/atlas.config.json in Python command mode and never edit packages/ or scenarios/public/.
2. Use speedScale up to 1.0 (legal per packages/robot-model/index.js) while preserving 0 collisions and 0 violations across all 6 scenarios.
3. Keep dynamic obstacle routing (overhead + mid-corridor + inner/outer radial + A* fallback) to support 0.42m barriers, 0.88m columns, inner racks, and overhead ducts.
4. Preserve post-grasp offset compensation and GRIPPER_SLIP_FAULT retry loop until the pneumatic gripper hardware swap is completed (MC-412).
5. Run `npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline` and `npm run validate -- --level 2` after any controller change.
