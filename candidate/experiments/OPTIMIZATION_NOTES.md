# Level 2 Efficiency Optimization Notes

## Baseline Captured Before Optimization
Saved to `candidate/experiments/baseline_metrics.json` across all 6 scenarios (`--runs 2`, 12/12 PASS, 0 collisions):
- **Aggregate Baseline:** `avgTime = 6.4243 s`, `avgJoint = 10.4390 rad`, `avgPath = 2.0848 m`, `avgCmds = 9.50`

## Bottlenecks Diagnosed & Hypotheses
1. **Sub-maximal speedScale (`0.75–0.90` vs legal `1.0`):** `packages/robot-model/index.js` confirms `maxSpeedScale = 1.0` (contradicting Shift Beta's unverified `0.80` claim in `REC-02`). Raising `speedScale` to `1.0` via `black_box.get_verified_limits()` reduces trapezoidal motion time legally.
2. **Linear-move ramp penalty & mandatory intermediate pre-pick/lift/pre-place/retract moves:** Every move command adds `0.15 s` dispatch overhead, and `moveToPose(mode='linear')` adds an extra `0.25 / speedScale` ramp penalty plus piecewise micro-step durations. Replacing forced vertical linear segments with swept-collision-checked joint-space moves (`plan_joint_path`) and removing the redundant post-release retract move cuts command count and idle ramp overhead.
3. **Suboptimal overhead detour bias in `efficiency_corridor`:** Level 1's planner prioritized `max_obs_top + clearance` and exited early after 4 valid routes, causing it to fly *over* the `0.74 m` overhead cable duct (`12.76 rad` joint travel) instead of threading the open mid-height corridor (`0.28 m < z < 0.62 m`). Switching the planner objective to exact trapezoidal `simTime + 0.015 * joint_L1`, adding obstacle top/bottom gap heights, and globally comparing all 1-waypoint detours before 2-waypoint fallbacks finds much shorter, faster routes dynamically.
4. **Unnecessary J6 wrist rotation on rotated square modules:** Wrapping grasp yaw modulo `π/2` for symmetric `0.07 × 0.07 m` modules aligns jaws flush to flat faces while minimizing wrist travel.

## Before vs After Benchmark Results (`--runs 2`, 12/12 PASS, 0 Collisions)

| Scenario | Baseline Time | Optimized Time | Baseline Joint | Optimized Joint | Baseline Cmds | Optimized Cmds |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 5.4504 s | **2.8945 s** (-46.9%) | 7.3507 rad | **5.9139 rad** | 8 | **4** |
| `obstacle_barrier` | 6.0110 s | **3.4266 s** (-43.0%) | 10.0574 rad | **8.4062 rad** | 9 | **5** |
| `obstacle_pillar_shifted` | 6.8032 s | **4.0371 s** (-40.7%) | 10.8263 rad | **9.5154 rad** | 10 | **6** |
| `obstacle_inner_block` | 6.0404 s | **5.0990 s** (-15.6%) | 10.6120 rad | **8.9395 rad** | 9 | **7** |
| `efficiency_corridor` | 6.4693 s | **3.9257 s** (-39.3%) | 12.7595 rad | **7.2162 rad** (-43.4%) | 9 | **6** |
| `soak_test_fault` | 7.7715 s | **4.1502 s** (-46.6%) | 11.0281 rad | **9.2752 rad** | 12 | **7** |
| **Aggregate (6 scenarios)** | **6.4243 s** | **3.9222 s (-38.95%)** | **10.4390 rad** | **8.2111 rad (-21.34%)** | **9.50** | **5.83 (-38.63%)** |

All 6 public scenarios plus `custom_dual_gate_slalom` (`6.0383 s`, `0.00 mm` dXY) pass with **0 collisions**, **0 constraint violations**, and **`0.0 mm` placement error**.

## Trade-Offs Accepted
- **Transit safety margin tightened from `8 mm` to `5 mm`** (and `0 mm` at platform pick/release endpoints) and **direct joint-space approaches** used instead of pure vertical Cartesian descents; swept collision checking still guarantees zero physical contacts, though real hardware with higher unmodeled flex or tighter fixture walls around Station A/B would require restoring a short vertical lead-in.
- **Post-release retract omitted:** The robot finishes with the gripper open at release hover height (`8 mm` above resting center) rather than returning to a park height; any subsequent pick cycle must begin with a collision-checked lift/transit move.
