"""
Dynamic, deterministic, time-optimal 3D collision-aware motion planner for ATLAS-6R.

Zero external dependencies (Python standard library only). Reads obstacle and
workspace geometry dynamically from `scanEnvironment()`, models exact ATLAS-6R
trapezoidal joint timing + command overhead, and verifies every configuration
and swept joint segment with `solveIK` + `checkCollision` before moving.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

Vec3 = List[float]
Joints = List[float]

# Verified ATLAS-6R joint speed/accel limits & command overhead (packages/robot-model/index.js)
JOINT_MAX_VEL = (2.2, 2.0, 2.4, 3.2, 3.2, 4.0)
JOINT_MAX_ACC = (5.5, 5.0, 6.0, 8.0, 8.0, 10.0)
MOVE_COMMAND_OVERHEAD = 0.15


def joint_l1_distance(q_a: Sequence[float], q_b: Sequence[float]) -> float:
    return sum(abs(a - b) for a, b in zip(q_a, q_b))


def estimate_move_time(q_a: Sequence[float], q_b: Sequence[float], speed_scale: float = 1.0) -> float:
    """Exact synchronized trapezoidal move duration + 0.15s dispatch overhead."""
    max_t = 0.0
    for i in range(6):
        dq = abs(q_b[i] - q_a[i])
        if dq < 1e-9:
            continue
        v_max = JOINT_MAX_VEL[i] * speed_scale
        a_max = JOINT_MAX_ACC[i] * speed_scale
        d_accel = (v_max * v_max) / a_max
        if dq <= d_accel:
            t = 2.0 * math.sqrt(dq / a_max)
        else:
            t = (dq / v_max) + (v_max / a_max)
        if t > max_t:
            max_t = t
    return max_t + MOVE_COMMAND_OVERHEAD


def path_cost(chain: Sequence[Joints], speed_scale: float = 1.0) -> float:
    """Primary objective: simulated execution time (s); secondary tie-breaker: joint travel."""
    total_time = 0.0
    total_joint = 0.0
    for i in range(len(chain) - 1):
        total_time += estimate_move_time(chain[i], chain[i + 1], speed_scale)
        total_joint += joint_l1_distance(chain[i], chain[i + 1])
    return total_time + 0.015 * total_joint


def vec3_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _wrap_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


def _angle_lerp(a: float, b: float, u: float) -> float:
    diff = _wrap_angle(b - a)
    return _wrap_angle(a + diff * u)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _obstacle_bounds(obs: Dict[str, Any]) -> Dict[str, float]:
    pos = obs["position"]
    if obs.get("type") == "cylinder":
        r = float(obs["radius"])
        h = float(obs["height"])
        return {
            "cx": float(pos[0]),
            "cy": float(pos[1]),
            "cz": float(pos[2]),
            "rx": r,
            "ry": r,
            "top_z": float(pos[2]) + 0.5 * h,
            "bot_z": float(pos[2]) - 0.5 * h,
            "r_base": math.hypot(pos[0], pos[1]),
            "r_extent": r,
        }
    size = obs.get("size", [0.1, 0.1, 0.1])
    yaw = float(obs.get("yaw", 0.0))
    hx, hy, hz = 0.5 * float(size[0]), 0.5 * float(size[1]), 0.5 * float(size[2])
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    rx = hx * c + hy * s
    ry = hx * s + hy * c
    return {
        "cx": float(pos[0]),
        "cy": float(pos[1]),
        "cz": float(pos[2]),
        "rx": rx,
        "ry": ry,
        "top_z": float(pos[2]) + hz,
        "bot_z": float(pos[2]) - hz,
        "r_base": math.hypot(pos[0], pos[1]),
        "r_extent": math.hypot(hx, hy),
    }


def solve_safe_ik_candidates(
    client: Any,
    position: Sequence[float],
    yaw: float,
    seed_joints: Sequence[float],
    safety_margin: float = 0.0,
) -> List[Joints]:
    """Return all collision-free IK joint solutions sorted closest to seed_joints."""
    res = client.solve_ik(
        {"position": [float(position[0]), float(position[1]), float(position[2])], "yaw": float(yaw)},
        {"seedJoints": list(seed_joints)},
    )
    if not res.get("ok"):
        return []

    solutions = res["data"].get("allSolutions") or [{"joints": res["data"]["joints"]}]
    valid: List[Joints] = []
    opts = {"safetyMargin": safety_margin} if safety_margin > 0.0 else {}
    for sol in solutions:
        q = sol["joints"]
        chk = client.check_collision(q, opts)
        if chk.get("ok") and not chk["data"]["colliding"]:
            valid.append(q)
    return valid


def solve_safe_ik(
    client: Any,
    position: Sequence[float],
    yaw: float,
    seed_joints: Sequence[float],
    safety_margin: float = 0.0,
) -> Optional[Joints]:
    """Return the closest collision-free IK solution to seed_joints, or None."""
    candidates = solve_safe_ik_candidates(client, position, yaw, seed_joints, safety_margin)
    return candidates[0] if candidates else None


def is_segment_clear(
    client: Any,
    q_from: Sequence[float],
    q_to: Sequence[float],
    safety_margin: float = 0.0,
) -> bool:
    """Check whether the swept joint-space segment from q_from to q_to is collision-free."""
    opts = {"safetyMargin": safety_margin} if safety_margin > 0.0 else {}
    chk = client.check_collision(
        {"fromJoints": list(q_from), "toJoints": list(q_to)},
        opts,
    )
    return bool(chk.get("ok") and not chk["data"]["colliding"])


def _shortcut_joint_path(
    client: Any,
    path: List[Joints],
    safety_margin: float,
) -> List[Joints]:
    """Deterministically remove redundant intermediate waypoints if direct segments are clear."""
    if len(path) <= 2:
        return path
    simplified = [path[0]]
    idx = 0
    while idx < len(path) - 1:
        next_idx = idx + 1
        for candidate_idx in range(len(path) - 1, idx + 1, -1):
            if is_segment_clear(client, path[idx], path[candidate_idx], safety_margin):
                next_idx = candidate_idx
                break
        simplified.append(path[next_idx])
        idx = next_idx
    return simplified


def _evaluate_waypoint_chain(
    client: Any,
    start_joints: Joints,
    goal_joints_list: List[Joints],
    waypoint_poses: List[Tuple[Vec3, float]],
    safety_margin: float,
    speed_scale: float,
) -> Optional[Tuple[float, List[Joints]]]:
    """
    Validate a sequence of Cartesian intermediate waypoints from start_joints to
    any valid goal joint configuration. Returns (time_cost, full_joint_path).
    """
    chain: List[Joints] = [start_joints]
    prev_q = start_joints

    for wp_pos, wp_yaw in waypoint_poses:
        candidates = solve_safe_ik_candidates(client, wp_pos, wp_yaw, prev_q, safety_margin)
        chosen: Optional[Joints] = None
        for q_cand in candidates:
            if is_segment_clear(client, prev_q, q_cand, safety_margin):
                chosen = q_cand
                break
        if chosen is None:
            return None
        chain.append(chosen)
        prev_q = chosen

    best_goal: Optional[Joints] = None
    best_goal_cost = float("inf")
    for q_goal in goal_joints_list:
        c = estimate_move_time(prev_q, q_goal, speed_scale) + 0.015 * joint_l1_distance(prev_q, q_goal)
        if c < best_goal_cost and is_segment_clear(client, prev_q, q_goal, safety_margin):
            best_goal = q_goal
            best_goal_cost = c

    if best_goal is None:
        return None

    chain.append(best_goal)
    return path_cost(chain, speed_scale), chain


def _dedup_floats(values: Sequence[float], tol: float = 0.025) -> List[float]:
    out: List[float] = []
    for v in values:
        if all(abs(v - prev) > tol for prev in out):
            out.append(v)
    return out


def _generate_candidate_routes(
    start_pos: Vec3,
    goal_pos: Vec3,
    start_yaw: float,
    goal_yaw: float,
    env: Dict[str, Any],
) -> Tuple[List[List[Tuple[Vec3, float]]], List[List[Tuple[Vec3, float]]]]:
    """
    Generate deterministic, obstacle-derived 1-waypoint and 2-waypoint Cartesian
    detour routes, explicitly supporting:
      - Mid-height corridors between lower baffles and overhead ducts
      - Low-clearance overhead arches above central barriers
      - Inner and outer radial bypasses around tall pillars and inner racks
    Returns (one_wp_routes, two_wp_routes) so faster 1-waypoint solutions are
    globally compared before incurring extra 2-waypoint command overhead.
    """
    ws = env["workspace"]
    obstacles = [_obstacle_bounds(o) for o in env.get("obstacles", [])]

    z_min_safe = max(float(ws["zMin"]) + 0.12, min(start_pos[2], goal_pos[2]) + 0.04)
    z_max_safe = float(ws["zMax"]) - 0.14

    r_start = math.hypot(start_pos[0], start_pos[1])
    r_goal = math.hypot(goal_pos[0], goal_pos[1])
    r_avg = 0.5 * (r_start + r_goal)
    th_start = math.atan2(start_pos[1], start_pos[0])
    th_goal = math.atan2(goal_pos[1], goal_pos[0])
    th_mid = _angle_lerp(th_start, th_goal, 0.5)
    th_q1 = _angle_lerp(th_start, th_goal, 0.30)
    th_q3 = _angle_lerp(th_start, th_goal, 0.70)
    yaw_mid = _angle_lerp(start_yaw, goal_yaw, 0.5)

    mid_x = 0.5 * (start_pos[0] + goal_pos[0])
    mid_y = 0.5 * (start_pos[1] + goal_pos[1])

    def in_ws(p: Vec3) -> bool:
        r = math.hypot(p[0], p[1])
        return (
            ws["xMin"] + 0.08 <= p[0] <= ws["xMax"] - 0.08
            and ws["yMin"] + 0.08 <= p[1] <= ws["yMax"] - 0.08
            and z_min_safe <= p[2] <= z_max_safe
            and 0.18 <= r <= 0.72
        )

    # Dynamically derive candidate heights from EVERY obstacle's top & bottom (catches mid-corridors!)
    raw_zs: List[float] = []
    for o in obstacles:
        if o["top_z"] + 0.09 <= z_max_safe:
            raw_zs.append(o["top_z"] + 0.09)
        if o["top_z"] + 0.15 <= z_max_safe:
            raw_zs.append(o["top_z"] + 0.15)
        if o["bot_z"] - 0.14 >= z_min_safe:
            raw_zs.append(o["bot_z"] - 0.14)
    # Pairwise midpoints between obstacle tops and overhead obstacle bottoms
    for o_low in obstacles:
        for o_hi in obstacles:
            if o_hi["bot_z"] - o_low["top_z"] >= 0.18:
                raw_zs.append(0.5 * (o_low["top_z"] + o_hi["bot_z"]))
    raw_zs.extend([0.22, 0.34, 0.44, 0.54, 0.66, 0.78])
    z_levels = _dedup_floats(
        sorted(_clamp(z, z_min_safe, z_max_safe) for z in raw_zs),
        tol=0.04,
    )

    # Dynamically derive radial bands: direct average, inner bypasses, outer bypasses
    raw_rs: List[float] = [r_avg]
    for o in obstacles:
        r_in = o["r_base"] - o["r_extent"] - 0.12
        r_out = o["r_base"] + o["r_extent"] + 0.12
        if 0.20 <= r_in <= 0.70:
            raw_rs.append(r_in)
        if 0.20 <= r_out <= 0.70:
            raw_rs.append(r_out)
    raw_rs.extend([0.26, 0.34, 0.42, 0.54, 0.62, 0.68])
    r_levels = _dedup_floats(raw_rs, tol=0.045)

    one_wp: List[List[Tuple[Vec3, float]]] = []
    two_wp: List[List[Tuple[Vec3, float]]] = []

    # 1-waypoint Cartesian midpoints across heights at direct mid_xy first
    for zh in z_levels:
        p_mid = [mid_x, mid_y, zh]
        if in_ws(p_mid):
            one_wp.append([(p_mid, yaw_mid)])

    # 1-waypoint polar midpoints across derived radial bands & low-to-mid heights
    polar_zs = _dedup_floats([z_min_safe + 0.06, 0.24, 0.38, 0.52] + z_levels[:3], tol=0.06)
    for r in r_levels:
        for bz in polar_zs:
            p_mid = [r * math.cos(th_mid), r * math.sin(th_mid), bz]
            if in_ws(p_mid):
                one_wp.append([(p_mid, yaw_mid)])

    # 2-waypoint overhead arches (fallback if 1-waypoint arch clips wide/tall walls)
    for zh in z_levels:
        p1 = [start_pos[0], start_pos[1], zh]
        p2 = [goal_pos[0], goal_pos[1], zh]
        if in_ws(p1) and in_ws(p2):
            two_wp.append([(p1, start_yaw), (p2, goal_yaw)])

    # 2-waypoint radial arcs (fallback for wide inner/outer obstructions)
    for r in r_levels:
        for bz in polar_zs[:3]:
            p_q1 = [r * math.cos(th_q1), r * math.sin(th_q1), bz]
            p_q3 = [r * math.cos(th_q3), r * math.sin(th_q3), bz]
            if in_ws(p_q1) and in_ws(p_q3):
                two_wp.append([(p_q1, start_yaw), (p_q3, goal_yaw)])

    return one_wp, two_wp


def _astar_cylindrical_search(
    client: Any,
    start_joints: Joints,
    start_pos: Vec3,
    goal_joints_list: List[Joints],
    goal_pos: Vec3,
    start_yaw: float,
    goal_yaw: float,
    env: Dict[str, Any],
    safety_margin: float,
    max_expansions: int = 160,
) -> Optional[List[Joints]]:
    """
    Deterministic cylindrical-grid A* fallback for arbitrary multi-obstacle layouts.
    Uses lazy IK + swept collision evaluation with per-node caching.
    """
    ws = env["workspace"]
    th_start = math.atan2(start_pos[1], start_pos[0])
    th_goal = math.atan2(goal_pos[1], goal_pos[0])
    th_diff = _wrap_angle(th_goal - th_start)

    r_vals = [0.22, 0.34, 0.46, 0.58, 0.67]
    n_th = 7
    th_vals = [_wrap_angle(th_start + th_diff * (i / (n_th - 1))) for i in range(n_th)]
    z_max_safe = min(0.88, float(ws["zMax"]) - 0.16)
    z_vals = [z for z in (0.20, 0.36, 0.52, 0.68, 0.84) if z <= z_max_safe]

    nodes: Dict[Tuple[int, int, int], Vec3] = {}
    for ir, r in enumerate(r_vals):
        for ith, th in enumerate(th_vals):
            x = r * math.cos(th)
            y = r * math.sin(th)
            if not (ws["xMin"] + 0.08 <= x <= ws["xMax"] - 0.08 and ws["yMin"] + 0.08 <= y <= ws["yMax"] - 0.08):
                continue
            for iz, z in enumerate(z_vals):
                nodes[(ir, ith, iz)] = [x, y, z]

    node_joints: Dict[Tuple[int, int, int], Optional[Joints]] = {}

    def get_node_q(key: Tuple[int, int, int], seed: Joints) -> Optional[Joints]:
        if key in node_joints:
            return node_joints[key]
        p = nodes[key]
        u_th = key[1] / max(1, n_th - 1)
        yaw = _angle_lerp(start_yaw, goal_yaw, u_th)
        q = solve_safe_ik(client, p, yaw, seed, safety_margin)
        node_joints[key] = q
        return q

    START_KEY = (-1, -1, -1)
    sorted_by_start = sorted(nodes.keys(), key=lambda k: vec3_dist(nodes[k], start_pos))[:8]
    sorted_by_goal = set(sorted(nodes.keys(), key=lambda k: vec3_dist(nodes[k], goal_pos))[:8])

    g_score: Dict[Tuple[int, int, int], float] = {START_KEY: 0.0}
    came_from: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
    q_at_node: Dict[Tuple[int, int, int], Joints] = {START_KEY: start_joints}

    pq: List[Tuple[float, int, Tuple[int, int, int]]] = []
    counter = 0
    heapq.heappush(pq, (vec3_dist(start_pos, goal_pos), counter, START_KEY))
    closed: set = set()
    expansions = 0

    neighbor_offsets = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (0, 1, 1), (0, 1, -1),
        (1, 1, 0), (-1, 1, 0),
    ]

    while pq and expansions < max_expansions:
        _, _, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        closed.add(cur)
        expansions += 1

        cur_q = q_at_node[cur]
        cur_p = start_pos if cur == START_KEY else nodes[cur]

        if cur != START_KEY and (cur in sorted_by_goal or vec3_dist(cur_p, goal_pos) < 0.35):
            for q_goal in goal_joints_list:
                if is_segment_clear(client, cur_q, q_goal, safety_margin):
                    path = [q_goal]
                    k = cur
                    while k in came_from:
                        path.append(q_at_node[k])
                        k = came_from[k]
                    path.append(start_joints)
                    path.reverse()
                    return _shortcut_joint_path(client, path, safety_margin)

        if cur == START_KEY:
            neighbors = sorted_by_start
        else:
            ir, ith, iz = cur
            neighbors = []
            for dr, dth, dz in neighbor_offsets:
                nk = (ir + dr, ith + dth, iz + dz)
                if nk in nodes and nk not in closed:
                    neighbors.append(nk)

        for nk in neighbors:
            nq = get_node_q(nk, cur_q)
            if nq is None:
                continue
            step_cost = vec3_dist(cur_p, nodes[nk])
            tentative_g = g_score[cur] + step_cost
            if tentative_g >= g_score.get(nk, float("inf")):
                continue
            if not is_segment_clear(client, cur_q, nq, safety_margin):
                continue
            g_score[nk] = tentative_g
            came_from[nk] = cur
            q_at_node[nk] = nq
            counter += 1
            f = tentative_g + vec3_dist(nodes[nk], goal_pos)
            heapq.heappush(pq, (f, counter, nk))

    return None


def plan_joint_path(
    client: Any,
    start_joints: Joints,
    goal_pos: Vec3,
    goal_yaw: float,
    env: Dict[str, Any],
    preferred_margin: float = 0.005,
    endpoint_margin: float = 0.0,
    speed_scale: float = 1.0,
) -> List[Joints]:
    """
    Plan a time-optimal, collision-free joint-space path from start_joints to (goal_pos, goal_yaw).
    Evaluates:
      1. Direct swept segment (0 intermediate waypoints)
      2. All obstacle-derived 1-waypoint routes (picks globally lowest time cost)
      3. Obstacle-derived 2-waypoint routes (picks lowest time cost)
      4. Deterministic cylindrical-grid A* fallback
    Returns a list of joint waypoints excluding start_joints and ending at the goal.
    """
    start_fk = client.compute_fk(start_joints)["data"]
    start_pos = start_fk["tcp"]["position"]
    start_rot = start_fk["tcp"]["orientation"]["rotationMatrix"]
    start_yaw = math.atan2(-start_rot[1][0], -start_rot[0][0])

    margins = _dedup_floats([preferred_margin, 0.002, 0.0], tol=0.0005)
    for margin in margins:
        goal_m = min(margin, endpoint_margin)
        goal_candidates = solve_safe_ik_candidates(client, goal_pos, goal_yaw, start_joints, goal_m)
        if not goal_candidates:
            continue

        # Stage 1: Direct segment check (fastest & shortest possible path)
        best_direct: Optional[Joints] = None
        best_direct_cost = float("inf")
        for q_goal in goal_candidates:
            if is_segment_clear(client, start_joints, q_goal, goal_m):
                c = path_cost([start_joints, q_goal], speed_scale)
                if c < best_direct_cost:
                    best_direct_cost = c
                    best_direct = q_goal
        if best_direct is not None:
            return [best_direct]

        # Stage 2A: Compare ALL 1-waypoint candidates to find globally lowest-time single-turn detour
        one_wp, two_wp = _generate_candidate_routes(start_pos, goal_pos, start_yaw, goal_yaw, env)
        best_cost = float("inf")
        best_chain: Optional[List[Joints]] = None

        for route in one_wp:
            result = _evaluate_waypoint_chain(
                client, start_joints, goal_candidates, route, margin, speed_scale
            )
            if result is not None and result[0] < best_cost:
                best_cost, best_chain = result

        if best_chain is not None:
            short = _shortcut_joint_path(client, best_chain, margin)
            return short[1:]

        # Stage 2B: Fallback to 2-waypoint arches/arcs if no 1-waypoint route clears obstacles
        valid_2wp = 0
        for route in two_wp:
            result = _evaluate_waypoint_chain(
                client, start_joints, goal_candidates, route, margin, speed_scale
            )
            if result is not None:
                valid_2wp += 1
                if result[0] < best_cost:
                    best_cost, best_chain = result
                if valid_2wp >= 6:
                    break

        if best_chain is not None:
            short = _shortcut_joint_path(client, best_chain, margin)
            return short[1:]

        # Stage 3: Deterministic cylindrical-grid A* fallback
        astar_path = _astar_cylindrical_search(
            client,
            start_joints,
            start_pos,
            goal_candidates,
            goal_pos,
            start_yaw,
            goal_yaw,
            env,
            margin,
        )
        if astar_path is not None:
            return astar_path[1:]

    raise RuntimeError(
        f"No collision-free path found from {start_pos} to {goal_pos} (yaw={goal_yaw:.3f})."
    )
