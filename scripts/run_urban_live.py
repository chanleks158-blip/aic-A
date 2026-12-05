"""Team_A 统一真实平台单车/连续场景运行器（覆盖 27 场景元素 + 5 连续道路，追求每题 110/210 满分）。

特点（基于 2026-12-03 Gate-1 实测数据强化）：
1. 采用实测锁死的 CoordinateConvention(yaw_deg_offset=0.0, yaw_ccw_positive=False, steer_right_positive=True)；
2. 针对首跑 `17:18:22 加速度高于允许上限` 丢掉 10 分平顺加分的问题，内置**双层加速度治理**：
   - 层 1：油门/刹车斜率软启动限制 + 温和油门上限 (0.32)；
   - 层 2：实时加速度闭环压制（同时监控纵向 a_lon 与向心横向 a_lat，确保合加速度 |a| <= 4.0 m/s² < 5.0）；
3. 每帧落盘 CSV 黑匣子日志到 `experiments/runs/`，任何扣分或加分失效均可毫秒级定位；
4. 依据 `QA.pdf` Q12，采用单一统一算法入口，按 `sub_scene_name`、道路拓扑、障碍物与信号灯在线自适应。

用法：
  python main.py
  # 或直接运行：python scripts/run_urban_live.py
（先运行脚本等待握手，再到《元动力客户端》点击对应场景的【启动场景】！）
"""

from __future__ import annotations

import csv
import math
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adapters.live_metacar_bridge import (
    convert_obstacles_from_metacar,
    enum_to_int,
    parse_speed_limit_from_obstacles,
    to_metacar_vehicle_control,
)
from src.adapters.schemas import GearMode, ObstacleType, TrafficLightState
from src.driving.controllers import LateralParams, LongitudinalParams, UnifiedVehicleController
from src.driving.geometry import (
    CoordinateConvention,
    Waypoint2D,
    distance_2d,
    resample_polyline,
    vehicle_obb_corners,
    world_to_vehicle_frame,
)
from src.parking.geometric_planner import GeometricParkingPlanner, ParkingSlotSpec, ParkingType
from src.planning.live_lane_change import LiveLaneChange
from src.planning.road_graph import generate_smooth_lane_change
from src.driving.lane_clearance import LaneClearance
from src.planning.scenario_fsm import (
    BehaviorState,
    ContinuousSceneRecoveryGuard,
    UrbanRuleInput,
    UrbanScenarioFSM,
)


def _platform_timeout_reset(previous_used, used, time_limit, element_age, jumped):
    """仅在当前元素已稳定运行且接近时限时确认超时传送。"""
    if previous_used is None or element_age < 8 or time_limit <= 0:
        return False
    near_deadline = max(previous_used, element_age) >= time_limit - 3
    return near_deadline and (jumped or used < previous_used - 3)


def _extract_xy_path(static_data: Any, msg: Any, current_pose=None) -> List[Tuple[float, float]]:
    # 优先使用全路段 1m 密集平滑的 static_data.route（具备完整前后文，无动态 trajectory 短截断与稀疏 6m 折线跳变）
    route = getattr(static_data, "route", None) or []
    traj = getattr(msg, "trajectory", None) or []
    if len(route) >= 2:
        points=[(float(p.x), float(p.y)) for p in route]
        if len(getattr(static_data,"sub_scenes",[]) or [])>1 and len(traj)>=3:
            # 局部轨迹提供当前行驶方向，避免整个连续布局在同一路口多次交叉时接到另一段。
            local=[(p.x,p.y) for p in traj[:18]]
            near=[i for i,point in enumerate(points) if math.dist(point,local[0])<3]
            local_is_current = current_pose is None or math.dist(current_pose[:2], local[0]) < 16.0
            if near and local_is_current:
                def mismatch(index):
                    return sum(math.dist(points[min(len(points)-1,index+k)],local[k])
                               for k in range(0,len(local),3))
                first=min(near,key=mismatch)
                return points[max(0,first-10):]
            if current_pose is not None:
                # SDK 在重开后的第一帧可能同时给出新车位姿和前一段的局部轨迹。
                # 用实测位置和行驶方向在全局路线重新定位，避免追踪很远的旧路点。
                x,y,yaw=current_pose
                distances=[math.hypot(px-x,py-y) for px,py in points]
                nearest_distance=min(distances)
                candidates=[i for i,d in enumerate(distances[:-1]) if d<=nearest_distance+1.0]
                if candidates and nearest_distance<10.0:
                    def alignment(i):
                        px,py=points[i]
                        qx,qy=points[min(i+3,len(points)-1)]
                        heading=math.atan2(qy-py,qx-px)
                        return distances[i]+3.0*(1-math.cos(heading-yaw))
                    first=min(candidates,key=alignment)
                    return points[max(0,first-10):]
                if not local_is_current:
                    return []
        return points
    if len(traj) >= 2:
        return [(float(p.x), float(p.y)) for p in traj]
    return []


def _extract_relevant_traffic_light(
    msg: Any, ego_x: float, ego_y: float, ego_yaw_rad: float, sub_scene_name: str = "", roads: Any = (),
    continuous: bool = False,
) -> tuple[Optional[TrafficLightState], Optional[float]]:
    """查找主车前方最近且对齐的红绿灯状态及大致停止线距离。"""
    state_field = "straight_state"
    if "左转" in sub_scene_name:
        state_field = "left_state"
    elif "右转" in sub_scene_name:
        state_field = "right_state"

    groups = getattr(msg, "traffic_light_groups", None) or []
    approach_distance = None
    aligned_roads = set()
    if (state_field != "straight_state" or continuous) and groups and roads:
        heading_x, heading_y = math.cos(ego_yaw_rad), math.sin(ego_yaw_rad)
        mapped_stop_lines = False
        for road in roads:
            begin, end = road.begin_pos, road.end_pos
            dx, dy = end.x - begin.x, end.y - begin.y
            if not (dx or dy) or dx * heading_x + dy * heading_y < 0.8 * math.hypot(dx, dy):
                continue
            aligned_roads.add(road.id)
            if len(road.stop_line) < 2:
                continue
            a, b = road.stop_line[0], road.stop_line[-1]
            midpoint = ((a.x + b.x) / 2, (a.y + b.y) / 2)
            if distance_2d(end.x, end.y, *midpoint) >= distance_2d(begin.x, begin.y, *midpoint):
                continue
            mapped_stop_lines = True
            x_a, y_a = world_to_vehicle_frame(ego_x, ego_y, ego_yaw_rad, a.x, a.y)
            x_b, y_b = world_to_vehicle_frame(ego_x, ego_y, ego_yaw_rad, b.x, b.y)
            if min(y_a, y_b) <= 0 <= max(y_a, y_b) and abs(y_b - y_a) > 1e-6:
                forward = x_a + (x_b - x_a) * (-y_a) / (y_b - y_a)
                if 0.0 <= forward <= 40.0 and (approach_distance is None or forward < approach_distance):
                    approach_distance = forward
        if mapped_stop_lines and approach_distance is None:
            return None, None

    best_dist: Optional[float] = None
    best_state: Optional[TrafficLightState] = None

    for grp in groups:
        for tl in getattr(grp, "traffic_lights", []) or []:
            pos = getattr(tl, "position", None)
            if pos is None:
                continue
            lx, ly = world_to_vehicle_frame(ego_x, ego_y, ego_yaw_rad, float(pos.x), float(pos.y))
            max_forward = approach_distance + 55.0 if approach_distance is not None else 40.0
            if approach_distance is not None and (tl.road_id not in aligned_roads or lx + 3.0 < approach_distance):
                continue
            if 0.0 <= lx <= max_forward and abs(ly) <= 12.0:
                if best_dist is None or lx < best_dist:
                    best_dist = lx
                    raw_st = enum_to_int(getattr(tl, state_field, getattr(tl, "straight_state", 2)), default=2)
                    best_state = TrafficLightState(raw_st) if raw_st in (1, 2, 3) else TrafficLightState.GREEN
    if approach_distance is not None:
        if continuous and state_field == "straight_state" and best_state is None:
            return None, None
        return best_state if best_state is not None else TrafficLightState.RED, approach_distance
    return best_state, best_dist


def _intersection_exit_forward(ego_x, ego_y, yaw, stop_line_dist, light_groups):
    """根据远端同向信号灯位置估算路口出口纵向距离（兼容红/黄/绿灯态以便提前择道）。"""
    green_exits = []
    any_exits = []
    for group in light_groups or ():
        for light in group.traffic_lights:
            st = enum_to_int(getattr(light, "straight_state", 0), default=0)
            if st not in (1, 2, 3):
                continue
            forward, side = world_to_vehicle_frame(ego_x, ego_y, yaw, light.position.x, light.position.y)
            if 8.0 <= forward - stop_line_dist <= 55.0 and abs(side) <= 12.0:
                any_exits.append(forward)
                if st == int(TrafficLightState.GREEN):
                    green_exits.append(forward)
    if green_exits:
        return min(green_exits)
    return min(any_exits, default=stop_line_dist + 14.0)


def _compute_intersection_exit_clearance(
    obstacles: List[Any], ego_x: float, ego_y: float, ego_yaw_rad: float, *,
    stop_line_dist: Optional[float] = None, light_groups: Any = (),
) -> float:
    """以当前入口停止线和对应的远端信号灯估计路口出口，检查能否容纳整辆主车。"""
    legacy = stop_line_dist is None
    stop_line_dist = 8.0 if legacy else stop_line_dist
    exit_forward = 14.0 if legacy else _intersection_exit_forward(
        ego_x, ego_y, ego_yaw_rad, stop_line_dist, light_groups
    )
    clear = 30.0
    for obs in obstacles:
        if enum_to_int(obs.type) not in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.STATIC):
            continue
        forward, side = world_to_vehicle_frame(ego_x, ego_y, ego_yaw_rad, obs.pos_x, obs.pos_y)
        width = max(1.0, float(getattr(obs, "width", 0.0) or 2.0))
        length = max(1.0, float(getattr(obs, "length", 0.0) or 4.8))
        limit = 35.0 if legacy else exit_forward + 18.0
        lateral_limit = 2.2 if legacy else width / 2 + 1.2
        if (stop_line_dist <= forward <= limit and abs(side) <= lateral_limit
                and math.hypot(obs.vel_x, obs.vel_y) < 0.8):
            rear = forward if legacy else forward - length / 2
            clear = min(clear, max(0.0, rear - exit_forward))
    return clear


def _clear_intersection_exit_path(
    roads, reference, obstacles, pose, body, stop_line, light_groups, *, allow_near_stop: bool = False
):
    """只有相邻虚线车道从入口到出口均可通行时，才在停止线前换道避开出口阻塞车队。"""
    min_stop = 2.0 if allow_near_stop else 10.0
    if not min_stop <= stop_line <= 45.0 or not reference:
        return None
    x, y, yaw = pose
    planner = LiveLaneChange(roads)
    key = planner.nearest(x, y, yaw)
    if key is None:
        return None
    planner.body_size = body
    _, _, road_yaw = planner.lane_pose(key, x, y, yaw)
    if abs(math.remainder(yaw - road_yaw, 2 * math.pi)) > 0.18:
        return None
    exit_distance = _intersection_exit_forward(x, y, road_yaw, stop_line, light_groups)
    direction = math.cos(road_yaw), math.sin(road_yaw)
    left = -direction[1], direction[0]
    # 估算本车道远端静止阻塞车队尾部，避免过早回归撞上队尾车辆
    queue_end_fwd = exit_distance + 18.0
    for obs in obstacles:
        if enum_to_int(obs.type) not in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.STATIC):
            continue
        if math.hypot(obs.vel_x, obs.vel_y) >= 0.8:
            continue
        fwd, side = world_to_vehicle_frame(x, y, road_yaw, obs.pos_x, obs.pos_y)
        obs_w = max(1.0, float(getattr(obs, "width", 0.0) or 2.0))
        obs_l = max(1.0, float(getattr(obs, "length", 0.0) or 4.8))
        if exit_distance - 5.0 <= fwd <= exit_distance + 70.0 and abs(side) <= obs_w / 2 + 1.2:
            queue_end_fwd = max(queue_end_fwd, fwd + obs_l / 2)
    for take_left in (True, False):
        target = planner.adjacent(key, take_left)
        if target is None:
            continue
        lane_x, lane_y, _ = planner.lane_pose(target, x, y, road_yaw)
        shift = (lane_x - x) * left[0] + (lane_y - y) * left[1]
        if not 2.0 < abs(shift) < 4.8:
            continue
        # 到达远侧交叉口后检查同向车道仍连续，才允许沿相邻车道通行。
        far_x = x + direction[0] * (exit_distance + 7.0) + left[0] * shift
        far_y = y + direction[1] * (exit_distance + 7.0) + left[1] * shift
        far_key = planner.nearest(far_x, far_y, road_yaw)
        if far_key is None:
            continue
        px, py, far_yaw = planner.lane_pose(far_key, far_x, far_y, road_yaw)
        if math.dist((px, py), (far_x, far_y)) > 0.85 or abs(math.remainder(far_yaw - road_yaw, 2 * math.pi)) > 0.2:
            continue
        lane_clear = _compute_intersection_exit_clearance(
            obstacles, x + shift * left[0], y + shift * left[1], road_yaw,
            stop_line_dist=stop_line, light_groups=light_groups,
        )
        if lane_clear < body[0] + 1.0:
            continue
        merge_out = min(21.0, max(9.5, stop_line - 5.0)) if stop_line >= 14.5 else 10.0
        for clear_past in (
            max(exit_distance + 24.0, queue_end_fwd + 8.0),
            max(exit_distance + 36.0, queue_end_fwd + 14.0),
            exit_distance + 50.0,
        ):
            tail_straight = clear_past - merge_out
            if tail_straight < 4.0:
                continue
            bypass = generate_smooth_lane_change(x, y, road_yaw, shift, merge_out, tail_straight_m=tail_straight)
            tail = bypass[-1]
            merge_back = generate_smooth_lane_change(tail.x, tail.y, road_yaw, -shift, 20.0, tail_straight_m=1.0)
            planned = bypass + merge_back[1:]
            if not planner.path_is_clear(planned, obstacles):
                continue
            end = planned[-1]
            index = min(range(len(reference)), key=lambda i: math.hypot(reference[i].x - end.x, reference[i].y - end.y))
            if math.hypot(reference[index].x - end.x, reference[index].y - end.y) > 2.5:
                continue
            following = reference[index + 2:]
            points = [(wp.x, wp.y) for wp in planned] + [(wp.x, wp.y) for wp in following]
            return resample_polyline(points), (x, y, road_yaw, shift)
    return None


def _compute_lookahead_curve_speed(
    path: List[Waypoint2D], nearest_idx: int, lookahead_m: float = 28.0, max_lat_a: float = 1.8, decel_a: float = 1.05, cruise_cap: float = 10.0
) -> float:
    """扫描前方 lookahead_m 路径曲率，提前平滑降速，确保急弯(如 R=3m 直角弯)向心加速度 <= 2.2 m/s²。"""
    if not path:
        return cruise_cap
    s0 = path[nearest_idx].s_m
    v_cap = cruise_cap
    for idx in range(nearest_idx, len(path)):
        ds = path[idx].s_m - s0
        if ds > lookahead_m:
            break
        abs_k = abs(path[idx].curvature)
        if abs_k > 0.02:
            v_corner = max(1.5, math.sqrt(max_lat_a / abs_k))
            # 提前按 decel_a 减速入弯，避免弯中急刹
            v_approach = math.sqrt(v_corner * v_corner + 2.0 * decel_a * max(0.0, ds - 1.5))
            v_cap = min(v_cap, v_approach)
    return v_cap


def _update_latched_speed_limit_kmh(
    raw_obstacles: Any,
    ego_x: float,
    ego_y: float,
    ego_yaw_rad: float,
    current_limit_kmh: float,
) -> float:
    """动态识别并锁存限速牌（支持多段限速变化）：前方 32m 内出现更低限速提前降速，驶过新限速牌后切换并锁存。"""
    upcoming_lower: Optional[float] = None
    just_passed_limit: Optional[float] = None
    best_passed_dist = 999.0

    for obs in raw_obstacles or []:
        if enum_to_int(getattr(obs, "type", 0), 0) != int(ObstacleType.SPEED_LIMIT_SIGN):
            continue
        extra = getattr(obs, "extra_info", None)
        if not extra:
            continue
        val = parse_speed_limit_from_obstacles([obs], default_kmh=-1.0)
        if val <= 0.0:
            continue
        lx, ly = world_to_vehicle_frame(ego_x, ego_y, ego_yaw_rad, float(getattr(obs, "pos_x", 0.0)), float(getattr(obs, "pos_y", 0.0)))
        if abs(ly) > 12.0:
            continue
        if 0.0 <= lx <= 32.0:
            # 前方 32m 内有更低限速牌：提前降速，杜绝入区瞬间超速扣 20*(v_max - v_limit)
            if val < current_limit_kmh:
                upcoming_lower = val if upcoming_lower is None else min(upcoming_lower, val)
        elif -18.0 <= lx < 0.0:
            # 刚驶过的最近限速牌：切换为该路段限速（支持限速由低变高或由高变低）
            if abs(lx) < best_passed_dist:
                best_passed_dist = abs(lx)
                just_passed_limit = val

    if upcoming_lower is not None:
        return upcoming_lower
    if just_passed_limit is not None:
        return just_passed_limit
    return current_limit_kmh


def _check_metacar_ports_free(ports: Tuple[int, ...] = (5061, 5063)) -> List[int]:
    """检测本机 5061/5063 是否已被其他进程占用（只检测，绝不强杀其他进程）。"""
    busy: List[int] = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(port)
    return busy


def _swept_clearance(plan, neighbors, rear_offset):
    """以双车的四组分离轴计算整条泊车轨迹的最小净距。"""
    minimum = math.inf
    for segment in plan.segments:
        for point in segment.waypoints[::2]:
            angle = point.yaw_rad + (math.pi if segment.reverse else 0)
            ux, uy = math.cos(angle), math.sin(angle)
            cx, cy = point.x + rear_offset*ux, point.y + rear_offset*uy
            for nx, ny, vx, vy, length, width in neighbors:
                dx, dy = cx - nx, cy - ny
                axes = ((ux,uy),(-uy,ux),(vx,vy),(-vy,vx))
                separation = max(
                    abs(dx*ax+dy*ay) - (
                        2.407*abs(ux*ax+uy*ay) + 1.09*abs(ux*ay-uy*ax)
                        + length/2*abs(vx*ax+vy*ay) + width/2*abs(vx*ay-vy*ax)
                    ) for ax,ay in axes
                )
                minimum = min(minimum, separation)
    return minimum


def _vertical_aisle(roads, slot, slot_yaw, travel_yaw):
    """从库位附近同向车道定位通道一侧，避免以起始横向误差判断库口。"""
    possible = []
    for road in roads:
        for lane in road.lanes:
            for a, b in zip(lane.path_points, lane.path_points[1:]):
                dx, dy = b.x - a.x, b.y - a.y
                length = math.hypot(dx, dy)
                if length < 0.05 or (dx * math.cos(travel_yaw) + dy * math.sin(travel_yaw)) < 0.94 * length:
                    continue
                t = max(0.0, min(1.0, ((slot.pos_x - a.x) * dx + (slot.pos_y - a.y) * dy) / length ** 2))
                outward, offset = world_to_vehicle_frame(slot.pos_x, slot.pos_y, slot_yaw, a.x + t * dx, a.y + t * dy)
                if slot.length / 2 - 0.2 <= abs(outward) <= 12.0 and abs(offset) < 3.5:
                    possible.append((abs(outward) + abs(offset) * 2.0, outward))
    if not possible:
        return None
    return min(possible)[1]


def _vertical_slot_margin(plan, slot, rear_offset):
    """检查倒车扫过库口后的车身与两侧标线之间的最小几何余量。"""
    segment = plan.segments[1]
    heading = plan.slot.slot_yaw_rad
    mouth = slot.length / 2
    margin = math.inf
    for wp in segment.waypoints:
        body_yaw = wp.yaw_rad + math.pi
        bx = wp.x + rear_offset * math.cos(body_yaw)
        by = wp.y + rear_offset * math.sin(body_yaw)
        corners = vehicle_obb_corners(bx, by, body_yaw, 4.814, 2.18)
        local = [world_to_vehicle_frame(slot.pos_x, slot.pos_y, heading, *point) for point in corners]
        for (ax, ay), (dx, dy) in zip(local, local[1:] + local[:1]):
            if ax <= mouth:
                margin = min(margin, slot.width / 2 - abs(ay))
            if (ax - mouth) * (dx - mouth) < 0:
                lateral = ay + (dy - ay) * (mouth - ax) / (dx - ax)
                margin = min(margin, slot.width / 2 - abs(lateral))
    return margin


def _vertical_middle_line_margin(plan, roads, rear_offset):
    """检查垂直泊车前移+倒车整车外廓与附近道路双黄线(MIDDLE_LINE)的最小净距，防止摆尾压双黄线。"""
    mid_segments = []
    slot_cx, slot_cy = plan.slot.center_x, plan.slot.center_y
    for road in roads or ():
        for lane in getattr(road, "lanes", ()) or ():
            for border in (getattr(lane, "left_border", None), getattr(lane, "right_border", None)):
                btype = getattr(getattr(border, "type", None), "name", "")
                if btype != "MIDDLE_LINE":
                    continue
                pts = getattr(border, "path_points", None) or ()
                for a, b in zip(pts, pts[1:]):
                    if min(math.hypot(a.x - slot_cx, a.y - slot_cy), math.hypot(b.x - slot_cx, b.y - slot_cy)) <= 30.0:
                        mid_segments.append((a.x, a.y, b.x, b.y))
    if not mid_segments:
        return math.inf
    # 用最靠近车位的双黄线参考段方向确定合法车道一侧（车位所在侧为正）
    ax0, ay0, bx0, by0 = min(
        mid_segments,
        key=lambda s: math.hypot((s[0] + s[2]) * 0.5 - slot_cx, (s[1] + s[3]) * 0.5 - slot_cy),
    )
    ref_dx, ref_dy = bx0 - ax0, by0 - ay0
    ref_len = max(1e-6, math.hypot(ref_dx, ref_dy))
    nx, ny = -ref_dy / ref_len, ref_dx / ref_len
    slot_side = 1.0 if (slot_cx - ax0) * nx + (slot_cy - ay0) * ny >= 0.0 else -1.0
    nx, ny = nx * slot_side, ny * slot_side

    min_margin = math.inf
    for seg in plan.segments:
        for wp in seg.waypoints[::2]:
            body_yaw = wp.yaw_rad + math.pi if seg.reverse else wp.yaw_rad
            bx = wp.x + rear_offset * math.cos(body_yaw)
            by = wp.y + rear_offset * math.sin(body_yaw)
            for cx, cy in vehicle_obb_corners(bx, by, body_yaw, 4.814, 2.18):
                for sx0, sy0, sx1, sy1 in mid_segments:
                    dx, dy = sx1 - sx0, sy1 - sy0
                    l2 = dx * dx + dy * dy
                    if l2 < 1e-6:
                        continue
                    t = ((cx - sx0) * dx + (cy - sy0) * dy) / l2
                    if t < -0.1 or t > 1.1:
                        continue
                    t = max(0.0, min(1.0, t))
                    px, py = sx0 + t * dx, sy0 + t * dy
                    signed = (cx - px) * nx + (cy - py) * ny
                    if signed < min_margin:
                        min_margin = signed
    return min_margin


def _is_on_vertical_aisle(objects, end_xy, ego_x, ego_y, yaw, roads):
    """判断主车是否已驶入垂直车位所属的过道一侧（防止切出过渡弯中过早脱离官方路线压边线）。"""
    slots = [item for item in objects if enum_to_int(item.type) == int(ObstacleType.PARKING_SLOT)]
    if not slots or end_xy is None or not roads:
        return True
    slot = min(slots, key=lambda obj: math.hypot(obj.pos_x - end_xy[0], obj.pos_y - end_xy[1]))
    slot_yaw = math.radians(-slot.ori_z)
    along = slot_yaw + math.pi / 2
    travel_yaw = along if math.cos(along - yaw) >= 0 else along + math.pi
    aisle = _vertical_aisle(roads, slot, slot_yaw, travel_yaw)
    if aisle is None:
        return True
    heading = slot_yaw if aisle > 0 else slot_yaw + math.pi
    ego_outward, _ = world_to_vehicle_frame(slot.pos_x, slot.pos_y, heading, ego_x, ego_y)
    return ego_outward >= 2.8


def _parking_plan(objects, end_xy, ego_x, ego_y, yaw, pitch, wheelbase, scene_name="", *, roads=()):
    """按 SDK 位姿对齐已有几何规划器的后轴轨迹，选择与来车方向相接的库位朝向。"""
    slots = [item for item in objects if enum_to_int(item.type) == int(ObstacleType.PARKING_SLOT)]
    if not slots or end_xy is None:
        return None
    slot = min(slots, key=lambda obj: math.hypot(obj.pos_x - end_xy[0], obj.pos_y - end_xy[1]))
    rear_offset = wheelbase / 2
    x, y = ego_x - rear_offset * math.cos(yaw), ego_y - rear_offset * math.sin(yaw)
    slot_yaw = math.radians(-slot.ori_z)
    alignment = abs(math.cos(slot_yaw - yaw))
    if alignment > 0.92:
        kind = ParkingType.SLOPE_PARALLEL if abs(pitch) > 3 else ParkingType.PARALLEL
    else:
        kind = ParkingType.VERTICAL if alignment < 0.12 else ParkingType.IRREGULAR
    if "垂直" in scene_name:
        kind = ParkingType.VERTICAL
        along = slot_yaw + math.pi / 2
        yaw = along if math.cos(along - yaw) >= 0 else along + math.pi
    elif "平行" in scene_name:
        kind = ParkingType.PARALLEL
        yaw = slot_yaw if math.cos(slot_yaw - yaw) >= 0 else slot_yaw + math.pi
    planner = GeometricParkingPlanner()
    if kind == ParkingType.VERTICAL and "垂直" in scene_name and roads:
        from dataclasses import replace
        aisle = _vertical_aisle(roads, slot, slot_yaw, yaw)
        heading = slot_yaw if aisle is None or aisle > 0 else slot_yaw + math.pi
        adjacent = []
        for item in objects:
            if enum_to_int(item.type) in (int(ObstacleType.CAR), int(ObstacleType.TRUCK), int(ObstacleType.BUS)):
                if math.hypot(item.pos_x - slot.pos_x, item.pos_y - slot.pos_y) < 11.0:
                    axis = -math.radians(item.ori_z)
                    adjacent.append((item.pos_x, item.pos_y, math.cos(axis), math.sin(axis), item.length, item.width))
        spec = ParkingSlotSpec(
            kind, slot.pos_x - rear_offset * math.cos(heading), slot.pos_y - rear_offset * math.sin(heading),
            heading, yaw, slot.length, slot.width, pitch, math.sin(yaw - heading) > 0,
        )
        options = []
        for straight in (2.2, 2.8, 3.4, 4.0):
            plan = planner.plan(x, y, replace(spec, reverse_straight_m=straight))
            approach, reverse = plan.segments
            end = approach.waypoints[-1]
            nearby_outward, _ = world_to_vehicle_frame(slot.pos_x, slot.pos_y, heading, end.x, end.y)
            heading_error = abs(math.remainder(reverse.waypoints[0].yaw_rad + math.pi - yaw, 2 * math.pi))
            distance, offset = world_to_vehicle_frame(x, y, yaw, end.x, end.y)
            if heading_error > 0.25 or distance < 2:
                continue
            if distance >= 13:
                approach.waypoints = generate_smooth_lane_change(x, y, yaw, offset, distance - 5.0, tail_straight_m=5.0)
            sweep_clearance = _swept_clearance(plan, adjacent, rear_offset)
            line_margin = _vertical_slot_margin(plan, slot, rear_offset)
            middle_margin = _vertical_middle_line_margin(plan, roads, rear_offset)
            aisle_offset = abs(nearby_outward - abs(aisle)) if aisle is not None else 0.0
            score = (
                sweep_clearance >= 0.12,
                middle_margin >= 0.10,
                min(round(line_margin, 3), 0.07),
                -aisle_offset,
                -straight,
            )
            options.append((score, plan))
        if options:
            return max(options, key=lambda option: option[0])[1]
    choices = []
    for heading in (slot_yaw, slot_yaw + math.pi):
        for side in (True, False):
            spec = ParkingSlotSpec(
                kind, slot.pos_x - rear_offset * math.cos(heading),
                slot.pos_y - rear_offset * math.sin(heading), heading, yaw,
                slot.length, slot.width, pitch, side,
            )
            plan = planner.plan(x, y, spec)
            approach, reverse = plan.segments
            # 路径切线沿实际运动方向，换倒档时车头方向应连续。
            heading_error = 1 - math.cos(reverse.waypoints[0].yaw_rad + math.pi - yaw)
            approach_error = 1 - math.cos(approach.waypoints[-1].yaw_rad - yaw)
            # 以车位到行车道中线的法向量判断库口朝向，来车纵向距离不参与。
            lateral = -(ego_x-slot.pos_x)*math.sin(yaw) + (ego_y-slot.pos_y)*math.cos(yaw)
            outside = lateral * math.sin(heading-yaw)
            # 非平行库位应使车头朝向过道，以倒车入位。
            facing = 0 if alignment > 0.92 or outside > 0 else 8
            # 对两段路径上的车心包络检查邻车中心，优先采用既有规划器的净距校验。
            neighbors = [(obj.pos_x, obj.pos_y) for obj in objects if
                         enum_to_int(obj.type) in (int(ObstacleType.CAR), int(ObstacleType.TRUCK))]
            clearance = planner.check_plan_clearance(plan, neighbors, min_clearance_m=0.1)
            choices.append((4 * heading_error + 2 * approach_error + facing + (0 if clearance else 2), plan))
    selected = min(choices, key=lambda item: item[0])[1]
    if kind == ParkingType.IRREGULAR:
        from dataclasses import replace
        neighbors = []
        for obj in objects:
            if enum_to_int(obj.type) in (int(ObstacleType.CAR),int(ObstacleType.TRUCK)):
                axis = math.radians(-obj.ori_z)
                neighbors.append((obj.pos_x,obj.pos_y,math.cos(axis),math.sin(axis),obj.length,obj.width))
        options = []
        for radius in (4.8, 5.8, 7.0):
            for straight in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0):
                candidate = GeometricParkingPlanner(min_turn_radius_m=radius).plan(
                    x, y, replace(selected.slot, reverse_straight_m=straight))
                clearance = _swept_clearance(candidate, neighbors, rear_offset)
                offset = abs(world_to_vehicle_frame(x,y,yaw,candidate.segments[0].waypoints[-1].x,
                                                    candidate.segments[0].waypoints[-1].y)[1])
                options.append((min(0.15,clearance), -offset, candidate))
        selected = max(options,key=lambda option:(round(option[0],3),option[1]))[2]
    return selected


def run_once() -> None:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    import metacar  # type: ignore

    busy_ports = _check_metacar_ports_free((5061, 5063))
    if busy_ports:
        print("=" * 72, flush=True)
        print(f"[端口冲突拦截] 本机端口 {busy_ports} 当前已被其他仿真进程占用！", flush=True)
        print("同一台电脑同一时刻仅能运行一个 MetaCar 仿真客户端，请协调释放端口后再启动 Team_A。", flush=True)
        print("=" * 72, flush=True)
        sys.exit(2)

    pid_file = PROJECT_ROOT / "logs" / "team_a_live.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    print("=" * 72, flush=True)
    print(f"[Team_A Live Runner | PID={os.getpid()}] metacar.SceneAPI() 启动握手等待中...", flush=True)
    print(">>> 请切到《元动力客户端》点击目标场景的【启动场景】！<<<", flush=True)
    print("=" * 72, flush=True)

    api = metacar.SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    if getattr(static_data, "vla_extension", None) is not None:
        from scripts.run_vla_live import run_session
        return run_session(api, static_data)
    print(
        f"[已握手连接] roads={len(static_data.roads)}, route_pts={len(static_data.route)}, "
        f"sub_scenes={[s.name for s in static_data.sub_scenes]}",
        flush=True,
    )

    conv = CoordinateConvention(
        yaw_deg_offset=0.0,
        yaw_ccw_positive=False,
        steer_right_positive=True,
    )
    lat_params = LateralParams(
        wheelbase_m=2.88,
        pp_kv=0.38,
        pp_l_min_m=2.2,
        pp_l_max_m=12.0,
        pp_curvature_shrink_gain=2.4,
        stanley_k=3.2,
        stanley_softening_v=0.8,
        max_steer_rate_per_s=2.8,  # 兼顾 R=3m 急弯响应与平滑低横向加速度
    )
    lon_params = LongitudinalParams(
        kp=0.012,                    # 基于实测 Unity 低速油门增益 (~120 m/s² per 1.0 throttle) 精确标定
        ki=0.002,
        kd=0.0,
        integral_limit=0.5,
        max_accel_mps2=2.2,
        max_decel_mps2=2.5,
        max_throttle_cmd=0.026,      # 实测 0.047 -> 5.5 m/s²，压至 0.026 严控 |a| <= 3.5 m/s² 拿满 +10 平顺分
        max_brake_cmd=0.25,
        max_throttle_rate_per_s=0.06,
        max_brake_rate_per_s=0.40,
        slope_ff_gain=0.18,
        follow_target_gap_m=10.5,    # 兼容车心距/车头距 >=5m 双重口径，跟车不扣20分
    )
    controller = UnifiedVehicleController(lat_params, lon_params, conv)
    fsm = UrbanScenarioFSM(speed_safety_margin_kmh=6.0, comfort_decel_mps2=0.70, stop_hold_target_s=5.4)
    recovery = ContinuousSceneRecoveryGuard(max_retries_per_element=2, stall_timeout_s=18.0)

    cached_path: List[Waypoint2D] = []
    needs_road_pace = False
    exit_bypass = None
    next_exit_search = 0.0
    green_blocked_wait_s = 0.0
    pace_throttle = 0.014
    pace_accel = 0.0
    last_proj_idx: Optional[int] = None
    last_sub_scene = ""
    parking = None
    parking_index = 0
    last_element = None
    reset_after_recovery = False
    previous_xy = None
    skip_pending = None
    failed_at = {}
    element_started_at = 0.0
    previous_used = None
    recovery_wait_until = 0.0
    skip_requested_at = 0.0
    progress_anchor = None
    progress_anchor_time = 0.0
    is_continuous = len(getattr(static_data, "sub_scenes", []) or []) > 1
    clearance=LaneClearance(static_data.roads) if is_continuous else None
    rows: List[dict[str, Any]] = []
    run_dir = PROJECT_ROOT / "experiments" / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    if is_continuous:
        import json
        geometry_path=run_dir/f"urban_route_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.json"
        geometry_path.write_text(json.dumps([(p.x,p.y) for p in static_data.route]),encoding="utf-8")
    partial_csv = run_dir / f"pending_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.csv"
    saved_rows = 0

    t0 = time.perf_counter()
    prev_t = t0
    prev_speed = 0.0
    prev_yaw_rad: Optional[float] = None
    max_speed_kmh = 0.0
    max_a_lon = 0.0
    max_a_30hz = 0.0
    max_a_lat = 0.0
    max_a_total = 0.0
    max_lat_err = 0.0
    spool_thr = 0.0084
    spool_idle_s = 0.0
    cruise_thr = 0.0110
    shift_release_frames = 0
    turn_stall_s = 0.0
    low_speed_throttle = 0.0
    filtered_drive_accel = 0.0
    element_has_rolled = False
    hill_throttle = 0.0
    smooth_brake = 0.0
    stationary_hold = False
    active_limit_kmh = 60.0
    printed_scene_info = False
    next_progress_report_s = 0.0
    waiting_for_merge = None

    try:
        for step_idx, (msg, _frames) in enumerate(api.main_loop()):
            now_perf = time.perf_counter()
            now = now_perf - t0
            dt = max(0.015, min(0.10, now_perf - prev_t))
            prev_t = now_perf

            pose = msg.pose_gnss
            ego = msg.main_vehicle
            sc = msg.scene_status
            sub_name = str(getattr(sc, "sub_scene_name", "") or "")
            end_pt = getattr(sc, "end_point", None)
            end_xy = (end_pt.x, end_pt.y) if end_pt is not None else None
            element = (sub_name, end_xy)

            jumped = previous_xy is not None and math.dist(previous_xy, (pose.pos_x,pose.pos_y)) > 4.0
            previous_xy = (pose.pos_x,pose.pos_y)
            used = float(getattr(sc, "used_time", 0.0))
            time_limit = float(getattr(sc, "time_limit", 0.0))
            if element != last_element:
                element_started_at = now
                skip_pending = None
                recovery_wait_until = now + 3.0
            elif (is_continuous and now >= recovery_wait_until and skip_pending != element
                  and _platform_timeout_reset(previous_used, used, time_limit, now-element_started_at, jumped)):
                api.skip_level()
                skip_pending = element
                skip_requested_at = now
                print(f"[自动恢复] {sub_name} 超时回到起点，调用一次官方 skip_level() "
                      f"已用={previous_used:.1f}s 时限={time_limit:.1f}s", flush=True)
            if skip_pending == element and now-skip_requested_at > 10.0:
                print(f"[训练中止] {sub_name} 发出跳关后十秒仍未切换或结算，留存现场", flush=True)
                break
            previous_used = used
            if element != last_element or reset_after_recovery or (is_continuous and jumped):
                if last_element is not None and element != last_element:
                    print(f"[场景元素切换] {last_sub_scene} -> {sub_name}", flush=True)
                last_sub_scene = sub_name
                last_element = element
                progress_anchor = None
                parking = None
                parking_index = 0
                prev_yaw_rad = None
                needs_road_pace = False
                exit_bypass = None
                next_exit_search = now
                green_blocked_wait_s = 0.0
                pace_throttle = 0.014
                pace_accel = 0.0
                lane_change = LiveLaneChange(static_data.roads) if "超车" in sub_name else None
                fsm.reset_for_new_element()
                controller.reset(float(ego.speed))
                cached_path = []
                last_proj_idx = None
                stationary_hold = False
                active_limit_kmh = 60.0
                turn_stall_s = 0.0
                low_speed_throttle = 0.0
                filtered_drive_accel = 0.0
                element_has_rolled = False
                hill_throttle = 0.0
                shift_release_frames = 0
                if reset_after_recovery:
                    prev_yaw_rad = None
                    reset_after_recovery = False
                next_progress_report_s = now
                if "泊车" in sub_name:
                    slots = [
                        (round(obj.pos_x, 2), round(obj.pos_y, 2), round(obj.ori_z, 2),
                         round(obj.length, 2), round(obj.width, 2))
                        for obj in msg.obstacles
                        if enum_to_int(obj.type) == int(ObstacleType.PARKING_SLOT)
                    ]
                    print(f"[泊车观测] 场景={sub_name} 车位 (x, y, 航向, 长, 宽)={slots}", flush=True)

            ego_x, ego_y = float(pose.pos_x), float(pose.pos_y)
            ego_yaw_rad = conv.ori_z_deg_to_math_yaw_rad(float(pose.ori_z))
            pitch_deg = (float(pose.ori_y) + 180.0) % 360.0 - 180.0
            ego_speed = float(ego.speed)
            element_has_rolled = element_has_rolled or abs(ego_speed) > 2.15
            ego_len = float(ego.length) if float(ego.length) > 1.0 else 4.814
            ego_wid = float(ego.width) if float(ego.width) > 1.0 else 2.18

            # 实时估算纵向加速度（同时记录真实墙钟 dt 与 Unity 固定 30Hz 步长，避免 TCP 抖动误触发）
            if step_idx > 0 and prev_yaw_rad is not None:
                a_lon = (ego_speed - prev_speed) / dt
                a_30hz = (ego_speed - prev_speed) * 30.0
                dyaw = math.atan2(math.sin(ego_yaw_rad - prev_yaw_rad), math.cos(ego_yaw_rad - prev_yaw_rad))
                yaw_rate = dyaw / dt
                a_lat = ego_speed * yaw_rate
                a_tot = math.hypot(a_30hz, a_lat)
            else:
                a_lon = a_30hz = a_lat = a_tot = 0.0
            prev_speed = ego_speed
            prev_yaw_rad = ego_yaw_rad

            max_speed_kmh = max(max_speed_kmh, abs(ego_speed) * 3.6)
            if step_idx >= 3:
                max_a_lon = max(max_a_lon, abs(a_lon))
                max_a_30hz = max(max_a_30hz, abs(a_30hz))
                max_a_lat = max(max_a_lat, abs(a_lat))
                max_a_total = max(max_a_total, a_tot)

            # 更新轨迹（静态全局 route 只需首帧构建一次 Catmull-Rom 三次样条，彻底消除周期刷新抖动）
            if is_continuous and cached_path and last_proj_idx is not None and parking is None:
                previous_point = cached_path[last_proj_idx]
                if math.hypot(previous_point.x-ego_x, previous_point.y-ego_y) > 12.0:
                    cached_path = []
                    last_proj_idx = None
            if not cached_path:
                raw_xy = _extract_xy_path(static_data, msg, (ego_x,ego_y,ego_yaw_rad))
                if len(raw_xy) >= 2:
                    cached_path = resample_polyline(raw_xy, step_m=0.5)
                    if is_continuous and end_pt is not None and time_limit>0:
                        # 以本段官方终点沿路线的弧长估算需求。在回环和蛇形路上直线距离会严重偏小。
                        endpoint=next((wp for wp in cached_path if math.hypot(wp.x-end_pt.x,wp.y-end_pt.y)<2),None)
                        if endpoint is not None and endpoint.s_m/max(1,time_limit-used)>5.6:
                            needs_road_pace=True
                    last_proj_idx = None
                    if is_continuous and math.hypot(raw_xy[0][0]-ego_x,raw_xy[0][1]-ego_y)<20:
                        last_proj_idx = 0

            obstacles = convert_obstacles_from_metacar(msg)
            raw_obs_list = getattr(msg, "obstacles", []) or []
            new_limit_kmh = _update_latched_speed_limit_kmh(
                raw_obs_list, ego_x, ego_y, ego_yaw_rad, active_limit_kmh
            )
            if abs(new_limit_kmh - active_limit_kmh) > 0.1:
                print(
                    f"[限速牌更新] t={now:.2f}s | {active_limit_kmh:.0f} -> {new_limit_kmh:.0f} km/h (v={ego_speed*3.6:.1f} km/h)",
                    flush=True,
                )
                active_limit_kmh = new_limit_kmh
            posted_limit_kmh = active_limit_kmh
            tl_state, tl_dist = _extract_relevant_traffic_light(
                msg, ego_x, ego_y, ego_yaw_rad, sub_name, static_data.roads, continuous=is_continuous
            )

            dist_to_end = distance_2d(ego_x, ego_y, float(end_pt.x), float(end_pt.y)) if end_pt is not None else None
            lx_to_end: Optional[float] = None
            if end_pt is not None:
                lx_to_end, _ly_end = world_to_vehicle_frame(ego_x, ego_y, ego_yaw_rad, float(end_pt.x), float(end_pt.y))

            if not printed_scene_info:
                printed_scene_info = True
                max_k_path = max((abs(w.curvature) for w in cached_path), default=0.0)
                obs_summary = [(o.type.name, round(o.pos_x, 1), round(o.pos_y, 1)) for o in obstacles[:6]]
                if msg.traffic_light_groups or "超车" in sub_name:
                    road_layout = [
                        (
                            road.id,
                            (road.begin_pos.x, road.begin_pos.y, road.end_pos.x, road.end_pos.y),
                            tuple(road.predecessor_ids),
                            tuple(road.successor_ids),
                            [(round(point.x, 2), round(point.y, 2)) for point in road.stop_line],
                            [(lane.id, lane.left_lane_id, lane.left_border.type.name, lane.right_lane_id, lane.right_border.type.name) for lane in road.lanes],
                        )
                        for road in static_data.roads
                    ]
                    print(f"[SDK道路拓扑] road, begin/end, prev, next, stop_line, lanes: {road_layout}", flush=True)
                traj_n = len(getattr(msg, "trajectory", []) or [])
                route_n = len(getattr(static_data, "route", []) or [])
                t_pts = getattr(msg, "trajectory", []) or []
                t_sp = round(distance_2d(float(t_pts[0].x), float(t_pts[0].y), float(t_pts[1].x), float(t_pts[1].y)), 2) if len(t_pts) >= 2 else 0.0
                r_pts = getattr(static_data, "route", []) or []
                r_sp = round(distance_2d(float(r_pts[0].x), float(r_pts[0].y), float(r_pts[1].x), float(r_pts[1].y)), 2) if len(r_pts) >= 2 else 0.0
                print(
                    f"[首帧态势] scene={sub_name} | start=({ego_x:.2f},{ego_y:.2f}) | "
                    f"end=({f'{end_pt.x:.2f},{end_pt.y:.2f}' if end_pt else 'None'}) | dist_end={f'{dist_to_end:.1f}m' if dist_to_end else 'None'} | "
                    f"traj={traj_n}(sp={t_sp}m) route={route_n}(sp={r_sp}m) | max_k={max_k_path:.3f} | limit={posted_limit_kmh:.0f}km/h | obs={len(obstacles)} {obs_summary}",
                    flush=True,
                )

            need_exact_stop_5s = any(k in sub_name for k in ("车辆停止", "上下坡驻车", "驻车"))
            is_emergency_stop = "紧急停止" in sub_name
            is_unprotected = any(k in sub_name for k in ("无保护左转", "丁字路口"))
            allow_left_overtake = "超车" in sub_name
            probe_exit_clear = (
                _compute_intersection_exit_clearance(
                    raw_obs_list, ego_x, ego_y, ego_yaw_rad,
                    stop_line_dist=tl_dist if is_continuous else None,
                    light_groups=msg.traffic_light_groups if is_continuous else (),
                )
                if "绿灯禁行" in sub_name and tl_dist is not None
                else None
            )
            if is_continuous and probe_exit_clear is not None:
                if exit_bypass is None and probe_exit_clear < ego_len + 1.0 and now >= next_exit_search and not parking:
                    next_exit_search = now + 1.0
                    allow_near = (tl_state == TrafficLightState.GREEN and green_blocked_wait_s >= 2.0)
                    alternative = _clear_intersection_exit_path(
                        static_data.roads, cached_path, raw_obs_list,
                        (ego_x, ego_y, ego_yaw_rad), (ego_len, ego_wid),
                        tl_dist, msg.traffic_light_groups, allow_near_stop=allow_near,
                    )
                    if alternative:
                        cached_path, exit_bypass = alternative
                        last_proj_idx = 0
                        print(f"[绿灯出口] 相邻同向虚线车道通过整车检查，提前变道绕避阻塞 (stop_line={tl_dist:.1f}m)", flush=True)
                if exit_bypass is not None:
                    ox, oy, heading, shift = exit_bypass
                    fwd_prog, _ = world_to_vehicle_frame(ox, oy, heading, ego_x, ego_y)
                    bx = ox + fwd_prog * math.cos(heading) - shift * math.sin(heading)
                    by = oy + fwd_prog * math.sin(heading) + shift * math.cos(heading)
                    probe_exit_clear = _compute_intersection_exit_clearance(
                        raw_obs_list, bx, by, heading,
                        stop_line_dist=tl_dist, light_groups=msg.traffic_light_groups,
                    )
            exit_clear = (
                probe_exit_clear
                if "绿灯禁行" in sub_name and tl_state == TrafficLightState.GREEN and tl_dist is not None
                else None
            )
            if is_continuous and exit_clear is not None and exit_clear < 1.5 * ego_len and abs(ego_speed) < 0.15 and tl_dist is not None and tl_dist < 10.0:
                green_blocked_wait_s += dt
            elif exit_clear is None or exit_clear >= 1.5 * ego_len:
                if tl_state == TrafficLightState.GREEN:
                    green_blocked_wait_s = 0.0
            # 极端兜底：若连续场景所有车道均永久阻塞且等待超一个完整信号周期(>55s)，则极低速蠕行破死锁(扣分<=7分)
            green_deadlock_creep = is_continuous and green_blocked_wait_s >= 55.0 and exit_clear is not None
            if green_deadlock_creep:
                exit_clear = 30.0

            # 对定点驻车场景，使用带符号纵向距防止越过终点后继续往前开；提前 0.06m 瞄准落入 0.2m 免费区正中
            goal_stop_dist = dist_to_end
            if need_exact_stop_5s and lx_to_end is not None and dist_to_end is not None and dist_to_end < 20.0:
                goal_stop_dist = max(0.0, lx_to_end - 0.06)

            lane_key = lane_change.nearest(ego_x, ego_y, ego_yaw_rad) if lane_change else None
            rule_x,rule_y,rule_yaw = lane_change.lane_pose(lane_key,ego_x,ego_y,ego_yaw_rad) if lane_change else (ego_x,ego_y,ego_yaw_rad)
            junction_path=()
            if is_unprotected and cached_path:
                start=last_proj_idx
                if start is None:
                    start=min(range(len(cached_path)),key=lambda i:math.hypot(cached_path[i].x-ego_x,cached_path[i].y-ego_y))
                junction_path=cached_path[start:start+105:2]
            rule_inp = UrbanRuleInput(
                scenario_name=sub_name,
                ego_x=rule_x,
                ego_y=rule_y,
                ego_yaw_rad=rule_yaw,
                ego_speed_mps=ego_speed,
                ego_length_m=ego_len,
                ego_width_m=ego_wid,
                pitch_deg=pitch_deg,
                posted_speed_limit_kmh=posted_limit_kmh,
                traffic_light_state=tl_state,
                dist_front_to_stop_line_m=(tl_dist - 0.5 * ego_len) if tl_dist is not None else None,
                dist_center_to_goal_stop_m=goal_stop_dist,
                need_exact_stop_5s=need_exact_stop_5s,
                is_emergency_stop_task=is_emergency_stop,
                is_unprotected_left_or_t_junction=is_unprotected,
                junction_path=junction_path,
                intersection_exit_clear_length_m=exit_clear,
                allow_left_overtake=allow_left_overtake,
                left_lane_exists_and_dash=bool(lane_change and lane_change.adjacent(lane_key, True)),
                obstacles=obstacles,
            )
            decision = fsm.decide(rule_inp, dt_s=dt)

            if lane_change:
                lane_change.body_size=(ego_len,ego_wid)
                change_path = lane_change.update(ego_x, ego_y, ego_yaw_rad, raw_obs_list, lane_key,
                                                 decision.request_lane_shift_m > 0, end_xy, ego_speed)
                if change_path:
                    print(f"[车道切换] {lane_key} -> {lane_change.destination} 低速车身核验={bool(lane_change.clearance_path)}", flush=True)
                    cached_path = change_path
                    last_proj_idx = None

            # 跟车/紧急停止目标速度融合
            target_v = decision.target_speed_mps
            if decision.lead_distance_m is not None:
                target_v = controller.lon.compute_follow_speed(
                    cruise_speed_mps=target_v,
                    lead_distance_m=decision.lead_distance_m,
                    lead_speed_mps=decision.lead_speed_mps,
                    exact_stop_gap_m=decision.exact_stop_gap_m,
                )
            # 常规稳健提速上限：直道/缓弯 10.0 m/s (36 km/h)，兼顾不超时与极低加速度
            timed_cruise=(needs_road_pace and decision.state==BehaviorState.CRUISE
                          and lane_change is None and parking is None and tl_dist is None
                          and not need_exact_stop_5s)
            cruise_cap=min(14.8,decision.speed_limit_mps) if timed_cruise else 10.0
            target_v = cruise_cap if timed_cruise else min(target_v,cruise_cap,decision.speed_limit_mps)
            if green_deadlock_creep:
                target_v = min(target_v, 0.35)

            guided_maneuver_is_clear=False
            if lane_change and lane_change.clearance_path and decision.state in (BehaviorState.FOLLOW_5M,BehaviorState.CRUISE,BehaviorState.LEFT_OVERTAKE):
                guide=lane_change.clearance_path
                index=min(range(len(guide)),key=lambda k:math.hypot(guide[k].x-ego_x,guide[k].y-ego_y))
                if lane_change.path_is_clear(guide[index:],raw_obs_list):
                    guided_maneuver_is_clear=True
                    target_v=min(2.4,decision.speed_limit_mps)
                else:
                    target_v=0.0
                    decision.force_hold_stop=True
            if lane_change and lane_change.origin is not None and not lane_change.merging and end_xy:
                remaining,cross_track=world_to_vehicle_frame(ego_x,ego_y,rule_yaw,*end_xy)
                if abs(cross_track)>2.0 and remaining<3.0:
                    target_v=0.0
                    decision.force_hold_stop=True
                    decision.reason="终点前仍未具备安全并线间距，停车等待"
                    if not is_continuous and abs(ego_speed)<0.12:
                        if waiting_for_merge is None:
                            waiting_for_merge=now
                        elif now-waiting_for_merge>10:
                            print("[训练中止] 已在目标邻道停车，十秒内无安全回归线路，留存轨迹",flush=True)
                            break
                else:
                    waiting_for_merge=None
            parking_active = "泊车" in sub_name
            close_to_slot = dist_to_end is not None and dist_to_end <= 37
            vertical_ready = (
                not is_continuous
                or "垂直" not in sub_name
                or (dist_to_end is not None and dist_to_end <= 15.0)
                or _is_on_vertical_aisle(raw_obs_list, end_xy, ego_x, ego_y, ego_yaw_rad, static_data.roads)
            )
            if parking_active and parking is None and (not is_continuous or (close_to_slot and vertical_ready)):
                parking = _parking_plan(
                    raw_obs_list, end_xy, ego_x, ego_y, ego_yaw_rad, pitch_deg,
                    lat_params.wheelbase_m, sub_name if is_continuous else "",
                    roads=static_data.roads if is_continuous else (),
                )
                if parking:
                    print(f"[泊车路径] 类型={parking.slot.slot_type.value} 朝向={math.degrees(parking.slot.slot_yaw_rad):.1f} 准备点={parking.segments[0].waypoints[-1]} 目标后轴={parking.segments[-1].waypoints[-1]}", flush=True)
            parking_reverse = False
            park_remaining = None
            track_x, track_y = ego_x, ego_y
            if parking:
                segment = parking.segments[parking_index]
                parking_reverse = segment.reverse
                track_x -= lat_params.wheelbase_m * 0.5 * math.cos(ego_yaw_rad)
                track_y -= lat_params.wheelbase_m * 0.5 * math.sin(ego_yaw_rad)
                cached_path = segment.waypoints
                end = cached_path[-1]
                park_remaining = max(0.0, (end.x - track_x) * math.cos(end.yaw_rad) + (end.y - track_y) * math.sin(end.yaw_rad))
                approach_speed = segment.target_speed_mps
                if "斜坡" in sub_name and not parking_reverse:
                    approach_speed = 4.55
                target_v = min(approach_speed, math.sqrt(2.0 * max(0, park_remaining - 0.045)))
                decision.force_hold_stop = park_remaining < 0.09
                decision.reason = segment.name
                if decision.force_hold_stop and abs(ego_speed) < 0.06 and parking_index + 1 < len(parking.segments):
                    parking_index += 1
                    last_proj_idx = None
                    controller.reset()
                    print(f"[泊车换挡] t={now:.2f}s 前移已停稳，进入倒车段", flush=True)

            # 连续场景异常卡死自恢复检查
            if is_continuous and element != skip_pending and now >= recovery_wait_until:
                intentional_wait = (decision.force_hold_stop or target_v<0.10) and decision.state in (
                    BehaviorState.STOP_HOLD_5S,
                    BehaviorState.RED_LIGHT_STOP,
                    BehaviorState.GREEN_BLOCKED_WAIT,
                    BehaviorState.PEDESTRIAN_YIELD,
                    BehaviorState.GAP_YIELD_WAIT,
                    BehaviorState.EMERGENCY_STOP_5M,
                    BehaviorState.FOLLOW_5M,
                )
                position = (ego_x, ego_y)
                clear_road = (decision.state == BehaviorState.CRUISE and decision.lead_distance_m is None
                              and not parking_active and target_v > 3.0 and not decision.force_hold_stop)
                static_overtake_queue=(allow_left_overtake and decision.state==BehaviorState.FOLLOW_5M
                                       and decision.lead_speed_mps is not None
                                       and abs(decision.lead_speed_mps)<0.15 and abs(ego_speed)<0.12
                                       and not (lane_change and lane_change.merging))
                watch_progress=clear_road or static_overtake_queue
                if not watch_progress or progress_anchor is None or math.dist(position,progress_anchor)>=3.0:
                    progress_anchor=position
                    progress_anchor_time=now
                stalled_for=now-progress_anchor_time
                is_movement_stalled=(clear_road and stalled_for>=18.0) or (static_overtake_queue and stalled_for>=32.0)
                rec_act = recovery.update(
                    element_id=repr(element),
                    speed_mps=ego_speed,
                    is_intentional_wait=intentional_wait,
                    element_used_time_s=0.0 if abs(ego_speed) >= 0.35 else float(getattr(sc, "used_time", now)),
                    element_time_limit_s=float(getattr(sc, "time_limit", 100.0)),
                    dt_s=dt,
                    remaining_elements_count=1,
                    is_movement_stalled=is_movement_stalled,
                )
                if rec_act=="RETRY" and (is_movement_stalled or abs(ego_speed)<0.15 and target_v>0.5):
                    location=(ego_x,ego_y)
                    if element in failed_at and math.dist(failed_at[element],location)<2.0:
                        print(f"[相同停滞位置] {sub_name} 已重试且仍在原处，记录本段并继续",flush=True)
                        rec_act="SKIP"
                    failed_at[element]=location
                if rec_act == "RETRY":
                    print(f"[自动恢复] 触发官方 retry_level(): {sub_name}", flush=True)
                    api.retry_level()
                    element_started_at = now
                    recovery_wait_until = now + 3.0
                    reset_after_recovery = True
                elif rec_act == "SKIP":
                    print(f"[自动恢复] 重开次数耗尽，触发官方 skip_level(): {sub_name}", flush=True)
                    api.skip_level()
                    skip_pending = element
                    skip_requested_at = now
                    reset_after_recovery = True

            if cached_path:
                # 统一采用“前轴 Stanley + 窗口平滑曲率前馈”：直道 5mm 对中，弯道配合 Catmull-Rom 样条彻底零压线！
                lateral_limits=None
                if clearance and not parking and last_proj_idx is not None and ("转弯" in sub_name or "超车" in sub_name):
                    look=min(len(cached_path)-1,last_proj_idx+max(1,round(abs(ego_speed)*0.4)))
                    lateral_limits=clearance.limits(cached_path[look],ego_wid/2)
                cmd, proj = controller.step(
                    ego_x=track_x,
                    ego_y=track_y,
                    ego_yaw_rad=ego_yaw_rad,
                    speed_mps=ego_speed,
                    path=cached_path,
                    target_speed_mps=target_v,
                    speed_limit_mps=decision.speed_limit_mps,
                    dt_s=dt,
                    pitch_deg=pitch_deg,
                    reverse=parking_reverse,
                    use_stanley=not bool(parking),
                    lateral_limits=lateral_limits,
                    force_hold_stop=decision.force_hold_stop,
                    hint_index=last_proj_idx,
                )
                if parking_reverse:
                    # [Student-Design-Point] 用实测倒车转向增益跟踪既有圆弧，在库心使用车位本身的朝向。
                    end_yaw = parking.slot.slot_yaw_rad
                    tangent = cached_path[proj.nearest_index].yaw_rad + math.pi
                    remaining_s = cached_path[-1].s_m - proj.s_m
                    ref = cached_path[min(proj.nearest_index + 1, len(cached_path) - 1)]
                    curve = ref.curvature
                    if remaining_s < 0.65:
                        tangent = end_yaw - curve * remaining_s
                    yaw_error = math.atan2(math.sin(tangent-ego_yaw_rad), math.cos(tangent-ego_yaw_rad))
                    cmd.steering = max(-1, min(1, (curve + 0.95*yaw_error - 0.32*proj.lateral_error_m)/0.265))
                last_proj_idx = proj.nearest_index
                # 前方 18m 曲率预瞄限速：急弯(R=3m直角弯等)提前平滑降至 ~2.5 m/s，压住横向加速度 <= 2.2 m/s²
                if timed_cruise:
                    v_curve_ahead = _compute_lookahead_curve_speed(
                        cached_path, proj.nearest_index, lookahead_m=55,
                        max_lat_a=3.30, decel_a=2.30, cruise_cap=cruise_cap,
                    )
                else:
                    v_curve_ahead = _compute_lookahead_curve_speed(cached_path, proj.nearest_index)
                target_v = min(target_v, v_curve_ahead)
                max_lat_err = max(max_lat_err, abs(proj.lateral_error_m))
                lat_err_val = proj.lateral_error_m
            else:
                from src.adapters.schemas import VehicleControlCmd

                cmd = VehicleControlCmd(throttle=0.0, brake=0.10, steering=0.0, gear=GearMode.DRIVE)
                decision.force_hold_stop = True
                target_v = 0.0
                lat_err_val = 0.0

            # 明显上坡时沿用纵向控制器已有的补偿输出和油门上限。
            first_gear_throttle_cap = 0.0155
            uphill_throttle = min(first_gear_throttle_cap, cmd.throttle) if pitch_deg > 3.0 else 0.0

            # 层 2 Unity 实测标定纵控执行器（覆盖：零冲击预测断油起步 + 平顺渐进巡航 + 精确闭环柔停 + 停稳锁P档）
            # 实测 Unity 制动增益：brake=0.035 -> -1.70 m/s², brake=0.075 -> -2.9 m/s² (增益约 46~48 m/s² per 1.0)
            emg_d_rem: Optional[float] = None
            if (
                is_emergency_stop
                and decision.lead_distance_m is not None
                and (decision.lead_speed_mps is None or decision.lead_speed_mps < 0.35)
            ):
                # 04 紧急停止：停在距前车中心 5.05m 处（既落入 0.2m 免扣分区又保证车长 4.814m 零刮蹭）
                emg_d_rem = max(0.0, decision.lead_distance_m - 5.05)

            exact_d_rem: Optional[float] = None
            if need_exact_stop_5s and lx_to_end is not None and dist_to_end is not None and dist_to_end < 22.0:
                exact_d_rem = max(0.0, lx_to_end)
            elif emg_d_rem is not None and emg_d_rem < 22.0:
                exact_d_rem = emg_d_rem

            exact_stop_active = exact_d_rem is not None and (
                exact_d_rem <= 0.12
                or (ego_speed > 0.15 and exact_d_rem <= (ego_speed * ego_speed) / (2.0 * 1.45) + 0.25)
            )
            if is_continuous and need_exact_stop_5s and pitch_deg>3 and exact_d_rem is not None:
                # 坡上断油自身会减速，平地的提前制动余量会让车在目标前停住再倒溜。
                grade_decel=9.81*math.sin(math.radians(pitch_deg))
                stopping_distance=max(0.0,ego_speed)**2/(2*max(1.45,grade_decel+0.6))
                exact_stop_active=exact_d_rem<=0.12 or exact_d_rem<=stopping_distance+0.10
            if park_remaining is not None:
                exact_d_rem = park_remaining
                exact_stop_active = park_remaining <= 0.10 or (abs(ego_speed) > 0.15 and park_remaining <= ego_speed ** 2 / 2.9 + 0.08)
            signed_speed = ego_speed
            if parking_reverse:
                ego_speed = abs(ego_speed)
                a_30hz = abs(signed_speed) / signed_speed * a_30hz if abs(signed_speed) > 0.001 else a_30hz
            should_stop = decision.force_hold_stop or target_v < 0.08 or exact_stop_active
            if not should_stop:
                stationary_hold = False
            if should_stop:
                spool_thr = 0.0080
                spool_idle_s = 0.0
                cruise_thr = 0.0110
                cmd.throttle = 0.0
                if stationary_hold or abs(ego_speed) <= 0.06:
                    # 沿用已停稳才挂 P 的阈值。等待期间保持驻车指令，避免执行延迟和近零车速抖动反复切换制动。
                    stationary_hold = True
                    smooth_brake = 0.35
                    cmd.brake = smooth_brake
                    cmd.gear = GearMode.PARKING
                else:
                    cmd.gear = GearMode.DRIVE
                    if exact_stop_active and exact_d_rem is not None:
                        # 闭环定距柔停：实时按剩余距离反算期望减速度 a_req = v^2 / (2 * d_rem)
                        d_rem = max(0.06, exact_d_rem)
                        a_req = min(3.0, max(0.8, (ego_speed * ego_speed) / (2.0 * d_rem)))
                        stop_brk_cap = 0.058 if parking is not None else (0.072 if is_continuous else 0.092)
                        des_brk = min(stop_brk_cap, max(0.022, a_req / 46.0))
                    else:
                        stop_brk_cap = 0.058 if parking is not None else (0.068 if is_continuous else 0.090)
                        des_brk = min(stop_brk_cap, max(0.026, 0.032 * abs(ego_speed)))
                    if a_30hz < (-2.8 if is_continuous else -3.4):
                        smooth_brake = 0.020
                    else:
                        smooth_brake = des_brk
                    cmd.brake = smooth_brake
            elif target_v > ego_speed + 0.12:
                smooth_brake = 0.0
                cmd.brake = 0.0
                cmd.gear = GearMode.DRIVE
                if ego_speed < 2.15:
                    cruise_thr = 0.0110
                    if (ego_speed > 0.015 or uphill_throttle > 0.0) and a_30hz > 0.35:
                        # 提前 3~5 帧捕获离合接合抬头信号 -> 立即断油 0.0 斩峰，压住脉冲 <= 3.4 m/s²
                        cmd.throttle = 0.0
                        spool_idle_s = 0.0
                    else:
                        spool_idle_s += dt
                        if spool_idle_s > 0.40 and a_30hz <= 0.15:
                            spool_thr = min(0.0120, spool_thr + 0.0012 * dt)
                        cmd.throttle = max(0.0075 if step_idx < 10 else spool_thr, uphill_throttle)
                else:
                    # v >= 2.15 m/s 离合已永久锁死：加速度闭环驱动平滑升档（解锁 18 -> 33 km/h 中速巡航，兼顾提速与 |a|<=4.2）
                    spool_thr = 0.0084
                    spool_idle_s = 0.0
                    a_ref = min(2.0, max(0.55, (target_v - ego_speed) * 0.85))
                    if a_30hz > 2.5:
                        cruise_thr = max(0.0100, cruise_thr * 0.72)
                    elif a_30hz > a_ref + 0.25:
                        cruise_thr = max(0.0100, cruise_thr - 0.012 * dt)
                    elif a_30hz < a_ref - 0.20:
                        # 仅当目标车速 > 5.0 m/s 才缓慢上探二/三档油门，否则停留一档 0.015 最稳
                        thr_cap = first_gear_throttle_cap
                        if target_v > 5.0:
                            thr_cap = 1.0 if allow_left_overtake else 0.24
                            if is_continuous and target_v > 6.5:
                                thr_cap = 1.0
                        ramp_rate = 0.040 if ego_speed > 4.6 else 0.0045
                        if (allow_left_overtake or is_continuous) and ego_speed>4.65 and target_v>6.5 and abs(a_30hz)<0.4:
                            ramp_rate = 0.24
                            if (lane_change and lane_change.origin and not lane_change.merging
                                    and decision.lead_distance_m is None and abs(cmd.steering)<0.10):
                                ramp_rate = 0.52
                        cruise_thr = min(thr_cap, cruise_thr + ramp_rate * dt)
                    # 一档平台约 4.78m/s；首次升档时持续大油门造成加速度尖峰。
                    # 给出一个升档脉冲后先松油门，车速反馈进入二档再闭环补油。
                    if allow_left_overtake or is_continuous:
                        if shift_release_frames > 0:
                            cruise_thr = 0.012
                            shift_release_frames -= 1
                        elif cruise_thr >= 0.80 and 4.60 < ego_speed < 4.96:
                            # 仅在超车后回归本车道的剩余距离不足时使用升档脉冲。
                            # 近期短脉冲的实测反馈显示 0.82 仍在一档平台。
                            short_return = (lane_change is not None and lane_change.origin is not None
                                            and not lane_change.merging and abs(cmd.steering)<0.18
                                            and decision.lead_distance_m is None)
                            open_segment = (is_continuous and target_v >= 6.5 and abs(cmd.steering)<0.18
                                            and decision.lead_distance_m is None and not decision.force_hold_stop)
                            cruise_thr = 0.87 if short_return or open_segment else 0.82
                            shift_release_frames=5
                        elif a_30hz>1.0 and cruise_thr>0.65 and ego_speed>4.72:
                            cruise_thr=0.012
                            shift_release_frames=4
                    cmd.throttle = cruise_thr
            elif target_v < ego_speed - 0.08:
                # 主动平滑减速（弯前降速 / 定点停靠逼近 / 跟车降速 / 红灯降速）：连续比例制动，绝不归零震荡
                spool_thr = 0.0085
                spool_idle_s = 0.0
                cruise_thr = 0.0110
                cmd.throttle = 0.0
                cmd.gear = GearMode.DRIVE
                v_err = ego_speed - target_v
                brk_cap = 0.18 if decision.state == BehaviorState.PEDESTRIAN_YIELD else (0.064 if is_continuous else 0.088)
                des_brk = min(brk_cap, max(0.022, 0.024 + (0.032 if is_continuous else 0.042) * v_err))
                if decision.state==BehaviorState.RED_LIGHT_STOP and tl_dist is not None:
                    available=tl_dist-ego_len/2-1.5
                    if available>4:
                        required=ego_speed**2/(2*available)
                        if required<3.0:
                            des_brk=min(des_brk,max(0.028,(required+0.65)/46))
                if is_continuous and now-element_started_at<1.0 and decision.state==BehaviorState.CRUISE:
                    # SDK 重新摆车时速度直接变为初始速度。普通巡航渐进制动以免叠加初始化的减速瞬变。
                    des_brk=min(des_brk,0.025+0.025*max(0.0,now-element_started_at))
                if a_30hz < (-2.7 if is_continuous else -3.3) and decision.state != BehaviorState.PEDESTRIAN_YIELD:
                    smooth_brake = 0.018
                else:
                    smooth_brake = des_brk
                cmd.brake = smooth_brake
            else:
                # 速度死区（|target_v - ego_speed| <= 0.08~0.12 m/s）：微油门稳速不抖动
                smooth_brake = 0.0
                cmd.brake = 0.0
                cmd.gear = GearMode.DRIVE
                if ego_speed >= 2.0:
                    hold_u = min(0.18, max(0.0115, cruise_thr * 0.85))
                    cmd.throttle = hold_u if ego_speed < target_v else max(0.0085, hold_u * 0.65)
                else:
                    cmd.throttle = max(0.0085, uphill_throttle) if (ego_speed < target_v and a_30hz <= 0.35) else 0.0

            if is_continuous and not parking_active and pitch_deg>3:
                # 坡上已建立的维持油门在短时松油后仍有效，直至离坡或停稳（15°坡需足额扭矩防止倒溜）。
                if not should_stop and cmd.gear==GearMode.DRIVE:
                    desired=max(-1.0,min(1.2,(target_v-ego_speed)*0.85))
                    hill_throttle=min(0.34,max(0.014,hill_throttle+
                                        0.045*dt*max(-4,min(4,desired-a_30hz))))
                    if ego_speed<target_v+0.08 and a_30hz<2:
                        cmd.throttle=max(cmd.throttle,hill_throttle)
                        cmd.brake=0.0
            else:
                hill_throttle=0.0
            low_speed_approach=(parking is not None and not parking_reverse and park_remaining is not None
                                and park_remaining>1.2 and not should_stop)
            unblocked_cruise=(parking is None and decision.state==BehaviorState.CRUISE
                              and not should_stop and decision.lead_distance_m is None)
            # 连续路段的自动变速箱减速后可能仍处在高档。黑匣子中低油门
            # 在 0.4～2m/s 仍持续失速，因此补油要保持至速度恢复。
            launch_delay = 0.9 if element_has_rolled else 6.0
            if (is_continuous and cmd.gear==GearMode.DRIVE and target_v>1.0
                    and abs(ego_speed)<4.65 and (low_speed_approach or unblocked_cruise or guided_maneuver_is_clear) and cmd.brake==0):
                turn_stall_s += dt
                filtered_drive_accel += min(1.0,dt/0.28)*(a_30hz-filtered_drive_accel)
                if turn_stall_s>launch_delay:
                    desired_accel = min(1.05,max(-0.5,(target_v-ego_speed)*0.7))
                    correction = max(-3.0,min(1.1,desired_accel-filtered_drive_accel))
                    low_speed_throttle = max(0.0,min(0.24,low_speed_throttle+0.055*correction*dt))
                    if a_30hz<1.8 and filtered_drive_accel<1.45:
                        cmd.throttle=max(cmd.throttle,low_speed_throttle)
                    else:
                        low_speed_throttle *= 0.85
            else:
                turn_stall_s=0.0
                low_speed_throttle=0.0
                filtered_drive_accel=0.0

            if timed_cruise and unblocked_cruise and cmd.gear==GearMode.DRIVE:
                # 路径时限较紧时持续闭环补油。出弯目标速度上调后利用实测加速度快速恢复，
                # 转向中按已测横向加速度压低纵向需求，保持合加速度余量。
                pace_accel+=min(1.0,dt/0.20)*(a_30hz-pace_accel)
                speed_gap=target_v-ego_speed
                if ego_speed>2.35 and speed_gap>0.35 and cmd.brake==0:
                    budget=math.sqrt(max(0.0,4.4**2-a_lat*a_lat))
                    demand=min(2.45,0.90*speed_gap,max(0.0,budget-0.55))
                    change=max(-3.0,min(2.0,demand-pace_accel))
                    pace_throttle=max(0.013,min(0.245,pace_throttle+0.13*dt*change))
                    if a_30hz<demand+0.3:
                        cmd.throttle=max(cmd.throttle,pace_throttle)
                    if a_30hz>max(2.75,budget):
                        cmd.throttle=min(cmd.throttle,0.023)
                        pace_throttle*=0.82
                else:
                    pace_throttle=0.014
            else:
                pace_throttle=0.014
                pace_accel=0.0

            if parking_reverse and cmd.gear != GearMode.PARKING:
                cmd.gear = GearMode.REVERSE
                if pitch_deg > 3 and park_remaining is not None:
                    # 斜坡倒入时重力沿倒车方向作用。以当前俯仰角补偿终点附近的下滑。
                    requested = min(0.85, math.sqrt(1.5 * max(0,park_remaining-0.10)))
                    gravity_brake = 9.81*math.sin(math.radians(pitch_deg))/46.0
                    if ego_speed>requested+0.025 or should_stop:
                        stop_brake = (ego_speed**2 / (2*max(0.12,park_remaining)))/46.0
                        cmd.brake = min(0.095,gravity_brake+max(0.007,stop_brake,
                                                                 0.06*(ego_speed-requested)))
                        cmd.throttle = 0
                    elif ego_speed>0.12 and ego_speed>requested-0.12:
                        cmd.throttle = 0
                        cmd.brake = gravity_brake * 0.9
            ego_speed = signed_speed
            api.set_vehicle_control(to_metacar_vehicle_control(cmd))

            if now >= next_progress_report_s:
                goal_distance = f"{dist_to_end:.2f}m" if dist_to_end is not None else "未知"
                print(
                    f"[运行监看] t={now:.1f}s 场景={sub_name} 状态={decision.state.value} "
                    f"速度={ego_speed:.2f}m/s 目标速度={target_v:.2f}m/s 距终点={goal_distance} "
                    f"指令档位={cmd.gear.name} 油门={cmd.throttle:.3f} 制动={cmd.brake:.3f} "
                    f"纵向加速度={a_30hz:.2f}m/s² 横向偏差={lat_err_val:.2f}m 原因={decision.reason}",
                    flush=True,
                )
                if lane_change:
                    layout = [(obj.id, tuple(round(q,1) for q in world_to_vehicle_frame(ego_x,ego_y,ego_yaw_rad,obj.pos_x,obj.pos_y))) for obj in obstacles if obj.type.name=="CAR"]
                    print(f"[超车观测] 车道={lane_key} 目标道={lane_change.destination} 变道中={lane_change.merging} 相对车辆={layout}",flush=True)
                next_progress_report_s = now + 8.0

            rows.append(
                {
                    "step": step_idx,
                    "t": round(now, 4),
                    "dt": round(dt, 4),
                    "scene": sub_name,
                    "state": decision.state.value,
                    "x": round(ego_x, 3),
                    "y": round(ego_y, 3),
                    "ori_z": round(float(pose.ori_z), 2),
                    "ori_x": round(float(pose.ori_x), 2),
                    "ori_y": round(float(pose.ori_y), 2),
                    "z": round(float(pose.pos_z), 3),
                    "goal_distance_m": round(dist_to_end, 3) if dist_to_end is not None else "",
                    "goal_longitudinal_m": round(lx_to_end, 3) if lx_to_end is not None else "",
                    "speed_mps": round(ego_speed, 3),
                    "target_v": round(target_v, 3),
                    "a_lon": round(a_lon, 3),
                    "a_30hz": round(a_30hz, 3),
                    "a_lat": round(a_lat, 3),
                    "a_tot": round(a_tot, 3),
                    "lat_err": round(lat_err_val, 3),
                    "throttle": round(cmd.throttle, 4),
                    "brake": round(cmd.brake, 3),
                    "mv_thr": round(float(getattr(ego, "throttle", 0.0)), 4),
                    "mv_brk": round(float(getattr(ego, "brake", 0.0)), 3),
                    "steering": round(cmd.steering, 3),
                    "gear": int(cmd.gear),
                    "mv_gear": enum_to_int(getattr(ego, "gear", None), -1),
                    "traffic_light_state": tl_state.name if tl_state is not None else "",
                    "traffic_light_dist_m": round(tl_dist, 3) if tl_dist is not None else "",
                    "exit_clear_m": round(exit_clear, 3) if exit_clear is not None else "",
                    "exit_vehicle_observations": tuple(
                        (round(o.pos_x, 2), round(o.pos_y, 2), round(o.vel_x, 2), round(o.vel_y, 2))
                        for o in raw_obs_list
                        if enum_to_int(o.type) in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS)
                        and math.hypot(o.pos_x - ego_x, o.pos_y - ego_y) < 90.0
                    ) if "绿灯禁行" in sub_name and step_idx % 30 == 0 else "",
                    "lead_gap_m": round(decision.lead_distance_m, 3) if decision.lead_distance_m is not None else "",
                    "guided_maneuver": guided_maneuver_is_clear,
                    "traffic_lights_snapshot": tuple(
                        (light.road_id, round(light.position.x, 2), round(light.position.y, 2),
                         light.left_state.name, light.straight_state.name, light.right_state.name)
                        for group in msg.traffic_light_groups
                        for light in group.traffic_lights
                    ) if step_idx % 30 == 0 else "",
                }
            )
            if len(rows)-saved_rows >= 150:
                with partial_csv.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    if saved_rows == 0:
                        writer.writeheader()
                    writer.writerows(rows[saved_rows:])
                    saved_rows = len(rows)
    finally:
        total_t = max(1e-3, rows[-1]["t"] if rows else 1.0)
        avg_fps = len(rows) / total_t
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = (last_sub_scene or "urban").replace("/", "_").replace("\\", "_")
        csv_path = PROJECT_ROOT / "experiments" / "runs" / f"live_{safe_name}_{ts}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            with partial_csv.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                if saved_rows == 0:
                    writer.writeheader()
                writer.writerows(rows[saved_rows:])
            partial_csv.replace(csv_path)

        # 事后 4 角点车道边界压线审计（离线基于 static_data.roads，零运行时开销）
        border_audit_msg = ""
        try:
            roads = getattr(static_data, "roads", None) or []
            lane_widths = sorted({round(float(ln.width), 2) for rd in roads for ln in (getattr(rd, "lanes", None) or [])})
            border_grid: dict[tuple[int, int], list[tuple[str, float, float]]] = {}
            search_range_m = 4.0
            for rd in roads:
                for ln in getattr(rd, "lanes", None) or []:
                    for side_name, b_attr in (("L", "left_border"), ("R", "right_border")):
                        b_obj = getattr(ln, b_attr, None)
                        if b_obj is None:
                            continue
                        b_type = enum_to_int(getattr(b_obj, "type", 0), 0)
                        if b_type in (1, 2, 3):  # MIDDLE_LINE, SIDE_LINE, SOLID_LINE
                            for p in getattr(b_obj, "path_points", None) or []:
                                bx, by = float(p.x), float(p.y)
                                tile = (math.floor(bx / search_range_m), math.floor(by / search_range_m))
                                border_grid.setdefault(tile, []).append((f"{side_name}_T{b_type}", bx, by))
            if border_grid and rows:
                min_b_dist = 999.0
                worst_info = ""
                for r in rows[::3]:
                    yaw_r = conv.ori_z_deg_to_math_yaw_rad(float(r["ori_z"]))
                    corners = vehicle_obb_corners(float(r["x"]), float(r["y"]), yaw_r, 4.814, 2.18)
                    for ci, (cx, cy) in enumerate(corners):
                        tile_x, tile_y = math.floor(cx / search_range_m), math.floor(cy / search_range_m)
                        for nx in range(tile_x - 1, tile_x + 2):
                            for ny in range(tile_y - 1, tile_y + 2):
                                for btag, bx, by in border_grid.get((nx, ny), ()):
                                    if abs(cx - bx) > search_range_m or abs(cy - by) > search_range_m:
                                        continue
                                    d = math.hypot(cx - bx, cy - by)
                                    if d < min_b_dist:
                                        min_b_dist = d
                                        worst_info = f"step={r['step']} corner={ci} {btag} xy=({r['x']},{r['y']}) lat={r['lat_err']}"
                border_audit_msg = f"车道宽={lane_widths} | 车身四角距实/边线最近={min_b_dist:.3f}m ({worst_info})"
        except Exception:
            pass

        print("\n" + "=" * 72, flush=True)
        print(f"[Team_A 实测审计] 场景={last_sub_scene} | 帧数={len(rows)} | 耗时={total_t:.2f}s | FPS={avg_fps:.2f}", flush=True)
        print(
            f"峰值车速={max_speed_kmh:.2f} km/h | 最大|a_30hz|={max_a_30hz:.2f} | 最大|a_lon|={max_a_lon:.2f} | "
            f"最大|a_lat|={max_a_lat:.2f} | 最大合加速度={max_a_total:.2f} m/s² | 最大横向误差={max_lat_err:.3f}m",
            flush=True,
        )
        if border_audit_msg:
            print(f"[边界净距审计] {border_audit_msg}", flush=True)
        print(f"平顺+10分预判={'PASS (<=5.0)' if max_a_total <= 5.0 else 'WARN (>5.0)'} | 黑匣子日志: {csv_path}", flush=True)
        print("=" * 72, flush=True)


if __name__ == "__main__":
    run_once()
