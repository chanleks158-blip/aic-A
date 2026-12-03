"""单车几何变换、坐标系标定适配与 Frenet 投影工具库。

说明：
- 面向附件五（P44–48）离散间隔约 3–5m 的车道中心线，提供等间距插值加密、曲率计算、
  有符号横向误差（Frenet s/d 投影）与世界系↔车体系变换；
- 通过 CoordinateConvention 将 `ori_z` 角度零向与转向符号参数化：拿到真实 SDK 后只需
  经 5 秒标定脚本填入 3 个参数，无需重写任何几何与控制逻辑。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class CoordinateConvention:
    """坐标系与执行器符号约定（已于 2026-12-03 Gate-1 真实平台《车辆直行》实测标定锁死）。

    实测证据（sdk_calib_report.json）：
    - 车辆沿 -Y 运动 (dy=-6.737, 数学航向 -90°) 时 ori_z = +90.0° -> yaw_deg_offset = 0.0
    - 给 steering = +0.15 时车辆右转 (d_heading_ccw = -3.35°) 且 ori_z 增大 (+5.66°)
      -> yaw_ccw_positive = False（顺时针为正），steer_right_positive = True（正值为右转）
    - 速度实测 v_kinematic=4.789 vs v_reported=4.788 -> 严格 m/s。
    """

    yaw_deg_offset: float = 0.0
    yaw_ccw_positive: bool = False
    steer_right_positive: bool = True
    max_steer_angle_rad: float = math.radians(32.0)

    def ori_z_deg_to_math_yaw_rad(self, ori_z_deg: float) -> float:
        """将 SDK 的 ori_z（角度制）统一转换为标准右手系弧度 [-pi, pi]。"""
        signed_deg = ori_z_deg if self.yaw_ccw_positive else -ori_z_deg
        return wrap_angle_rad(math.radians(signed_deg + self.yaw_deg_offset))

    def math_steer_rad_to_cmd(self, delta_rad_ccw_pos: float) -> float:
        """将数学左正右负前轮转角（弧度）映射为 SDK steering 指令 [-1.0, 1.0]。"""
        if self.max_steer_angle_rad <= 1e-6:
            return 0.0
        norm = max(-1.0, min(1.0, delta_rad_ccw_pos / self.max_steer_angle_rad))
        return -norm if self.steer_right_positive else norm


@dataclass(frozen=True)
class Waypoint2D:
    """加密重采样后的标准参考轨迹点。"""

    x: float
    y: float
    yaw_rad: float
    s_m: float
    curvature: float = 0.0


@dataclass(frozen=True)
class FrenetProjection:
    """车辆在参考路径上的最近投影结果。"""

    nearest_index: int
    s_m: float
    lateral_error_m: float  # 车辆位于参考线左侧为正，右侧为负
    heading_error_rad: float  # target_yaw - ego_yaw，范围 [-pi, pi]
    path_yaw_rad: float
    path_curvature: float


def wrap_angle_rad(angle: float) -> float:
    """将任意弧度归一化至 [-pi, pi]。"""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def distance_2d(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def world_to_vehicle_frame(
    ego_x: float, ego_y: float, ego_yaw_rad: float, target_x: float, target_y: float
) -> Tuple[float, float]:
    """世界系坐标转自车车体系（+x 车头前方，+y 车身左侧）。"""
    dx = target_x - ego_x
    dy = target_y - ego_y
    c = math.cos(ego_yaw_rad)
    s = math.sin(ego_yaw_rad)
    local_x = dx * c + dy * s
    local_y = -dx * s + dy * c
    return local_x, local_y


def _catmull_rom_point(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    """标准 Catmull-Rom 三次样条插值：严格穿过原始路点 p1->p2，消除折线弦内切与顶点航向突变。"""
    t2 = t * t
    t3 = t2 * t
    x = 0.5 * (
        (2.0 * p1[0])
        + (-p0[0] + p2[0]) * t
        + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
        + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
    )
    y = 0.5 * (
        (2.0 * p1[1])
        + (-p0[1] + p2[1]) * t
        + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
        + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
    )
    return (x, y)


def resample_polyline(points: Sequence[Tuple[float, float]], step_m: float = 0.5) -> List[Waypoint2D]:
    """将稀疏车道中心线用 Catmull-Rom 三次样条加密重采样，并计算平滑航向与曲率。"""
    if len(points) < 2:
        if len(points) == 1:
            return [Waypoint2D(points[0][0], points[0][1], 0.0, 0.0, 0.0)]
        return []

    raw_xy: List[Tuple[float, float]] = [points[0]]
    for px, py in points[1:]:
        if distance_2d(raw_xy[-1][0], raw_xy[-1][1], px, py) > 1e-4:
            raw_xy.append((px, py))

    if len(raw_xy) < 2:
        return [Waypoint2D(raw_xy[0][0], raw_xy[0][1], 0.0, 0.0, 0.0)]

    dense_xy: List[Tuple[float, float]] = [raw_xy[0]]
    m = len(raw_xy)
    for i in range(m - 1):
        p1 = raw_xy[i]
        p2 = raw_xy[i + 1]
        seg_len = distance_2d(p1[0], p1[1], p2[0], p2[1])
        if seg_len <= 1e-6:
            continue
        p0 = raw_xy[i - 1] if i > 0 else (2.0 * p1[0] - p2[0], 2.0 * p1[1] - p2[1])
        p3 = raw_xy[i + 2] if i + 2 < m else (2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1])
        n_steps = max(1, int(math.ceil(seg_len / max(0.05, step_m))))
        for k in range(1, n_steps + 1):
            t = k / n_steps
            dense_xy.append(_catmull_rom_point(p0, p1, p2, p3, t))

    # 计算累计弧长与原始航向
    s_list = [0.0]
    for i in range(1, len(dense_xy)):
        s_list.append(s_list[-1] + distance_2d(*dense_xy[i - 1], *dense_xy[i]))

    n = len(dense_xy)
    raw_yaws: List[float] = []
    for i in range(n):
        i_prev = max(0, i - 1)
        i_next = min(n - 1, i + 1)
        dx = dense_xy[i_next][0] - dense_xy[i_prev][0]
        dy = dense_xy[i_next][1] - dense_xy[i_prev][1]
        raw_yaws.append(math.atan2(dy, dx))

    # 局部窗口圆周均值平滑航向（±1.0m），抑制离散路点高频折角抖动同时保持圆弧半径不内缩
    win = max(1, int(round(1.0 / max(0.1, step_m))))
    yaws: List[float] = []
    for i in range(n):
        j0 = max(0, i - win)
        j1 = min(n, i + win + 1)
        sc = sum(math.cos(raw_yaws[j]) for j in range(j0, j1))
        ss = sum(math.sin(raw_yaws[j]) for j in range(j0, j1))
        yaws.append(math.atan2(ss, sc))

    # 基于平滑航向与较宽弦距（±1.5m）计算抗噪曲率 kappa = d(yaw)/ds
    k_win = max(1, int(round(1.5 / max(0.1, step_m))))
    curvatures: List[float] = []
    for i in range(n):
        i_prev = max(0, i - k_win)
        i_next = min(n - 1, i + k_win)
        ds = max(1e-3, s_list[i_next] - s_list[i_prev])
        dyaw = wrap_angle_rad(yaws[i_next] - yaws[i_prev])
        curvatures.append(dyaw / ds)

    return [
        Waypoint2D(x=dense_xy[i][0], y=dense_xy[i][1], yaw_rad=yaws[i], s_m=s_list[i], curvature=curvatures[i])
        for i in range(n)
    ]


def project_to_path(
    ego_x: float, ego_y: float, ego_yaw_rad: float, path: Sequence[Waypoint2D], hint_index: int | None = None
) -> FrenetProjection:
    """计算车辆在参考路径上的最近投影点与有符号横向/航向误差。"""
    if not path:
        raise ValueError("参考路径不能为空")

    n = len(path)
    if hint_index is not None and 0 <= hint_index < n:
        low = max(0, hint_index - 25)
        high = min(n, hint_index + 60)
        candidates = range(low, high)
    else:
        candidates = range(n)

    best_idx = min(candidates, key=lambda idx: (path[idx].x - ego_x) ** 2 + (path[idx].y - ego_y) ** 2)
    wp = path[best_idx]

    # 参考点切向量 (cos, sin)，左侧法向量 (-sin, cos)
    dx = ego_x - wp.x
    dy = ego_y - wp.y
    lateral_err = -dx * math.sin(wp.yaw_rad) + dy * math.cos(wp.yaw_rad)
    heading_err = wrap_angle_rad(wp.yaw_rad - ego_yaw_rad)

    return FrenetProjection(
        nearest_index=best_idx,
        s_m=wp.s_m,
        lateral_error_m=lateral_err,
        heading_error_rad=heading_err,
        path_yaw_rad=wp.yaw_rad,
        path_curvature=wp.curvature,
    )


def vehicle_obb_corners(
    cx: float, cy: float, yaw_rad: float, length_m: float, width_m: float
) -> List[Tuple[float, float]]:
    """计算矩形车身在世界系下的 4 个角点（用于压线、窄口净宽与车位越界检测）。"""
    hl = 0.5 * length_m
    hw = 0.5 * width_m
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    local_corners = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
    return [(cx + lx * c - ly * s, cy + lx * s + ly * c) for lx, ly in local_corners]


def point_in_convex_polygon(px: float, py: float, poly: Sequence[Tuple[float, float]], eps: float = 1e-6) -> bool:
    """射线法判定点是否在多边形（车位/禁停区/功能区）内部或边界上。"""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        # 检查是否恰好落在边界线段上
        cross = abs((py - yi) * (xj - xi) - (px - xi) * (yj - yi))
        if cross <= eps * max(1.0, distance_2d(xi, yi, xj, yj)):
            if min(xi, xj) - eps <= px <= max(xi, xj) + eps and min(yi, yj) - eps <= py <= max(yi, yj) + eps:
                return True
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside
