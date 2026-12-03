"""四类泊车几何规划器与多阶段换挡执行跟踪器（覆盖 21垂直 / 22平行 / 23异形 / 24斜坡泊车）。

设计原理（以车位局部坐标系为统一基准，杜绝硬编码训练题世界坐标）：
1. 所有几何轨迹先在“车位中心为原点、车位入库朝向为 +X 轴”的局部系中生成，再通过刚体变换
   R(slot_yaw) + t(slot_center) 映射回世界坐标系，天然免疫正式题车位位置与朝向变化；
2. 垂直泊车 (21)：前移至对位准备点 -> 1/4 圆弧倒车入库 (R >= R_min) -> 直线回正停稳 5.3s；
3. 平行泊车 (22) & 斜坡泊车 (24, 15°)：前移至前车平行准备点 -> 两段相切圆弧 S 弯倒车入库 -> 停稳 5.3s
   （斜坡泊车降低倒车速度至 <= 0.8 m/s 并传递 15° 坡度角激活重力前馈与驻车锁）；
4. 异形泊车 (23)：按任意斜角车位 `slot_yaw_rad` 对齐切入弧线，自适应求解最小转弯半径连接段；
5. 内置 OBB 邻车安全包络校验函数，便于学生在接入 SDK 后依据实车长宽微调转弯半径。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Sequence, Tuple

from src.driving.geometry import Waypoint2D, distance_2d, resample_polyline, world_to_vehicle_frame


class ParkingType(str, Enum):
    VERTICAL = "VERTICAL"           # 21 垂直车道泊车
    PARALLEL = "PARALLEL"           # 22 平行车道泊车
    IRREGULAR = "IRREGULAR"         # 23 异形车道泊车（斜向车位）
    SLOPE_PARALLEL = "SLOPE_PARALLEL"  # 24 斜坡泊车（15° 平行）


@dataclass(frozen=True)
class ParkingSlotSpec:
    """目标可用车位几何定义（从任务观测/障碍物 PAPKING_SLOT=30 解析得到）。"""

    slot_type: ParkingType
    center_x: float
    center_y: float
    slot_yaw_rad: float         # 车位停稳后期望车头朝向（世界系弧度）
    lane_yaw_rad: float         # 车位旁主行车道方向（世界系弧度）
    slot_length_m: float = 5.6
    slot_width_m: float = 2.6
    pitch_deg: float = 0.0      # 24 斜坡泊车为 ±15.0°
    slot_on_right_side: bool = True  # 车位位于行驶车道右侧（True）或左侧（False）
    reverse_straight_m: float = 2.0


@dataclass
class ParkingSegment:
    """泊车单段轨迹（前移准备段或倒车入库段）。"""

    name: str
    reverse: bool
    target_speed_mps: float
    waypoints: List[Waypoint2D]
    pitch_deg: float = 0.0


@dataclass
class ParkingPlan:
    slot: ParkingSlotSpec
    segments: List[ParkingSegment] = field(default_factory=list)
    hold_duration_s: float = 5.3  # 规则要求停稳 5.0s，保留 0.3s 裕度


def _slot_local_to_world(
    slot: ParkingSlotSpec, lx: float, ly: float
) -> Tuple[float, float]:
    """将车位局部坐标（原点在车位中心，+lx 沿车位停稳车头朝向，+ly 沿左侧）转世界坐标。"""
    c = math.cos(slot.slot_yaw_rad)
    s = math.sin(slot.slot_yaw_rad)
    return (
        slot.center_x + lx * c - ly * s,
        slot.center_y + lx * s + ly * c,
    )


def _sample_arc(
    cx: float,
    cy: float,
    radius: float,
    theta_start: float,
    theta_end: float,
    step_m: float = 0.25,
) -> List[Tuple[float, float]]:
    arc_len = abs(theta_end - theta_start) * radius
    n = max(4, int(math.ceil(arc_len / max(0.05, step_m))))
    return [
        (
            cx + radius * math.cos(theta_start + (theta_end - theta_start) * (i / n)),
            cy + radius * math.sin(theta_start + (theta_end - theta_start) * (i / n)),
        )
        for i in range(n + 1)
    ]


class GeometricParkingPlanner:
    """四类泊车统一几何轨迹规划器（可按实测车长/轴距/最小转弯半径参数化配置）。"""

    def __init__(
        self,
        *,
        min_turn_radius_m: float = 4.8,
        vehicle_length_m: float = 4.814,  # 2026-12-03 Gate-1 真实平台实测车长
        vehicle_width_m: float = 2.18,    # 2026-12-03 Gate-1 真实平台实测车宽
        step_m: float = 0.25,
    ) -> None:
        self.min_turn_radius_m = min_turn_radius_m
        self.vehicle_length_m = vehicle_length_m
        self.vehicle_width_m = vehicle_width_m
        self.step_m = step_m

    def plan(self, ego_x: float, ego_y: float, slot: ParkingSlotSpec) -> ParkingPlan:
        if slot.slot_type == ParkingType.VERTICAL:
            return self._plan_vertical(ego_x, ego_y, slot)
        if slot.slot_type in (ParkingType.PARALLEL, ParkingType.SLOPE_PARALLEL):
            return self._plan_parallel(ego_x, ego_y, slot)
        if slot.slot_type == ParkingType.IRREGULAR:
            return self._plan_irregular(ego_x, ego_y, slot)
        raise ValueError(f"不支持的泊车类型: {slot.slot_type}")

    def _plan_vertical(self, ego_x: float, ego_y: float, slot: ParkingSlotSpec) -> ParkingPlan:
        """21 垂直车道泊车：前进到库口前方准备点 -> 90° 圆弧倒车 -> 直线回正至库心。"""
        r = max(self.min_turn_radius_m, 4.8)
        # 在车位局部系中：+lx 朝向车位外通道（倒车入库后车头朝通道），库口约在 lx = +3.2m
        # 若车位在行车道右侧，行车方向沿车位局部 +ly（或 -ly）
        side_sign = 1.0 if slot.slot_on_right_side else -1.0
        straight_exit_x = 2.2  # 直线段从 lx = 2.2m 倒至 lx = 0.0m

        # 倒车圆弧圆心位于 (straight_exit_x, side_sign * r)
        # 准备点（行车道中线）位于 (straight_exit_x + r, side_sign * r)
        prep_local = (straight_exit_x + r, side_sign * r)
        prep_world = _slot_local_to_world(slot, *prep_local)

        # 段1：从当前车位前移至准备点
        approach_pts = resample_polyline([(ego_x, ego_y), prep_world], step_m=self.step_m)

        # 段2：90° 圆弧倒车（从准备点到 (straight_exit_x, 0)）+ 直线回正至 (0, 0)
        arc_cx, arc_cy = straight_exit_x, side_sign * r
        if side_sign > 0:
            # 从角 0° (straight_exit_x+r, r) 顺时针扫至 -90° (straight_exit_x, 0)
            arc_local = _sample_arc(arc_cx, arc_cy, r, 0.0, -0.5 * math.pi, self.step_m)
        else:
            # 从角 0° (straight_exit_x+r, -r) 逆时针扫至 +90° (straight_exit_x, 0)
            arc_local = _sample_arc(arc_cx, arc_cy, r, 0.0, 0.5 * math.pi, self.step_m)

        reverse_local = arc_local + [(straight_exit_x * (1.0 - k / 10.0), 0.0) for k in range(1, 11)]
        reverse_world = [_slot_local_to_world(slot, lx, ly) for lx, ly in reverse_local]
        reverse_wps = resample_polyline(reverse_world, step_m=self.step_m)

        return ParkingPlan(
            slot=slot,
            segments=[
                ParkingSegment("vertical_approach", reverse=False, target_speed_mps=2.2, waypoints=approach_pts),
                ParkingSegment("vertical_reverse_in", reverse=True, target_speed_mps=1.1, waypoints=reverse_wps),
            ],
        )

    def _plan_parallel(self, ego_x: float, ego_y: float, slot: ParkingSlotSpec) -> ParkingPlan:
        """22 平行车道泊车 & 24 斜坡泊车（15°）：前进并行点 -> 双相切圆弧 S 弯倒车入位。"""
        # 在车位局部系中：+lx 与行车道同向，车位在车道右侧则行车道位于局部 +ly 侧
        lane_lat = 3.2 if slot.slot_on_right_side else -3.2
        r = max(self.min_turn_radius_m, 5.2)

        # 对称双圆弧 S 弯几何解析解：
        # 需横向位移 |lane_lat|，两段等半径圆弧夹角 alpha 满足 2 * r * (1 - cos(alpha)) = |lane_lat|
        cos_alpha = max(-0.99, min(0.99, 1.0 - abs(lane_lat) / (2.0 * r)))
        alpha = math.acos(cos_alpha)
        long_span = 2.0 * r * math.sin(alpha)  # 准备点比车位中心靠前 long_span 米

        prep_world = _slot_local_to_world(slot, long_span, lane_lat)
        approach_pts = resample_polyline([(ego_x, ego_y), prep_world], step_m=self.step_m)

        # 第一段圆弧：以 (long_span, lane_lat - sign*r) 为圆心，从准备点倒车偏转 alpha
        sign = 1.0 if lane_lat > 0 else -1.0
        c1_x, c1_y = long_span, lane_lat - sign * r
        if sign > 0:
            arc1 = _sample_arc(c1_x, c1_y, r, 0.5 * math.pi, 0.5 * math.pi + alpha, self.step_m)
            # 第二段圆弧：以 (0, +r) 为圆心，切点连回库心 (0, 0)
            arc2 = _sample_arc(0.0, r, r, -0.5 * math.pi + alpha, -0.5 * math.pi, self.step_m)
        else:
            arc1 = _sample_arc(c1_x, c1_y, r, -0.5 * math.pi, -0.5 * math.pi - alpha, self.step_m)
            arc2 = _sample_arc(0.0, -r, r, 0.5 * math.pi - alpha, 0.5 * math.pi, self.step_m)

        reverse_local = arc1 + arc2[1:]
        reverse_world = [_slot_local_to_world(slot, lx, ly) for lx, ly in reverse_local]
        reverse_wps = resample_polyline(reverse_world, step_m=self.step_m)

        is_slope = slot.slot_type == ParkingType.SLOPE_PARALLEL or abs(slot.pitch_deg) > 1.0
        rev_speed = 0.75 if is_slope else 1.0

        return ParkingPlan(
            slot=slot,
            segments=[
                ParkingSegment(
                    "parallel_approach",
                    reverse=False,
                    target_speed_mps=1.8 if is_slope else 2.2,
                    waypoints=approach_pts,
                    pitch_deg=slot.pitch_deg,
                ),
                ParkingSegment(
                    "parallel_s_reverse",
                    reverse=True,
                    target_speed_mps=rev_speed,
                    waypoints=reverse_wps,
                    pitch_deg=slot.pitch_deg,
                ),
            ],
        )

    def _plan_irregular(self, ego_x: float, ego_y: float, slot: ParkingSlotSpec) -> ParkingPlan:
        """23 异形（斜向）车道泊车：按车位真实偏转角 slot_yaw_rad 与行车道夹角生成适配圆弧倒车。"""
        delta_yaw = abs(math.atan2(math.sin(slot.slot_yaw_rad - slot.lane_yaw_rad), math.cos(slot.slot_yaw_rad - slot.lane_yaw_rad)))
        # 夹角限制在 [25°, 110°] 之间生成自然斜向切入弧
        turn_angle = max(math.radians(25.0), min(math.radians(110.0), delta_yaw))
        r = max(self.min_turn_radius_m, 4.8)
        side_sign = 1.0 if slot.slot_on_right_side else -1.0
        straight_exit_x = slot.reverse_straight_m

        arc_cx, arc_cy = straight_exit_x, side_sign * r
        if side_sign > 0:
            theta_end = -0.5 * math.pi
            theta_start = theta_end + turn_angle
        else:
            theta_end = 0.5 * math.pi
            theta_start = theta_end - turn_angle

        arc_local = _sample_arc(arc_cx, arc_cy, r, theta_start, theta_end, self.step_m)
        prep_world = _slot_local_to_world(slot, *arc_local[0])
        approach_pts = resample_polyline([(ego_x, ego_y), prep_world], step_m=self.step_m)

        reverse_local = arc_local + [(straight_exit_x * (1.0 - k / 8.0), 0.0) for k in range(1, 9)]
        reverse_world = [_slot_local_to_world(slot, lx, ly) for lx, ly in reverse_local]
        reverse_wps = resample_polyline(reverse_world, step_m=self.step_m)

        return ParkingPlan(
            slot=slot,
            segments=[
                ParkingSegment("irregular_approach", reverse=False, target_speed_mps=2.0, waypoints=approach_pts),
                ParkingSegment("irregular_reverse_in", reverse=True, target_speed_mps=0.95, waypoints=reverse_wps),
            ],
        )

    def check_plan_clearance(
        self, plan: ParkingPlan, obstacle_centers_xy: Sequence[Tuple[float, float]], min_clearance_m: float = 0.35
    ) -> bool:
        """在车体局部坐标系下检查膨胀 OBB 矩形包络（覆盖中心、侧边与四角），防止漏检侧擦与重叠。"""
        if not obstacle_centers_xy:
            return True
        half_l = 0.5 * self.vehicle_length_m + min_clearance_m
        half_w = 0.5 * self.vehicle_width_m + min_clearance_m
        for seg in plan.segments:
            for wp in seg.waypoints:
                for ox, oy in obstacle_centers_xy:
                    lx, ly = world_to_vehicle_frame(wp.x, wp.y, wp.yaw_rad, ox, oy)
                    if abs(lx) <= half_l and abs(ly) <= half_w:
                        return False
        return True
