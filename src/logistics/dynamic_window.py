"""厂仓物流 6 辆预设直线运动动态障碍车时空窗口预测器（附件四 P40 4.3 节）。

规则机制：
- 动态障碍车（dyn_cross_w / dyn_slalom_suv / dyn_rb_bike / dyn_h0_bike / dyn_h2_truck / dyn_h3_bike）
  均满足 `props.move=true`，沿车头方向以恒速 moveSpeed 前进 moveDistance 米后停驻；
- 与 17 处静态窄口（最窄 3.17m）叠加形成单车道会车“通过时机窗口”；
- 本模块预测动态车在未来 [0, horizon_s] 内占用窄口的时间区间 [t_dyn_in, t_dyn_out]，
  对比本车预计通过区间，输出 `GO_CLEAR`、`WAIT_BEFORE_GATE` 或 `BYPASS_PARKED` 决策，
  避免 2.5m 宽运输卡车与动态车在窄口对顶碰撞（-100分）或撞移水马（-50分）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

from src.driving.geometry import distance_2d


class GateAction(str, Enum):
    GO_CLEAR = "GO_CLEAR"                # 时机窗口安全，直接精准对中通过
    WAIT_BEFORE_GATE = "WAIT_BEFORE_GATE"  # 动态车即将或正在穿越窄口，在窄口前宽阔区停车等待
    BYPASS_PARKED = "BYPASS_PARKED"      # 动态车已停驻占掉半幅（如 dyn_h2_truck / dyn_slalom_suv），按偏置借道通过


@dataclass(frozen=True)
class DynamicObstacleMotion:
    """单辆预设直线运动动态车的当前运动学参数。"""

    obstacle_id: str
    x: float
    y: float
    yaw_rad: float
    move_speed_mps: float
    remaining_distance_m: float
    length_m: float = 4.5
    width_m: float = 2.0


@dataclass(frozen=True)
class StaticNarrowGate:
    """静态障碍窄口断面（附件四 P39-40 表 4.2）。"""

    gate_id: str
    center_x: float
    center_y: float
    clear_width_m: float
    choke_radius_m: float = 6.5


@dataclass(frozen=True)
class GateWindowAdvice:
    action: GateAction
    recommended_speed_mps: float
    use_stanley_precision: bool
    wait_eta_s: float = 0.0
    reason: str = ""


def predict_linear_stop_pose(obs: DynamicObstacleMotion, t_s: float) -> Tuple[float, float, bool]:
    """预测动态车在 t_s 秒后的位置 (x, y) 以及是否已到达停驻终点。"""
    t = max(0.0, t_s)
    travel = min(max(0.0, obs.remaining_distance_m), max(0.0, obs.move_speed_mps) * t)
    stopped = travel >= max(0.0, obs.remaining_distance_m) - 1e-4 or obs.move_speed_mps <= 1e-4
    px = obs.x + travel * math.cos(obs.yaw_rad)
    py = obs.y + travel * math.sin(obs.yaw_rad)
    return px, py, stopped


def evaluate_narrow_gate_window(
    *,
    ego_dist_to_gate_m: float,
    ego_cruise_speed_mps: float,
    ego_width_m: float,
    gate: StaticNarrowGate,
    dynamic_obstacles: Sequence[DynamicObstacleMotion],
    safety_time_margin_s: float = 2.0,
    horizon_s: float = 35.0,
    dt_s: float = 0.2,
) -> GateWindowAdvice:
    """评估窄口通过时机窗口，输出安全通行速度与是否需在口前礼让等待。"""
    # 卡车过 3.17m 窄口时自动开启 Stanley 精准对中并将车速压至 <= 3.2 m/s (11.5 km/h)
    tight_gate = (gate.clear_width_m - ego_width_m) < 1.2
    pass_speed = min(ego_cruise_speed_mps, 3.2 if tight_gate else 5.0)
    v_eff = max(1.0, pass_speed)

    # 估算本车进入与驶离窄口冲突区的时间区间
    t_ego_enter = max(0.0, (ego_dist_to_gate_m - gate.choke_radius_m) / v_eff)
    t_ego_exit = max(0.5, (ego_dist_to_gate_m + gate.choke_radius_m) / v_eff)

    for obs in dynamic_obstacles:
        occ_start: Optional[float] = None
        occ_end: Optional[float] = None
        permanently_parked_in_gate = False

        steps = int(horizon_s / dt_s)
        for k in range(steps + 1):
            t = k * dt_s
            ox, oy, stopped = predict_linear_stop_pose(obs, t)
            d = distance_2d(ox, oy, gate.center_x, gate.center_y)
            in_choke = d <= (gate.choke_radius_m + 0.5 * obs.length_m)
            if in_choke:
                if occ_start is None:
                    occ_start = t
                occ_end = t
                if stopped:
                    permanently_parked_in_gate = True
                    break

        if occ_start is None or occ_end is None:
            continue

        # 情况 A：动态车已永久停驻于窄口对侧半幅（如 dyn_slalom_suv / dyn_h2_truck），需低速借道绕行
        if permanently_parked_in_gate:
            return GateWindowAdvice(
                action=GateAction.BYPASS_PARKED,
                recommended_speed_mps=min(pass_speed, 2.2),
                use_stanley_precision=True,
                wait_eta_s=0.0,
                reason=f"动态车 {obs.obstacle_id} 停驻在 {gate.gate_id} 旁，切换低速偏置借道通过",
            )

        # 情况 B：本车抢先通过无法留足 safety_time_margin_s，且两车占用区间重叠 -> 窄口前停车等待
        intervals_overlap = not (
            (t_ego_exit + safety_time_margin_s < occ_start) or (occ_end + safety_time_margin_s < t_ego_enter)
        )
        if intervals_overlap:
            return GateWindowAdvice(
                action=GateAction.WAIT_BEFORE_GATE,
                recommended_speed_mps=0.0,
                use_stanley_precision=True,
                wait_eta_s=max(0.0, occ_end + safety_time_margin_s),
                reason=(
                    f"窄口 {gate.gate_id} 时机窗口冲突：{obs.obstacle_id} 占用 "
                    f"[{occ_start:.1f}s, {occ_end:.1f}s]，本车预计 [{t_ego_enter:.1f}s, {t_ego_exit:.1f}s]，先停车礼让"
                ),
            )

    return GateWindowAdvice(
        action=GateAction.GO_CLEAR,
        recommended_speed_mps=pass_speed,
        use_stanley_precision=tight_gate,
        wait_eta_s=0.0,
        reason=f"窄口 {gate.gate_id} (净宽 {gate.clear_width_m:.2f}m) 无动态会车冲突，安全通过",
    )
