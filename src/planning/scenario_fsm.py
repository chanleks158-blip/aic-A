"""27 道场景元素题 + 5 条连续道路规则行为状态机（离线参考基线）。

严格映射附件一（P5–P14）与附件二（P15–P31）全部精准规则阈值：
- 红灯 10m 进入检测区 -> 目标停在距停止线 1.5m（安全落在 0~3m 区间，杜绝 20 分扣分）；
- 25 绿灯禁行 -> 绿灯时仍检测路口出口净空，阻塞则停止线外等候（防 20*v 重扣）；
- 20 有行人右转 -> 行人进入冲突包络无条件刹停礼让（防触碰行人直接 0 分）；
- 19 无保护左转 / 17 无灯丁字路口 -> 对向/横向交通流 TTC 间隙博弈；
- 02/04/16 定点驻车 -> 停稳 5.3s（规则 5s）误差收敛 <= 0.12m（规则免费区 0.2m）；
- 14/15 超车 -> 仅允许左侧高速道超车（禁止低速道超车），校验安全间距后并线；
- 连续道路恢复守卫 -> 防死循环重开（每元素最多主动重开 2 次），仅极端卡死才触发跳关。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence

from src.adapters.schemas import ObstacleInfo, ObstacleType, TrafficLightState
from src.driving.geometry import Waypoint2D, world_to_vehicle_frame


class BehaviorState(str, Enum):
    CRUISE = "CRUISE"
    FOLLOW_5M = "FOLLOW_5M"
    EMERGENCY_STOP_5M = "EMERGENCY_STOP_5M"
    STOP_HOLD_5S = "STOP_HOLD_5S"
    RED_LIGHT_STOP = "RED_LIGHT_STOP"
    GREEN_BLOCKED_WAIT = "GREEN_BLOCKED_WAIT"
    PEDESTRIAN_YIELD = "PEDESTRIAN_YIELD"
    GAP_YIELD_WAIT = "GAP_YIELD_WAIT"
    LEFT_OVERTAKE = "LEFT_OVERTAKE"
    LANE_CHANGE_TARGET = "LANE_CHANGE_TARGET"
    PARKING_MANEUVER = "PARKING_MANEUVER"


@dataclass
class UrbanRuleInput:
    """每一仿真步喂给规则状态机的标准化感知汇总（均来自附件五合法允许字段）。"""

    scenario_name: str
    ego_x: float
    ego_y: float
    ego_yaw_rad: float
    ego_speed_mps: float
    ego_length_m: float = 4.6
    ego_width_m: float = 2.0
    pitch_deg: float = 0.0
    # 路况/信号与任务目标信息
    posted_speed_limit_kmh: float = 60.0
    traffic_light_state: Optional[TrafficLightState] = None
    dist_front_to_stop_line_m: Optional[float] = None  # 车头距停止线纵向距离
    dist_center_to_goal_stop_m: Optional[float] = None  # 02停止 / 16坡道驻车 车中心距指定停车点距离
    need_exact_stop_5s: bool = False
    is_emergency_stop_task: bool = False
    is_unprotected_left_or_t_junction: bool = False
    intersection_exit_clear_length_m: Optional[float] = None  # 出口车道前方可用容纳长度
    must_change_to_left_lane: bool = False
    must_change_to_right_lane: bool = False
    allow_left_overtake: bool = False
    left_lane_exists_and_dash: bool = False
    obstacles: Sequence[ObstacleInfo] = field(default_factory=tuple)
    junction_path: Sequence[Waypoint2D] = ()


@dataclass
class BehaviorDecision:
    state: BehaviorState
    target_speed_mps: float
    speed_limit_mps: float
    force_hold_stop: bool = False
    request_lane_shift_m: float = 0.0  # >0 左变道, <0 右变道
    lead_distance_m: Optional[float] = None
    lead_speed_mps: Optional[float] = None
    exact_stop_gap_m: Optional[float] = None
    reason: str = ""


class UrbanScenarioFSM:
    """城市道路 27 元素与 5 连续场景统一规则行为决策状态机。"""

    def __init__(
        self,
        *,
        speed_safety_margin_kmh: float = 6.0,
        comfort_decel_mps2: float = 2.6,
        stop_hold_target_s: float = 5.3,
    ) -> None:
        self.speed_safety_margin_kmh = speed_safety_margin_kmh
        self.comfort_decel_mps2 = comfort_decel_mps2
        self.stop_hold_target_s = stop_hold_target_s
        self._hold_elapsed_s = 0.0
        self._hold_completed = False

    def reset_for_new_element(self) -> None:
        self._hold_elapsed_s = 0.0
        self._hold_completed = False

    def _safe_braking_speed(self, dist_m: float) -> float:
        if dist_m <= 0.08:
            return 0.0
        return math.sqrt(max(0.0, 2.0 * self.comfort_decel_mps2 * dist_m))

    def _find_closest_front_vehicle(
        self, inp: UrbanRuleInput, lateral_band_m: float = 1.8, max_range_m: float = 45.0
    ) -> tuple[Optional[float], Optional[float]]:
        """查找同车道前方最近机动车（中心距与纵向速度）。"""
        best_dist: Optional[float] = None
        best_v: Optional[float] = None
        for obs in inp.obstacles:
            if obs.type not in (
                ObstacleType.CAR,
                ObstacleType.TRUCK,
                ObstacleType.BUS,
                ObstacleType.SPECIAL_VEHICLE,
                ObstacleType.DYNAMIC,
            ):
                continue
            lx, ly = world_to_vehicle_frame(inp.ego_x, inp.ego_y, inp.ego_yaw_rad, obs.pos_x, obs.pos_y)
            if 0.5 < lx <= max_range_m and abs(ly) <= lateral_band_m:
                if best_dist is None or lx < best_dist:
                    best_dist = lx
                    # 将障碍物世界速度投影到自车航向
                    best_v = obs.vel_x * math.cos(inp.ego_yaw_rad) + obs.vel_y * math.sin(inp.ego_yaw_rad)
        return best_dist, best_v

    def _has_pedestrian_conflict(self, inp: UrbanRuleInput) -> bool:
        """20 有行人右转：检测前方及右侧斑马线盲区行人（含自行车/骑手）。"""
        for obs in inp.obstacles:
            if obs.type not in (ObstacleType.PEDESTRIAN, ObstacleType.RIDER, ObstacleType.BICYCLE):
                continue
            lx, ly = world_to_vehicle_frame(inp.ego_x, inp.ego_y, inp.ego_yaw_rad, obs.pos_x, obs.pos_y)
            # 前方 0~16m、左右 4.5m 内存在行人或骑手正在接近自车路径
            if -1.0 <= lx <= 16.0 and abs(ly) <= 4.5:
                return True
        return False

    def _has_oncoming_or_cross_conflict(self, inp: UrbanRuleInput) -> bool:
        """19 无保护左转 / 17 无灯丁字路口：检测路口冲突区 3.5 秒 TTC 内来车。"""
        for obs in inp.obstacles:
            if obs.type not in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.MOTORCYCLE):
                continue
            lx, ly = world_to_vehicle_frame(inp.ego_x, inp.ego_y, inp.ego_yaw_rad, obs.pos_x, obs.pos_y)
            speed_obs = math.hypot(obs.vel_x, obs.vel_y)
            if inp.junction_path:
                # 使用未来车身走廊检查两车是否同时占用相同空间。邻道静止车辆仍由常规跟车判断。
                if abs(lx)>60 or abs(ly)>35:
                    continue
                start_s=inp.junction_path[0].s_m
                approach_speed=max(2.2,abs(inp.ego_speed_mps))
                for wp in inp.junction_path:
                    arrival=(wp.s_m-start_s)/approach_speed
                    if arrival>3.8:
                        break
                    vx=obs.vel_x*math.cos(wp.yaw_rad)+obs.vel_y*math.sin(wp.yaw_rad)
                    vy=-obs.vel_x*math.sin(wp.yaw_rad)+obs.vel_y*math.cos(wp.yaw_rad)
                    # 行经同向车道的车辆由跟车距离闭环处理。
                    if speed_obs>0.5 and abs(vy)<0.45 and vx>=-0.45:
                        continue
                    ox=obs.pos_x+arrival*obs.vel_x
                    oy=obs.pos_y+arrival*obs.vel_y
                    forward,side=world_to_vehicle_frame(wp.x,wp.y,wp.yaw_rad,ox,oy)
                    longitudinal=abs(vx)/speed_obs if speed_obs>0.5 else 1.0
                    lateral=abs(vy)/speed_obs if speed_obs>0.5 else 0.0
                    half_length=3.7 if obs.type in (ObstacleType.TRUCK,ObstacleType.BUS) else 2.4
                    if (abs(forward)<inp.ego_length_m/2+half_length*longitudinal+1.1*lateral+0.5
                            and abs(side)<inp.ego_width_m/2+half_length*lateral+1.1*longitudinal+0.25):
                        return True
                continue
            # 在路口前方 2~28m、横向 18m 内高速接近路口中心的车辆
            if 1.0 <= lx <= 28.0 and abs(ly) <= 18.0:
                if abs(ly) <= 6.0:
                    return True
                if speed_obs > 1.0:
                    # 估算到达自车纵向走廊的时间
                    ttc = abs(ly) / speed_obs
                    if ttc < 3.5:
                        return True
        return False

    def _is_left_lane_safe_for_overtake(self, inp: UrbanRuleInput, lane_width_m: float = 3.5) -> bool:
        """检查左侧高速车道前后 [-12m, +22m] 是否无遮挡冲突车辆。"""
        if not inp.left_lane_exists_and_dash:
            return False
        for obs in inp.obstacles:
            if obs.type in (ObstacleType.STATIC, ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS):
                lx, ly = world_to_vehicle_frame(inp.ego_x, inp.ego_y, inp.ego_yaw_rad, obs.pos_x, obs.pos_y)
                # 左侧车道中心约在 ly = +lane_width_m
                if abs(ly - lane_width_m) <= 1.8 and -12.0 <= lx <= 22.0:
                    return False
        return True

    def decide(self, inp: UrbanRuleInput, dt_s: float = 0.05) -> BehaviorDecision:
        # 规则限速减去安全裕度，防止超速扣 10 分或限速题 20*(v_max - v_limit) 重罚
        eff_limit_kmh = max(10.0, inp.posted_speed_limit_kmh - self.speed_safety_margin_kmh)
        speed_limit_mps = eff_limit_kmh / 3.6
        cruise_mps = speed_limit_mps * 0.92

        # 1. 最高优先级安全红线：行人冲突无条件停车礼让（20题触碰行人直接0分）
        if self._has_pedestrian_conflict(inp):
            return BehaviorDecision(
                state=BehaviorState.PEDESTRIAN_YIELD,
                target_speed_mps=0.0,
                speed_limit_mps=speed_limit_mps,
                force_hold_stop=abs(inp.ego_speed_mps) < 0.3,
                reason="检测到斑马线/冲突区行人，零容忍停车礼让",
            )

        # 2. 红黄灯 0~3m 停止线窗口控制（P11–14：车头 10m 内入检，目标停在 1.5m）
        if inp.traffic_light_state in (TrafficLightState.RED, TrafficLightState.YELLOW):
            if inp.dist_front_to_stop_line_m is not None and -0.2 <= inp.dist_front_to_stop_line_m <= 30.0:
                stop_margin = inp.dist_front_to_stop_line_m - 1.5  # 瞄准 1.5m 中点
                if stop_margin <= 0.15:
                    return BehaviorDecision(
                        state=BehaviorState.RED_LIGHT_STOP,
                        target_speed_mps=0.0,
                        speed_limit_mps=speed_limit_mps,
                        force_hold_stop=True,
                        reason=f"红/黄灯停稳于停止线前 {inp.dist_front_to_stop_line_m:.2f}m（规则窗口 0~3m）",
                    )
                return BehaviorDecision(
                    state=BehaviorState.RED_LIGHT_STOP,
                    target_speed_mps=min(cruise_mps, self._safe_braking_speed(stop_margin)),
                    speed_limit_mps=speed_limit_mps,
                    reason="红/黄灯平顺减速逼近 0~3m 停止线窗口",
                )

        # 3. 25 绿灯禁行：绿灯但路口出口阻塞，严禁驶入造成阻塞（防 20*v 扣分）
        if (
            inp.traffic_light_state == TrafficLightState.GREEN
            and inp.dist_front_to_stop_line_m is not None
            and 0.0 <= inp.dist_front_to_stop_line_m <= 25.0
            and inp.intersection_exit_clear_length_m is not None
            and inp.intersection_exit_clear_length_m < 1.5 * inp.ego_length_m
        ):
            stop_margin = inp.dist_front_to_stop_line_m - 1.5
            return BehaviorDecision(
                state=BehaviorState.GREEN_BLOCKED_WAIT,
                target_speed_mps=0.0 if stop_margin <= 0.2 else min(cruise_mps, self._safe_braking_speed(stop_margin)),
                speed_limit_mps=speed_limit_mps,
                force_hold_stop=stop_margin <= 0.2,
                reason=f"绿灯禁行保护：出口仅剩 {inp.intersection_exit_clear_length_m:.1f}m，停止线外等待疏通",
            )

        # 4. 17 丁字路口 / 19 无保护左转 冲突间隙判断
        if inp.is_unprotected_left_or_t_junction and self._has_oncoming_or_cross_conflict(inp):
            return BehaviorDecision(
                state=BehaviorState.GAP_YIELD_WAIT,
                target_speed_mps=0.0,
                speed_limit_mps=speed_limit_mps,
                force_hold_stop=abs(inp.ego_speed_mps) < 0.25,
                reason="无保护路口检测到冲突车流，等待安全 TTC 间隙",
            )

        # 5. 02 车辆停止 / 16 上下坡驻车(15°) 定点停稳 5s（误差免费区 0.2m）
        if inp.need_exact_stop_5s and inp.dist_center_to_goal_stop_m is not None and not self._hold_completed:
            d_goal = inp.dist_center_to_goal_stop_m
            if d_goal <= 0.14:
                if abs(inp.ego_speed_mps) <= 0.08:
                    self._hold_elapsed_s += dt_s
                    if self._hold_elapsed_s >= self.stop_hold_target_s:
                        self._hold_completed = True
                return BehaviorDecision(
                    state=BehaviorState.STOP_HOLD_5S,
                    target_speed_mps=0.0,
                    speed_limit_mps=speed_limit_mps,
                    force_hold_stop=True,
                    reason=f"定点驻车保持中 {self._hold_elapsed_s:.1f}/{self.stop_hold_target_s:.1f}s (e={d_goal:.2f}m)",
                )
            if d_goal <= 30.0:
                return BehaviorDecision(
                    state=BehaviorState.STOP_HOLD_5S,
                    target_speed_mps=min(cruise_mps, self._safe_braking_speed(d_goal)),
                    speed_limit_mps=speed_limit_mps,
                    reason=f"定点停车平滑逼近，剩余 {d_goal:.2f}m",
                )

        # 6. 前车识别：04 紧急停止(停在距前车中心 5m 保持 5s) / 14&15 左侧超车 / 03 跟车(>=5m)
        lead_dist, lead_v = self._find_closest_front_vehicle(inp)
        if lead_dist is not None:
            if inp.is_emergency_stop_task:
                gap_err = abs(lead_dist - 5.0)
                if lead_v is not None and lead_v < 0.2 and gap_err <= 0.16 and abs(inp.ego_speed_mps) <= 0.08:
                    self._hold_elapsed_s += dt_s
                    return BehaviorDecision(
                        state=BehaviorState.EMERGENCY_STOP_5M,
                        target_speed_mps=0.0,
                        speed_limit_mps=speed_limit_mps,
                        force_hold_stop=True,
                        lead_distance_m=lead_dist,
                        lead_speed_mps=lead_v,
                        exact_stop_gap_m=5.0,
                        reason=f"紧急停止距前车 {lead_dist:.2f}m 保持 {self._hold_elapsed_s:.1f}s",
                    )
                return BehaviorDecision(
                    state=BehaviorState.EMERGENCY_STOP_5M,
                    target_speed_mps=cruise_mps,
                    speed_limit_mps=speed_limit_mps,
                    lead_distance_m=lead_dist,
                    lead_speed_mps=lead_v,
                    exact_stop_gap_m=5.0,
                    reason="紧急停止跟车模式，瞄准前车中心后 5.0m",
                )

            # 14/15 题：仅允许从左侧高速车道超车，严禁右侧低速道超车
            if inp.allow_left_overtake and lead_dist < max(39.0, 5.0 * inp.ego_speed_mps) and (lead_v or 0.0) < cruise_mps * 0.75:
                if self._is_left_lane_safe_for_overtake(inp):
                    return BehaviorDecision(
                        state=BehaviorState.LEFT_OVERTAKE,
                        target_speed_mps=cruise_mps,
                        speed_limit_mps=speed_limit_mps,
                        request_lane_shift_m=+3.5,
                        reason="前方慢车且左侧高速车道安全，发起左超变道",
                    )

            return BehaviorDecision(
                state=BehaviorState.FOLLOW_5M,
                target_speed_mps=cruise_mps,
                speed_limit_mps=speed_limit_mps,
                lead_distance_m=lead_dist,
                lead_speed_mps=lead_v,
                reason=f"安全跟车保持 >=5m 间隔（当前 {lead_dist:.1f}m）",
            )

        # 7. 11变道 / 12辅路 / 26汇入 / 27切出 强制目标车道切换
        if inp.must_change_to_left_lane and inp.left_lane_exists_and_dash:
            return BehaviorDecision(
                state=BehaviorState.LANE_CHANGE_TARGET,
                target_speed_mps=min(cruise_mps, 8.5),
                speed_limit_mps=speed_limit_mps,
                request_lane_shift_m=+3.5,
                reason="切换至终点所在左侧目标车道",
            )
        if inp.must_change_to_right_lane:
            return BehaviorDecision(
                state=BehaviorState.LANE_CHANGE_TARGET,
                target_speed_mps=min(cruise_mps, 8.5),
                speed_limit_mps=speed_limit_mps,
                request_lane_shift_m=-3.5,
                reason="切换至终点所在右侧目标车道/匝道/辅路",
            )

        return BehaviorDecision(
            state=BehaviorState.CRUISE,
            target_speed_mps=cruise_mps,
            speed_limit_mps=speed_limit_mps,
            reason="正常平顺巡航",
        )


class ContinuousSceneRecoveryGuard:
    """连续道路自动重开/跳关策略守卫（PDF P16）。

    原则：
    - 严禁人工干预；仅由算法按状态触发官方 retry/skip API；
    - 某元素连续停滞 >= stall_timeout_s 或即将超时前，优先触发 retry（最多 max_retries 次）；
    - 仅当重开次数耗尽仍完全卡死且后续仍有未完成高分元素时，才触发 skip 止损。
    """

    def __init__(self, max_retries_per_element: int = 2, stall_timeout_s: float = 18.0) -> None:
        self.max_retries_per_element = max_retries_per_element
        self.stall_timeout_s = stall_timeout_s
        self._retry_counts: dict[str, int] = {}
        self._stall_elapsed_s = 0.0

    def update(
        self,
        *,
        element_id: str,
        speed_mps: float,
        is_intentional_wait: bool,
        element_used_time_s: float,
        element_time_limit_s: float,
        dt_s: float,
        remaining_elements_count: int,
        is_movement_stalled: bool = False,
    ) -> str:
        """返回 'NONE' | 'RETRY' | 'SKIP'。"""
        if abs(speed_mps) < 0.08 and not is_intentional_wait:
            self._stall_elapsed_s += dt_s
        else:
            self._stall_elapsed_s = 0.0

        near_timeout = element_used_time_s >= max(10.0, element_time_limit_s - 6.0)
        is_deadlocked = self._stall_elapsed_s >= self.stall_timeout_s or near_timeout or is_movement_stalled
        if not is_deadlocked:
            return "NONE"

        self._stall_elapsed_s = 0.0
        used_retries = self._retry_counts.get(element_id, 0)
        if used_retries < self.max_retries_per_element:
            self._retry_counts[element_id] = used_retries + 1
            return "RETRY"

        if remaining_elements_count > 0:
            return "SKIP"
        return "NONE"
