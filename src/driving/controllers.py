"""单车横纵向控制参考基线库（Pure Pursuit / Stanley / 带坡度前馈与平顺限幅 PID）。

合规说明（AI_USAGE 披露）：
- 本模块为不依赖真实 SDK 的离线可运行参考基线，供本队学生在拿到 SDK 前开展离线验证与算法对比；
- [Student-Design-Point] 拿到真实平台后，本队学生须亲自开展：
  1. Pure Pursuit 预瞄系数 (k_v, l_min) 与 Stanley 增益 (k_stanley) 在 R=3m 直角弯与 3.17m 窄口中的实测对比；
  2. 纵向油门/刹车标定表、15° 坡道前馈系数 k_slope 及 5.0s 停稳防蠕行逻辑的实车闭环调试。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from src.adapters.schemas import GearMode, VehicleControlCmd
from src.driving.geometry import (
    CoordinateConvention,
    FrenetProjection,
    Waypoint2D,
    project_to_path,
    world_to_vehicle_frame,
    wrap_angle_rad,
)


@dataclass
class LateralParams:
    wheelbase_m: float = 2.75
    # Pure Pursuit 自适应预瞄参数
    pp_kv: float = 0.45
    pp_l_min_m: float = 2.6
    pp_l_max_m: float = 14.0
    pp_curvature_shrink_gain: float = 1.8
    # Stanley 参数（适用于 3.17m 水马窄口与低速精确对中）
    stanley_k: float = 1.6
    stanley_softening_v: float = 1.0
    # 转向指令变化率限幅（防止单帧猛打方向引发横向加速度超 5m/s²）
    max_steer_rate_per_s: float = 2.4


@dataclass
class LongitudinalParams:
    kp: float = 0.45
    ki: float = 0.06
    kd: float = 0.05
    integral_limit: float = 2.5
    deadband_mps: float = 0.08
    # 加速度安全限幅（PDF 规则红线 5.0 m/s²，默认压到 4.2 m/s² 吃满 +10 平顺加分并防多模态/物流扣50分）
    max_accel_mps2: float = 3.8
    max_decel_mps2: float = 3.8
    # 实测发现 Unity 车辆起步油门响应较强，限制油门/刹车上限与单秒变化率抑制加速度尖峰
    max_throttle_cmd: float = 0.55
    max_brake_cmd: float = 0.65
    max_throttle_rate_per_s: float = 0.90
    max_brake_rate_per_s: float = 1.40
    # 15° 坡道重力前馈系数：上坡增加油门/下坡补偿制动（sin(15°)≈0.2588）
    slope_ff_gain: float = 0.55
    # 跟车安全距离（规则 >= 5.0m，目标取 6.0m 留余量）
    follow_target_gap_m: float = 6.0
    follow_time_headway_s: float = 0.6
    follow_kp: float = 0.55


class PurePursuitController:
    """自适应前视 Pure Pursuit 横向控制器（支持曲率自适应缩减预瞄与倒车模式）。"""

    def __init__(
        self,
        params: Optional[LateralParams] = None,
        convention: Optional[CoordinateConvention] = None,
    ) -> None:
        self.params = params or LateralParams()
        self.convention = convention or CoordinateConvention()
        self._last_steer_cmd = 0.0

    def reset(self) -> None:
        self._last_steer_cmd = 0.0

    def compute_steering_cmd(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        speed_mps: float,
        path: Sequence[Waypoint2D],
        dt_s: float = 0.05,
        reverse: bool = False,
        hint_index: Optional[int] = None,
    ) -> tuple[float, FrenetProjection]:
        proj = project_to_path(ego_x, ego_y, ego_yaw_rad, path, hint_index=hint_index)
        abs_v = abs(speed_mps)

        # 大曲率弯道自动缩短预瞄距离，减少 R=3m 直角弯与 S 弯切内弯压线风险
        curv_scale = 1.0 / (1.0 + self.params.pp_curvature_shrink_gain * abs(proj.path_curvature))
        lookahead_m = max(
            self.params.pp_l_min_m,
            min(self.params.pp_l_max_m, (self.params.pp_l_min_m + self.params.pp_kv * abs_v) * curv_scale),
        )

        # 沿参考路径前向搜索第一个弧长 >= proj.s_m + lookahead_m 的目标点
        target_s = proj.s_m + lookahead_m
        target_wp = path[-1]
        for idx in range(proj.nearest_index, len(path)):
            if path[idx].s_m >= target_s:
                target_wp = path[idx]
                break

        # 倒车时参考朝向取车尾方向（ego_yaw + pi），再将转角符号翻转
        ref_yaw = wrap_angle_rad(ego_yaw_rad + math.pi) if reverse else ego_yaw_rad
        local_x, local_y = world_to_vehicle_frame(ego_x, ego_y, ref_yaw, target_wp.x, target_wp.y)
        ld_actual = max(0.5, math.hypot(local_x, local_y))
        alpha = math.atan2(local_y, max(0.1, local_x))
        delta_rad = math.atan2(2.0 * self.params.wheelbase_m * math.sin(alpha), ld_actual)
        if reverse:
            delta_rad = -delta_rad

        raw_cmd = self.convention.math_steer_rad_to_cmd(delta_rad)
        max_step = self.params.max_steer_rate_per_s * max(1e-3, dt_s)
        limited_cmd = max(self._last_steer_cmd - max_step, min(self._last_steer_cmd + max_step, raw_cmd))
        self._last_steer_cmd = limited_cmd
        return limited_cmd, proj


class StanleyController:
    """Stanley 横向控制器（前轴横向误差直接收敛，适合 3.17m 水马窄口精准对中）。"""

    def __init__(
        self,
        params: Optional[LateralParams] = None,
        convention: Optional[CoordinateConvention] = None,
    ) -> None:
        self.params = params or LateralParams()
        self.convention = convention or CoordinateConvention()
        self._last_steer_cmd = 0.0

    def reset(self) -> None:
        self._last_steer_cmd = 0.0

    def compute_steering_cmd(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        speed_mps: float,
        path: Sequence[Waypoint2D],
        dt_s: float = 0.05,
        hint_index: Optional[int] = None,
        lateral_limits: Optional[tuple[float, float]] = None,
    ) -> tuple[float, FrenetProjection]:
        # 计算前轴投影点（实测带 3 帧转向延迟下 0.55*L + 纯前轴 Stanley 无曲率重复前馈）
        fx = ego_x + 0.55 * self.params.wheelbase_m * math.cos(ego_yaw_rad)
        fy = ego_y + 0.55 * self.params.wheelbase_m * math.sin(ego_yaw_rad)
        proj = project_to_path(fx, fy, ego_yaw_rad, path, hint_index=hint_index)

        # 防后轮内轮差压边线（4.814m x 2.18m 车身过弯时后内轮向弯内偏移 L²/(2R)）：
        # 用宽窗口(±3.5m)平均曲率自动向外侧补偿 0~0.35m（右转 kappa<0 向左外移 +，左转 kappa>0 向右外移 -，直道为 0）
        n_path = len(path)
        i0 = max(0, proj.nearest_index - 6)
        i1 = min(n_path, proj.nearest_index + 8)
        wide_kappa = sum(path[k].curvature for k in range(i0, i1)) / max(1, i1 - i0)
        anti_offtrack_lat_m = max(-0.35, min(0.35, -3.5 * wide_kappa)) if abs(wide_kappa) > 0.025 else 0.0

        # lateral_error_m > 0 表示车在路径左侧，需要向右修正（数学左正右负 -> 负修正项）
        if lateral_limits is not None:
            anti_offtrack_lat_m=max(lateral_limits[0],min(lateral_limits[1],anti_offtrack_lat_m))
        effective_lat_err = proj.lateral_error_m - anti_offtrack_lat_m
        cross_track_term = math.atan2(
            -self.params.stanley_k * effective_lat_err,
            abs(speed_mps) + self.params.stanley_softening_v,
        )
        delta_rad = wrap_angle_rad(proj.heading_error_rad + cross_track_term)

        raw_cmd = self.convention.math_steer_rad_to_cmd(delta_rad)
        max_step = self.params.max_steer_rate_per_s * max(1e-3, dt_s)
        limited_cmd = max(self._last_steer_cmd - max_step, min(self._last_steer_cmd + max_step, raw_cmd))
        self._last_steer_cmd = limited_cmd
        return limited_cmd, proj


class LongitudinalPIDController:
    """带速度斜坡规划（加速度硬限幅）、跟车距控制与 15° 坡道前馈的纵向控制器。"""

    def __init__(self, params: Optional[LongitudinalParams] = None) -> None:
        self.params = params or LongitudinalParams()
        self._integral = 0.0
        self._prev_error = 0.0
        self._shaped_target_v = 0.0
        self._last_throttle = 0.0
        self._last_brake = 0.0
        self._initialized = False

    def reset(self, current_speed_mps: float = 0.0) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._shaped_target_v = max(0.0, current_speed_mps)
        self._last_throttle = 0.0
        self._last_brake = 0.0
        self._initialized = True

    def compute_follow_speed(
        self,
        cruise_speed_mps: float,
        lead_distance_m: Optional[float],
        lead_speed_mps: Optional[float] = None,
        exact_stop_gap_m: Optional[float] = None,
    ) -> float:
        """根据前车间距计算安全目标车速（覆盖 03跟车>=5m 与 04紧急停止5.0m定点）。"""
        if lead_distance_m is None:
            return max(0.0, cruise_speed_mps)

        lead_v = 0.0 if lead_speed_mps is None else max(0.0, lead_speed_mps)
        if exact_stop_gap_m is not None:
            # 紧急停止定点模式：平滑收敛至精确距离 exact_stop_gap_m（如 5.0m）
            err_m = lead_distance_m - exact_stop_gap_m
            if err_m <= 0.12:
                return 0.0
            # 运动学安全制动速度上限 v <= sqrt(2 * a_comfort * err_m)，避免超调和急刹
            comfort_a = 0.65 * self.params.max_decel_mps2
            v_stop = math.sqrt(max(0.0, 2.0 * comfort_a * err_m))
            return min(cruise_speed_mps, v_stop)

        # 动态跟车模式：保证间距始终 >= 5.0m（目标 6.0m + 时距）
        desired_gap = self.params.follow_target_gap_m + self.params.follow_time_headway_s * lead_v
        gap_err = lead_distance_m - desired_gap
        if lead_distance_m < 5.3:
            return max(0.0, min(lead_v - 1.5, cruise_speed_mps * 0.4))
        v_follow = lead_v + self.params.follow_kp * gap_err
        return max(0.0, min(cruise_speed_mps, v_follow))

    def compute_throttle_brake(
        self,
        current_speed_mps: float,
        raw_target_speed_mps: float,
        speed_limit_mps: float,
        dt_s: float = 0.05,
        pitch_deg: float = 0.0,
        force_hold_stop: bool = False,
    ) -> tuple[float, float, GearMode]:
        """输出 (throttle, brake, gear)，内置加速度斜坡限制器以保住 |a| <= 5m/s² 加分。"""
        dt = max(1e-3, dt_s)
        if not self._initialized:
            self.reset(current_speed_mps)

        # 驻车/定点保持 5s 锁死逻辑（兼顾 15° 上下坡防溜）
        if force_hold_stop:
            self._integral = 0.0
            self._shaped_target_v = 0.0
            if abs(current_speed_mps) <= 0.08:
                return 0.0, 1.0, GearMode.PARKING
            # 尚未完全停稳前按平顺减速度刹停，不触发急刹扣分
            return 0.0, min(0.85, max(0.35, abs(current_speed_mps) * 0.25)), GearMode.DRIVE

        # 1. 硬限速保护
        capped_target = max(0.0, min(raw_target_speed_mps, speed_limit_mps))

        # 2. 目标速度斜坡限幅：限制参考速度变化率不超过 max_accel / max_decel
        max_dv_up = self.params.max_accel_mps2 * dt
        max_dv_down = self.params.max_decel_mps2 * dt
        # 若实际速度显著滞后，则以实际速度为锚点防止积分风up与突然窜车
        anchor = min(self._shaped_target_v, current_speed_mps + 1.5) if capped_target >= current_speed_mps else max(
            self._shaped_target_v, current_speed_mps - 1.5
        )
        if capped_target > anchor:
            self._shaped_target_v = min(capped_target, anchor + max_dv_up)
        else:
            self._shaped_target_v = max(capped_target, anchor - max_dv_down)

        # 3. 坡度重力前馈（pitch_deg > 0 表示上坡，需要正向驱动力抵消重力分量）
        slope_ff = self.params.slope_ff_gain * math.sin(math.radians(pitch_deg))

        # 4. PID 反馈控制
        error = self._shaped_target_v - current_speed_mps
        if abs(error) < self.params.deadband_mps and capped_target > 0.2:
            # 死区内仅维持坡度前馈，避免油门刹车高频抖动
            if slope_ff >= 0.0:
                return min(0.85, slope_ff), 0.0, GearMode.DRIVE
            return 0.0, min(0.85, -slope_ff), GearMode.DRIVE

        self._integral = max(
            -self.params.integral_limit,
            min(self.params.integral_limit, self._integral + error * dt),
        )
        deriv = (error - self._prev_error) / dt
        self._prev_error = error

        u = self.params.kp * error + self.params.ki * self._integral + self.params.kd * deriv + slope_ff

        # 5. 分离映射并叠加变化率软启动限制，防止 Unity 车辆起步/换态产生 >5m/s² 加速度尖峰
        if u >= 0.0:
            raw_throttle = min(self.params.max_throttle_cmd, max(0.0, u))
            raw_brake = 0.0
        else:
            raw_throttle = 0.0
            raw_brake = min(self.params.max_brake_cmd, max(0.0, -u))

        max_dt_thr = self.params.max_throttle_rate_per_s * dt
        max_dt_brk = self.params.max_brake_rate_per_s * dt
        throttle = max(0.0, min(self._last_throttle + max_dt_thr, raw_throttle)) if raw_throttle > self._last_throttle else raw_throttle
        brake = max(0.0, min(self._last_brake + max_dt_brk, raw_brake)) if raw_brake > self._last_brake else raw_brake
        self._last_throttle = throttle
        self._last_brake = brake

        return throttle, brake, GearMode.DRIVE


class UnifiedVehicleController:
    """统一单车跟踪控制入口：支持按场景自动切换 Pure Pursuit（常规/弯道）与 Stanley（窄口/对中）。"""

    def __init__(
        self,
        lateral_params: Optional[LateralParams] = None,
        longitudinal_params: Optional[LongitudinalParams] = None,
        convention: Optional[CoordinateConvention] = None,
    ) -> None:
        self.convention = convention or CoordinateConvention()
        self.pp = PurePursuitController(lateral_params, self.convention)
        self.stanley = StanleyController(lateral_params, self.convention)
        self.lon = LongitudinalPIDController(longitudinal_params)

    def reset(self, current_speed_mps: float = 0.0) -> None:
        self.pp.reset()
        self.stanley.reset()
        self.lon.reset(current_speed_mps)

    def step(
        self,
        *,
        ego_x: float,
        ego_y: float,
        ego_yaw_rad: float,
        speed_mps: float,
        path: Sequence[Waypoint2D],
        target_speed_mps: float,
        speed_limit_mps: float,
        dt_s: float = 0.05,
        pitch_deg: float = 0.0,
        reverse: bool = False,
        use_stanley: bool = False,
        force_hold_stop: bool = False,
        hint_index: Optional[int] = None,
        lateral_limits: Optional[tuple[float, float]] = None,
    ) -> tuple[VehicleControlCmd, FrenetProjection]:
        if use_stanley and not reverse:
            steer_cmd, proj = self.stanley.compute_steering_cmd(
                ego_x, ego_y, ego_yaw_rad, speed_mps, path, dt_s=dt_s, hint_index=hint_index,
                lateral_limits=lateral_limits,
            )
        else:
            steer_cmd, proj = self.pp.compute_steering_cmd(
                ego_x, ego_y, ego_yaw_rad, speed_mps, path, dt_s=dt_s, reverse=reverse, hint_index=hint_index
            )

        # 大曲率弯道自动按向心加速度约束降低目标速度（a_lat = v^2 * |kappa| <= 2.8 m/s²）
        abs_kappa = abs(proj.path_curvature)
        if abs_kappa > 0.02 and not reverse:
            v_curve_cap = math.sqrt(2.8 / abs_kappa)
            effective_target = min(target_speed_mps, max(1.8, v_curve_cap))
        else:
            effective_target = target_speed_mps

        throttle, brake, gear = self.lon.compute_throttle_brake(
            current_speed_mps=abs(speed_mps),
            raw_target_speed_mps=effective_target,
            speed_limit_mps=speed_limit_mps,
            dt_s=dt_s,
            pitch_deg=-pitch_deg if reverse else pitch_deg,
            force_hold_stop=force_hold_stop,
        )
        if reverse and not force_hold_stop:
            gear = GearMode.REVERSE

        cmd = VehicleControlCmd(
            throttle=throttle,
            brake=brake,
            steering=steer_cmd,
            gear=gear,
            left_blinker=steer_cmd < -0.25 if self.convention.steer_right_positive else steer_cmd > 0.25,
            right_blinker=steer_cmd > 0.25 if self.convention.steer_right_positive else steer_cmd < -0.25,
        )
        return cmd, proj
