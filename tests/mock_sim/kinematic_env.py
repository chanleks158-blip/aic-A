"""离线 2D 自行车运动学 Mock 仿真器（明确标注 MOCK，仅用于无 SDK 阶段验证算法闭环）。

合规声明：
- 本仿真器仅用于离线单元测试验证控制律稳定性、泊车入库精度与多车调度逻辑；
- 严禁将任何 Mock 仿真结果当作真实比赛/训练平台成绩汇报。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.adapters.schemas import GearMode, VehicleControlCmd
from src.driving.geometry import CoordinateConvention, wrap_angle_rad


@dataclass
class MockCarState:
    x: float
    y: float
    yaw_rad: float
    speed_mps: float = 0.0
    accel_mps2: float = 0.0
    gear: GearMode = GearMode.DRIVE


class KinematicBicycleMockEnv:
    """简化 2D 自行车模型（含坡度重力与最大加减速物理约束）。"""

    def __init__(
        self,
        *,
        wheelbase_m: float = 2.75,
        max_accel_mps2: float = 4.8,
        max_brake_mps2: float = 6.5,
        convention: CoordinateConvention | None = None,
    ) -> None:
        self.wheelbase_m = wheelbase_m
        self.max_accel_mps2 = max_accel_mps2
        self.max_brake_mps2 = max_brake_mps2
        self.convention = convention or CoordinateConvention()

    def step(
        self,
        state: MockCarState,
        cmd: VehicleControlCmd,
        dt_s: float = 0.05,
        pitch_deg: float = 0.0,
    ) -> MockCarState:
        g_slope = 9.81 * math.sin(math.radians(pitch_deg))

        if cmd.gear == GearMode.PARKING:
            # 驻车锁死（含坡道驻车能力）
            new_v = 0.0
            accel = (new_v - state.speed_mps) / max(1e-3, dt_s)
            return MockCarState(state.x, state.y, state.yaw_rad, 0.0, accel, GearMode.PARKING)

        direction = -1.0 if cmd.gear == GearMode.REVERSE else 1.0
        drive_a = cmd.throttle * self.max_accel_mps2
        brake_a = cmd.brake * self.max_brake_mps2

        # 速度大小演化（坡道上坡阻力为正方向 -g_slope）
        v_mag = abs(state.speed_mps)
        net_a = drive_a - brake_a - direction * g_slope - 0.02 * v_mag
        if cmd.brake > 0.05 and v_mag + net_a * dt_s <= 0.0:
            new_v_mag = 0.0
        else:
            new_v_mag = max(0.0, v_mag + net_a * dt_s)

        signed_v = direction * new_v_mag
        actual_accel = (new_v_mag - v_mag) / max(1e-3, dt_s)

        # 将 SDK steering 指令还原为数学左正右负前轮转角
        steer_norm = -cmd.steering if self.convention.steer_right_positive else cmd.steering
        delta_rad = max(-1.0, min(1.0, steer_norm)) * self.convention.max_steer_angle_rad

        new_x = state.x + signed_v * math.cos(state.yaw_rad) * dt_s
        new_y = state.y + signed_v * math.sin(state.yaw_rad) * dt_s
        new_yaw = wrap_angle_rad(state.yaw_rad + (signed_v / self.wheelbase_m) * math.tan(delta_rad) * dt_s)

        return MockCarState(
            x=new_x,
            y=new_y,
            yaw_rad=new_yaw,
            speed_mps=signed_v,
            accel_mps2=actual_accel,
            gear=cmd.gear,
        )
