"""附件五数据模型离线契约与学生核心算法抽象基类。

说明：
1. 本文件严格依据规则 PDF 附件五（第44–48页）定义离线类型契约，仅用于解耦模块接口与纯逻辑单元测试；
2. 严禁将本文件当作未公开 SDK 的伪造实现；真实平台接入须在收到正式赛题包后由学生在适配器中映射；
3. 对 PDF 第46页的原始拼写（如 CamaraInfo、PAPKING_SLOT = 30）提供显式枚举值兼容。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional


class LineType(IntEnum):
    """PDF P44 2.2 道路线类型。"""

    MIDDLE_LINE = 1
    SIDE_LINE = 2
    SOLID_LINE = 3
    STOP_LINE = 4
    ZEBRA_CROSSING = 5
    DASH_LINE = 6


class DrivingType(IntEnum):
    """PDF P44 2.5 道路驾驶类型。"""

    MOTOR_VEHICLE_ALLOWED = 1
    NON_MOTOR_VEHICLE_ALLOWED = 2
    PEDESTRIAN_ALLOWED = 3


class TrafficSignType(IntEnum):
    """PDF P45 2.6 交通标志类型。"""

    NO_SIGN = 0
    SPEED_LIMIT_SIGN = 1
    STOP_SIGN = 2
    V2X_SIGN = 3


class GearMode(IntEnum):
    """PDF P45 3.2 档位模式。"""

    NEUTRAL = 0
    DRIVE = 1
    REVERSE = 2
    PARKING = 3


class ObstacleType(IntEnum):
    """PDF P46 5.1 障碍物类别（兼容官方PDF原文 PAPKING_SLOT 拼写与标准 PARKING_SLOT 别名）。"""

    UNKNOWN = 0
    PEDESTRIAN = 4
    CAR = 6
    STATIC = 7
    BICYCLE = 8
    ROAD_MARK = 12
    TRAFFIC_SIGN = 13
    TRAFFIC_LIGHT = 15
    RIDER = 17
    TRUCK = 18
    BUS = 19
    SPECIAL_VEHICLE = 20
    MOTORCYCLE = 21
    DYNAMIC = 22
    SPEED_LIMIT_SIGN = 26
    BICYCLE_STATIC = 27
    ROAD_OBSTACLE = 29
    PAPKING_SLOT = 30
    PARKING_SLOT = 30  # 安全别名，指向同一枚举值 30


class TrafficLightState(IntEnum):
    """PDF P47 6.1 交通灯状态。"""

    RED = 1
    GREEN = 2
    YELLOW = 3


@dataclass(frozen=True)
class Vector2:
    x: float
    y: float


@dataclass(frozen=True)
class Vector3:
    x: float
    y: float
    z: float = 0.0


@dataclass
class PoseGnss:
    """PDF P45 3.1 位姿信息（注意 ori_* 在官方模型中为角度制 degrees）。"""

    pos_x: float
    pos_y: float
    pos_z: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    vel_z: float = 0.0
    ori_x: float = 0.0
    ori_y: float = 0.0
    ori_z: float = 0.0


@dataclass
class MainVehicleInfo:
    """PDF P45-46 3.3 主车信息。"""

    main_vehicle_id: int
    speed: float
    gear: GearMode = GearMode.DRIVE
    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    length: float = 4.5
    width: float = 2.0
    height: float = 1.6
    signal_light_left_blinker: bool = False
    signal_light_right_blinker: bool = False
    signal_light_double_flash: bool = False
    signal_light_brake_light: bool = False
    signal_light_front_light: bool = False


@dataclass
class ObstacleInfo:
    """PDF P47 5.2 障碍物信息。"""

    id: int
    type: int
    pos_x: float
    pos_y: float
    pos_z: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    vel_z: float = 0.0


@dataclass
class SceneStatus:
    """PDF P47 7.1 场景状态。"""

    end_point: Vector3
    sub_scene_name: str
    time_limit: float
    used_time: float


@dataclass
class VehicleControlCmd:
    """PDF P48 7.3 车辆控制信息。"""

    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: GearMode = GearMode.DRIVE
    left_blinker: bool = False
    right_blinker: bool = False
    double_flash: bool = False
    front_light: bool = False


@dataclass
class SanitizedObservation:
    """经白名单过滤与单位核验后的标准输入容器。"""

    task_id: str
    pose: Optional[PoseGnss] = None
    ego: Optional[MainVehicleInfo] = None
    obstacles: List[ObstacleInfo] = field(default_factory=list)
    scene_status: Optional[SceneStatus] = None
    extra_allowed_fields: Dict[str, object] = field(default_factory=dict)


# ============================================================================
# 以下抽象接口必须由 Team_A 参赛学生独立完成核心算法设计与代码实现
# ============================================================================


class BaseMotionController(ABC):
    """[Student-Core] 车辆横纵向运动控制器抽象接口。"""

    @abstractmethod
    def compute_control(
        self, obs: SanitizedObservation, target_waypoints: List[Vector3], target_speed_mps: float
    ) -> VehicleControlCmd:
        raise NotImplementedError("核心运动控制算法须由 Team_A 参赛学生独立设计与实现")


class BaseBehaviorPlanner(ABC):
    """[Student-Core] 道路行为决策、局部规划与泊车规划抽象接口。"""

    @abstractmethod
    def plan(self, obs: SanitizedObservation) -> tuple[List[Vector3], float]:
        raise NotImplementedError("核心行为决策与轨迹规划算法须由 Team_A 参赛学生独立设计与实现")
