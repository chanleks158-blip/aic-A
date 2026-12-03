"""真实 metacar 0.4.0 SDK 适配桥（覆盖 27 场景元素、5 连续道路与 3 类 VLA 多模态任务）。

依据已归档官方文件《元动力智能网联仿真平台_Python_API参考.pdf (V0.4.0)》实现：
- 自动将 Team_A 内部模型与真实 `metacar` Pydantic 模型双向转换；
- 内置限速牌 `ObstacleInfo.extra_info`（如 "SpeedLimit|30"）解析器；
- 内置 `VLAExtension` 建筑物词典提取、区域多边形转换与 `VLAExtensionOutput` 组装；
- 保留离线无 `metacar` 环境时的延迟导入保护，便于在任意环境跑通单元测试。
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.adapters.schemas import GearMode, ObstacleInfo, ObstacleType, VehicleControlCmd
from src.driving.geometry import vehicle_obb_corners
from src.multimodal.instruction_slicer import ParsedNavigationInstruction

_SPEED_LIMIT_EXTRA_RE = re.compile(r"SpeedLimit\|(\d+(?:\.\d+)?)", re.IGNORECASE)


def enum_to_int(val: Any, default: int = 0) -> int:
    """安全将 metacar.models 的普通 Enum / IntEnum / int 转为整数（避免 int(Enum) TypeError）。"""
    if val is None:
        return default
    raw = val.value if hasattr(val, "value") else val
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def parse_speed_limit_from_obstacles(obstacles: Sequence[Any], default_kmh: float = 60.0) -> float:
    """从 metacar 0.4.0 ObstacleInfo(type=26).extra_info 中提取 'SpeedLimit|XX'（单位 km/h）。"""
    best_limit: Optional[float] = None
    for obs in obstacles:
        obs_type = enum_to_int(getattr(obs, "type", 0), default=0)
        if obs_type != int(ObstacleType.SPEED_LIMIT_SIGN):
            continue
        extra = getattr(obs, "extra_info", None)
        if not extra:
            continue
        match = _SPEED_LIMIT_EXTRA_RE.search(str(extra))
        if match:
            val = float(match.group(1))
            if best_limit is None or val < best_limit:
                best_limit = val
    return best_limit if best_limit is not None else default_kmh


def extract_vla_buildings_lexicon(static_data: Any) -> Dict[str, Tuple[float, float, float]]:
    """从 static_data.vla_extension.buildings 提取楼宇名称 -> (x, y, yaw_deg) 合法映射表。"""
    vla = getattr(static_data, "vla_extension", None)
    if vla is None:
        return {}
    result: Dict[str, Tuple[float, float, float]] = {}
    for b in getattr(vla, "buildings", []) or []:
        name = str(getattr(b, "name", "")).strip()
        if name:
            result[name] = (
                float(getattr(b, "pos_x", 0.0)),
                float(getattr(b, "pos_y", 0.0)),
                float(getattr(b, "ori_z", 0.0)),
            )
    return result


def extract_vla_region_polygons(static_data: Any) -> Dict[str, List[List[Tuple[float, float]]]]:
    """从 static_data.vla_extension.regions 提取正常车位、禁停区、功能区的世界坐标矩形多边形。"""
    out: Dict[str, List[List[Tuple[float, float]]]] = {
        "normal_parking": [],
        "restricted_parking": [],
        "function_zone": [],
    }
    vla = getattr(static_data, "vla_extension", None)
    if vla is None:
        return out

    for reg in getattr(vla, "regions", []) or []:
        r_type = enum_to_int(getattr(reg, "type", -1), default=-1)
        poly = vehicle_obb_corners(
            cx=float(getattr(reg, "pos_x", 0.0)),
            cy=float(getattr(reg, "pos_y", 0.0)),
            yaw_rad=math.radians(float(getattr(reg, "ori_z", 0.0))),
            length_m=float(getattr(reg, "length", 0.0)),
            width_m=float(getattr(reg, "width", 0.0)),
        )
        if r_type == 0:
            out["normal_parking"].append(poly)
        elif r_type == 1:
            out["restricted_parking"].append(poly)
        elif r_type == 2:
            out["function_zone"].append(poly)
    return out


def convert_obstacles_from_metacar(sim_car_msg: Any) -> List[ObstacleInfo]:
    """兼容读取 metacar 0.4.0 (`obstacles`) 与旧版字段 (`obstacle_entry_list`)。"""
    raw_list = getattr(sim_car_msg, "obstacles", None)
    if raw_list is None:
        raw_list = getattr(sim_car_msg, "obstacle_entry_list", []) or []
    result: List[ObstacleInfo] = []
    valid_types = {int(t) for t in ObstacleType}
    for o in raw_list:
        t_int = enum_to_int(getattr(o, "type", 0), default=0)
        obs_type = ObstacleType(t_int) if t_int in valid_types else ObstacleType.UNKNOWN
        result.append(
            ObstacleInfo(
                id=int(getattr(o, "id", 0)),
                type=obs_type,
                pos_x=float(getattr(o, "pos_x", 0.0)),
                pos_y=float(getattr(o, "pos_y", 0.0)),
                pos_z=float(getattr(o, "pos_z", 0.0)),
                vel_x=float(getattr(o, "vel_x", 0.0)),
                vel_y=float(getattr(o, "vel_y", 0.0)),
                vel_z=float(getattr(o, "vel_z", 0.0)),
            )
        )
    return result


def to_metacar_vehicle_control(cmd: VehicleControlCmd) -> Any:
    """将内部 VehicleControlCmd 转换为真实 metacar.VehicleControl 实例。"""
    import metacar  # type: ignore

    gear_map = {
        GearMode.NEUTRAL: metacar.GearMode.NEUTRAL,
        GearMode.DRIVE: metacar.GearMode.DRIVE,
        GearMode.REVERSE: metacar.GearMode.REVERSE,
        GearMode.PARKING: metacar.GearMode.PARKING,
    }
    return metacar.VehicleControl(
        throttle=float(max(0.0, min(1.0, cmd.throttle))),
        brake=float(max(0.0, min(1.0, cmd.brake))),
        steering=float(max(-1.0, min(1.0, cmd.steering))),
        gear=gear_map.get(cmd.gear, metacar.GearMode.DRIVE),
        left_blinker_on=bool(cmd.left_blinker),
        right_blinker_on=bool(cmd.right_blinker),
        hazard_lights_on=bool(cmd.double_flash),
        headlights_on=bool(cmd.front_light),
    )


def build_vla_extension_output(
    *,
    nav_instruction: Optional[ParsedNavigationInstruction] = None,
    parking_violating_ids: Optional[Sequence[str]] = None,
    function_zone_violations: Optional[Mapping[str, Sequence[str]]] = None,
) -> Any:
    """组装 metacar 0.4.0 真实 VLAExtensionOutput 对象（供 api.set_vehicle_control 下发）。"""
    import metacar  # type: ignore

    text_info = None
    if nav_instruction is not None:
        text_info = metacar.VLATextOutput(
            ocr_text=nav_instruction.ocr_text,
            time_phrase=nav_instruction.time_text,
            location_phrase=nav_instruction.location_text,
            action_phrase=nav_instruction.action_text,
        )

    parking_result = None
    if parking_violating_ids is not None:
        parking_result = metacar.ParkingResult(
            violating_sticker_ids=sorted(set(str(x) for x in parking_violating_ids))
        )

    fz_result = None
    if function_zone_violations is not None:
        fz_items = [
            metacar.FunctionZoneViolation(
                rule_code=str(rule_code),
                sticker_ids=sorted(set(str(x) for x in ids)),
            )
            for rule_code, ids in function_zone_violations.items()
        ]
        fz_result = metacar.FunctionZoneResult(violations=fz_items)

    return metacar.VLAExtensionOutput(
        text_info=text_info,
        parking_result=parking_result,
        function_zone_result=fz_result,
    )
