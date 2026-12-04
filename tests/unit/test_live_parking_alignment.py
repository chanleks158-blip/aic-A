"""训练回归：来车纵向距离不应使斜车位的库口方向反转。"""
import math
from types import SimpleNamespace

import pytest

from scripts.run_urban_live import _parking_plan
from src.adapters.schemas import ObstacleType


@pytest.mark.parametrize("approach_distance", [15.0, 35.0])
@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_angled_parking_faces_observed_driving_lane(approach_distance, side):
    yaw = 0.0
    angle = math.radians(65.0) * side
    slot = SimpleNamespace(pos_x=0, pos_y=3.6*side, ori_z=-math.degrees(angle),
                           length=5.5, width=2.5, type=ObstacleType.PARKING_SLOT)
    plan = _parking_plan([slot], (slot.pos_x,slot.pos_y), -approach_distance, 0, yaw, 0, 2.88)
    assert math.sin(plan.slot.slot_yaw_rad) * side < 0
    assert not plan.segments[0].reverse and plan.segments[1].reverse
    end = plan.segments[-1].waypoints[-1]
    assert end.x + 1.44 * math.cos(plan.slot.slot_yaw_rad) == pytest.approx(slot.pos_x)
    assert end.y + 1.44 * math.sin(plan.slot.slot_yaw_rad) == pytest.approx(slot.pos_y)


@pytest.mark.parametrize("side", [-1, 1])
def test_vertical_parking_uses_aisle_side_even_if_ego_starts_on_other_side(side):
    from scripts.run_urban_live import _is_on_vertical_aisle, _vertical_slot_margin

    slot = SimpleNamespace(pos_x=0, pos_y=0, ori_z=-90 * side, length=5.5,
                           width=2.5, type=ObstacleType.PARKING_SLOT)
    lane = SimpleNamespace(path_points=[
        SimpleNamespace(x=-12, y=5.5 * side), SimpleNamespace(x=14, y=5.5 * side)
    ])
    roads = [SimpleNamespace(lanes=[lane])]
    # 主车仍在车位另一侧（如切出过渡弯尚未回到过道）时，先沿官方路线入过道，同时规划器本身亦能锁定正确过道朝向
    assert not _is_on_vertical_aisle([slot], (0, 0), -25, -0.7 * side, 0, roads)
    assert _is_on_vertical_aisle([slot], (0, 0), -12, 3.5 * side, 0, roads)

    plan = _parking_plan([slot], (0, 0), -25, -0.7 * side, 0, 0, 2.88, "垂直车道泊车", roads=roads)
    assert math.sin(plan.slot.slot_yaw_rad) * side == pytest.approx(1)
    approach, reverse = plan.segments
    assert approach.waypoints[-1].y * side > slot.length / 2
    assert approach.waypoints[-1].yaw_rad == pytest.approx(0, abs=0.01)
    assert _vertical_slot_margin(plan, slot, 1.44) > 0.05


def test_vertical_parking_respects_middle_line_double_yellow_clearance():
    from scripts.run_urban_live import _vertical_middle_line_margin

    slot = SimpleNamespace(pos_x=2464.5, pos_y=-1004.0, ori_z=270.0, length=5.5, width=2.5,
                           type=ObstacleType.PARKING_SLOT)
    mid_border = SimpleNamespace(
        type=SimpleNamespace(name="MIDDLE_LINE"),
        path_points=[SimpleNamespace(x=2440.0, y=-996.0), SimpleNamespace(x=2490.0, y=-996.0)],
    )
    lane = SimpleNamespace(
        path_points=[SimpleNamespace(x=2440.0, y=-999.7), SimpleNamespace(x=2490.0, y=-999.7)],
        left_border=mid_border,
        right_border=None,
    )
    roads = [SimpleNamespace(lanes=[lane])]
    plan = _parking_plan([slot], (2464.5, -1004.0), 2452.0, -1000.0, 0.0, 0.0, 2.88, "垂直车道泊车", roads=roads)
    assert math.sin(plan.slot.slot_yaw_rad) == pytest.approx(1.0)
    assert _vertical_middle_line_margin(plan, roads, 1.44) >= 0.15
