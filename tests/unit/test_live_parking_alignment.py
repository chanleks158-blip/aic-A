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
