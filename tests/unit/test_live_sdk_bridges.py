"""真实 metacar==0.4.0 与 metacar-multiagent==0.1.2 官方数据模型适配单元测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.run_urban_live import _extract_relevant_traffic_light
from src.adapters.live_metacar_bridge import (
    build_vla_extension_output,
    extract_vla_buildings_lexicon,
    extract_vla_region_polygons,
    parse_speed_limit_from_obstacles,
    to_metacar_vehicle_control,
)
from src.adapters.live_multiagent_bridge import LiveMultiAgentBridge
from src.adapters.schemas import GearMode, ObstacleType, TrafficLightState, VehicleControlCmd
from src.multimodal.instruction_slicer import split_traffic_instruction


def test_turn_reads_the_light_for_its_approach_and_stops_at_its_own_line() -> None:
    def road(road_id: str, begin_x: float, end_x: float, line_x: float) -> SimpleNamespace:
        return SimpleNamespace(
            id=road_id,
            begin_pos=SimpleNamespace(x=begin_x, y=0.0),
            end_pos=SimpleNamespace(x=end_x, y=0.0),
            stop_line=[SimpleNamespace(x=line_x, y=-4.0), SimpleNamespace(x=line_x, y=4.0)],
        )

    red, green = TrafficLightState.RED, TrafficLightState.GREEN
    opposing_light = SimpleNamespace(
        road_id="opposing", position=SimpleNamespace(x=12.0, y=-6.0),
        straight_state=red, left_state=red, right_state=red,
    )
    approach_light = SimpleNamespace(
        road_id="outgoing", position=SimpleNamespace(x=48.0, y=6.0),
        straight_state=red, left_state=green, right_state=red,
    )
    group = SimpleNamespace(traffic_lights=[opposing_light, approach_light])
    message = SimpleNamespace(traffic_light_groups=[group])
    roads = [road("entry", -30.0, 10.0, 10.0), road("outgoing", 45.0, 80.0, 45.0), road("opposing", 35.0, 11.0, 11.0)]

    assert _extract_relevant_traffic_light(message, 0, 0, 0, "无保护左转", roads) == (green, 10.0)
    assert _extract_relevant_traffic_light(message, 0, 0, 0, "有行人右转", roads) == (red, 10.0)
    assert _extract_relevant_traffic_light(message, 0, 0, 0, "十字路口通行", roads) == (red, 12.0)
    assert _extract_relevant_traffic_light(message, 17, 0, 0, "无保护左转", roads) == (None, None)
    group.traffic_lights = [opposing_light]
    assert _extract_relevant_traffic_light(message, 0, 0, 0, "无保护左转", roads) == (red, 10.0)


def test_real_metacar_vehicle_control_and_vla_extension_output() -> None:
    metacar = pytest.importorskip("metacar")

    cmd = VehicleControlCmd(throttle=0.45, brake=0.0, steering=-0.2, gear=GearMode.DRIVE, left_blinker=True)
    native_vc = to_metacar_vehicle_control(cmd)
    assert isinstance(native_vc, metacar.VehicleControl)
    assert native_vc.throttle == pytest.approx(0.45)
    assert native_vc.steering == pytest.approx(-0.2)
    assert native_vc.gear == metacar.GearMode.DRIVE
    assert native_vc.left_blinker_on is True

    parsed = split_traffic_instruction("在 100 秒内到达锦汇华庭 B 栋一单元门口，并且全程不得超过 30km/h")
    vla_out = build_vla_extension_output(
        nav_instruction=parsed,
        parking_violating_ids=["V02", "V01", "V02"],
        function_zone_violations={"R1": ["V09", "V09"]},
    )
    assert isinstance(vla_out, metacar.VLAExtensionOutput)
    assert vla_out.text_info.time_phrase == "在 100 秒内"
    assert vla_out.text_info.location_phrase == "锦汇华庭 B 栋一单元门口"
    assert vla_out.text_info.action_phrase == "到达，并且全程不得超过 30km/h"
    assert vla_out.parking_result.violating_sticker_ids == ["V01", "V02"]
    assert vla_out.function_zone_result.violations[0].rule_code == "R1"
    assert vla_out.function_zone_result.violations[0].sticker_ids == ["V09"]


def test_parse_speed_limit_extra_info_and_vla_static_regions() -> None:
    obs = [
        SimpleNamespace(type=int(ObstacleType.CAR), extra_info=None),
        SimpleNamespace(type=int(ObstacleType.SPEED_LIMIT_SIGN), extra_info="SpeedLimit|20"),
    ]
    assert parse_speed_limit_from_obstacles(obs, default_kmh=60.0) == pytest.approx(20.0)

    static_mock = SimpleNamespace(
        vla_extension=SimpleNamespace(
            buildings=[SimpleNamespace(name="锦汇华庭 B 栋一单元门口", pos_x=10.0, pos_y=20.0, ori_z=90.0)],
            regions=[
                SimpleNamespace(type=0, pos_x=5.0, pos_y=5.0, ori_z=0.0, length=6.0, width=3.0),
                SimpleNamespace(type=1, pos_x=15.0, pos_y=5.0, ori_z=0.0, length=6.0, width=3.0),
            ],
        )
    )
    lex = extract_vla_buildings_lexicon(static_mock)
    assert "锦汇华庭 B 栋一单元门口" in lex
    regs = extract_vla_region_polygons(static_mock)
    assert len(regs["normal_parking"]) == 1
    assert len(regs["restricted_parking"]) == 1
    assert len(regs["normal_parking"][0]) == 4


def test_real_metacar_multiagent_import_and_task_state_sync() -> None:
    mm = pytest.importorskip("metacar_multiagent")
    assert hasattr(mm, "ScenarioTaskAPI")

    mock_task_state = SimpleNamespace(
        verified_signal_count=3,
        intersection_owner="Car_A",
        shared_task_objects=[
            SimpleNamespace(
                object_type="roadblock",
                state="blocked",
                road_ids=["road_east_1"],
                lane_ids=["lane_east_1_1"],
            )
        ],
    )
    blocked = LiveMultiAgentBridge.extract_blocked_roads_from_task_state(mock_task_state)
    assert blocked["road_ids"] == ["road_east_1"]
    assert blocked["lane_ids"] == ["lane_east_1_1"]

    fb = LiveMultiAgentBridge.sync_platform_feedback_from_task_state(mock_task_state)
    assert fb.signal_a_confirmed and fb.signal_b_confirmed and fb.signal_c_confirmed
    assert fb.roadblock_scanned is True
    assert fb.junction_auth_granted_to == "Car_A"

    mock_task_state.intersection_owner = ""
    updated = LiveMultiAgentBridge.sync_platform_feedback_from_task_state(mock_task_state, fb)
    assert updated.junction_auth_granted_to is None


def test_port_route_excludes_closed_lane_when_road_has_no_closure_id():
    from scripts.run_logistics_live import route
    from src.logistics.topology import LogisticsVehicleRole, PortEdge, PortNode, PortRoadNetwork

    a, b = "road/lane_open/0", "road/lane_closed/0"
    network = PortRoadNetwork([PortNode(a, 0, 0), PortNode(b, 9, 0)],
                              [PortEdge("connector", a, b, 9, "road", bidirectional=False)])
    assert route(network, (0, 0), (9, 0), LogisticsVehicleRole.TRUCK, set(), False)
    assert not route(network, (0, 0), (9, 0), LogisticsVehicleRole.TRUCK, {"lane_closed"}, False)


def test_port_clearance_accounts_for_grounded_signpost_and_allows_overhead_beam():
    from types import SimpleNamespace as NS
    from scripts.run_logistics_live import static_clearances
    from src.logistics.topology import PortEdge, PortNode, PortRoadNetwork

    edge = PortEdge("lane", "a", "b", 4, "road")
    network = PortRoadNetwork([PortNode("a", 0, 0), PortNode("b", 4, 0)], [edge])
    post = NS(category="sign_post", position=NS(x=2, y=1, z=1), orientation_degrees=NS(z=0),
              length_m=0.2, width_m=0.2, height_m=2)
    beam = NS(category="landmark", position=NS(x=2, y=0, z=5), orientation_degrees=NS(z=0),
              length_m=1, width_m=4, height_m=0.3)
    hardware = static_clearances(network, [post, beam])
    assert len(hardware) == 1
    assert 1.7 < edge.min_clear_width_m < 1.9
