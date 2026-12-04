from types import SimpleNamespace as NS

from metacar.models import ObstacleType as SDKObstacleType

from scripts.run_urban_live import _compute_intersection_exit_clearance
from src.adapters.schemas import ObstacleInfo, ObstacleType, TrafficLightState
from src.driving.geometry import resample_polyline
from src.planning.live_lane_change import LiveLaneChange
from src.planning.road_graph import generate_smooth_lane_change
from src.planning.scenario_fsm import BehaviorState, UrbanRuleInput, UrbanScenarioFSM


def test_junction_uses_predicted_crossing_and_ignores_parked_adjacent_vehicle():
    route=resample_polyline([(0,0),(40,0)])
    inp=UrbanRuleInput("丁字路口",0,0,0,5,junction_path=route)
    fsm=UrbanScenarioFSM()
    inp.obstacles=[ObstacleInfo(1,ObstacleType.CAR,12,3.6)]
    assert not fsm._has_oncoming_or_cross_conflict(inp)
    inp.obstacles=[ObstacleInfo(1,ObstacleType.CAR,12,10,vel_y=-4)]
    assert fsm._has_oncoming_or_cross_conflict(inp)
    inp.obstacles=[ObstacleInfo(1,ObstacleType.CAR,12,10,vel_y=4)]
    assert not fsm._has_oncoming_or_cross_conflict(inp)


def test_stationary_queue_return_checks_entire_car():
    planner=LiveLaneChange([])
    def car(x,y):
        return NS(type=ObstacleType.CAR,pos_x=x,pos_y=y,vel_x=0,vel_y=0,ori_z=0,length=4.8,width=2.1)
    queue=[car(11,-0.25),car(21,-3.4),car(-9,-3.4)]
    smooth=generate_smooth_lane_change(0,0,0,-3.5,10,tail_straight_m=3)
    assert planner.path_is_clear(smooth,queue)
    assert not planner.path_is_clear(smooth,queue+[car(7,-3.4)])
    queue[1].vel_x=-1.5
    assert not planner.path_is_clear(smooth,queue)


def test_green_light_waits_when_stopped_queue_reaches_the_far_exit():
    stop_line = 19.0
    far_signal = NS(straight_state=TrafficLightState.GREEN, position=NS(x=59.0, y=-3.6))
    light_groups = [NS(traffic_lights=[far_signal])]
    queued_car = NS(type=SDKObstacleType.CAR, pos_x=61.7, pos_y=0.0,
                    vel_x=0.0, vel_y=0.0, length=4.8, width=2.18)
    fsm = UrbanScenarioFSM()

    def decide():
        clear = _compute_intersection_exit_clearance(
            [queued_car], 0, 0, 0, stop_line_dist=stop_line, light_groups=light_groups
        )
        inputs = UrbanRuleInput(
            "绿灯禁行", 0, 0, 0, 9.0, traffic_light_state=TrafficLightState.GREEN,
            dist_front_to_stop_line_m=stop_line - 2.4, intersection_exit_clear_length_m=clear,
        )
        return fsm.decide(inputs).state

    assert decide() == BehaviorState.GREEN_BLOCKED_WAIT
    queued_car.pos_x += 10
    assert decide() == BehaviorState.CRUISE
    queued_car.pos_x -= 10
    queued_car.pos_y = 3.6
    assert decide() == BehaviorState.CRUISE


def test_left_bypass_can_start_at_end_of_clearance_checked_return():
    border = NS(type=NS(name="DASH_LINE"))

    def lane(name, offset, left_id, right_id):
        return NS(id=name, width=3.6, left_lane_id=left_id, right_lane_id=right_id,
                  left_border=border, right_border=border,
                  path_points=[NS(x=i, y=offset) for i in range(-25, 61)])

    road = NS(id="road", successor_ids=[],
              lanes=[lane("center", 0, "left", ""), lane("left", 3.6, "", "center")])
    planner = LiveLaneChange([road])
    planner.destination = ("road", "center")
    planner.merging = True
    planner.merge_end = (4, 0)
    planner.clearance_path = resample_polyline([(-5, 0), (4, 0)])
    queue = [
        NS(type=SDKObstacleType.CAR, pos_x=x, pos_y=y, ori_z=0, length=4.814, width=2.18,
           vel_x=0, vel_y=0)
        for x, y in [(10, 0.25), (0, 3.2), (0, -3.6), (20, -3.7), (-20, 0.25)]
    ]
    path = planner.update(0, 0, 0, queue, ("road", "center"), False, (40, 0), 2.0)
    assert path
    assert planner.destination == ("road", "left")
    assert planner.path_is_clear(planner.clearance_path, queue)


def test_c05_tight_slalom_left_escape_with_rear_left_parked_car():
    border = NS(type=NS(name="DASH_LINE"))

    def lane(name, offset, left_id, right_id):
        return NS(id=name, width=3.5, left_lane_id=left_id, right_lane_id=right_id,
                  left_border=border, right_border=border,
                  path_points=[NS(x=i, y=offset) for i in range(-30, 80)])

    road = NS(id="80", successor_ids=[], lanes=[lane("176", 0.0, "177", ""), lane("177", 3.5, "", "176")])
    planner = LiveLaneChange([road])
    queue = [
        NS(type=SDKObstacleType.CAR, pos_x=8.3, pos_y=0.3, ori_z=0, length=4.814, width=2.18, vel_x=0, vel_y=0),
        NS(type=SDKObstacleType.CAR, pos_x=-1.9, pos_y=3.1, ori_z=0, length=4.814, width=2.18, vel_x=0, vel_y=0),
    ]
    path = planner.update(0.0, 0.0, 0.0, queue, ("80", "176"), False, (36.0, 0.0), 2.0)
    assert path
    assert planner.destination == ("80", "177")
    assert planner.path_is_clear(planner.clearance_path, queue)


def test_clear_intersection_exit_path_bypasses_three_car_queue_even_when_red():
    from scripts.run_urban_live import _clear_intersection_exit_path

    border = NS(type=NS(name="DASH_LINE"))

    def mk_lane(lid, y_off, left_id, right_id, x0, x1):
        return NS(id=lid, width=3.6, left_lane_id=left_id, right_lane_id=right_id,
                  left_border=border, right_border=border,
                  path_points=[NS(x=float(x), y=y_off) for x in range(x0, x1 + 1, 2)])

    roads = [
        NS(id="in", successor_ids=["out"], lanes=[mk_lane("r", -6.0, "l", "", 1900, 1980), mk_lane("l", -2.4, "", "r", 1900, 1980)]),
        NS(id="out", successor_ids=[], lanes=[mk_lane("r2", -6.0, "l2", "", 2020, 2120), mk_lane("l2", -2.4, "", "r2", 2020, 2120)]),
    ]
    ref = resample_polyline([(float(x), -6.0) for x in range(1900, 2121, 2)])
    far_red = NS(straight_state=TrafficLightState.RED, position=NS(x=2020.22, y=-9.67))
    light_groups = [NS(traffic_lights=[far_red])]
    # 右道出口排 3 辆静止蓝车，左道完全畅通
    three_cars = [
        NS(type=SDKObstacleType.CAR, pos_x=x, pos_y=-6.0, ori_z=0, length=4.814, width=2.18, vel_x=0, vel_y=0)
        for x in (2022.6, 2032.0, 2042.0)
    ]
    res = _clear_intersection_exit_path(
        roads, ref, three_cars, (1941.0, -6.0, 0.0), (4.814, 2.18), 39.0, light_groups
    )
    assert res is not None
    bypass_path, bypass_info = res
    assert bypass_info[3] > 2.5  # 向左并线
    assert LiveLaneChange(roads).path_is_clear(bypass_path, three_cars)
    # 末段须回归原右车道接近终点
    assert abs(bypass_path[-1].y - (-6.0)) < 0.2
