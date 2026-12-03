"""四大核心离线模块综合单元测试与 2D 运动学 Mock 闭环验证套件。

注：所有测试均在离线 Mock 环境中运行，用于验证算法数学正确性、规则阈值一致性与防归零约束，
不替代真实仿真平台运行成绩。
"""

from __future__ import annotations

import math

import pytest

from evaluation.score_calculator import compute_f1_violation_rate, compute_text_nav_score
from src.adapters.schemas import GearMode, ObstacleInfo, ObstacleType, TrafficLightState
from src.driving.controllers import UnifiedVehicleController
from src.driving.geometry import CoordinateConvention, distance_2d, resample_polyline
from src.logistics.coordinator import (
    FleetVehicleSnapshot,
    LogisticsFleetCoordinator,
    MutexState,
    PlatformFeedback,
)
from src.logistics.dynamic_window import (
    DynamicObstacleMotion,
    GateAction,
    StaticNarrowGate,
    evaluate_narrow_gate_window,
)
from src.logistics.topology import LogisticsVehicleRole, build_reference_port_topology
from src.multimodal.instruction_slicer import split_traffic_instruction
from src.multimodal.violation_engine import (
    MultiFrameVoteDeduplicator,
    ObservedParkedVehicle,
    evaluate_parking_zone_violation,
    is_vehicle_violating_zone_rule,
    parse_functional_zone_rule,
)
from src.parking.geometric_planner import GeometricParkingPlanner, ParkingSlotSpec, ParkingType
from src.perception.ocr_interface import MockOCREngine, classify_sticker_color_rgb
from src.planning.road_graph import LaneGraphNode, LaneTopologyGraph, generate_smooth_lane_change
from src.planning.scenario_fsm import (
    BehaviorState,
    ContinuousSceneRecoveryGuard,
    UrbanRuleInput,
    UrbanScenarioFSM,
)
from src.safety.rule_monitor import RuleKinematicsMonitor
from tests.mock_sim.kinematic_env import KinematicBicycleMockEnv, MockCarState


# ============================================================================
# 模块 ①：单车几何 + Pure Pursuit / Stanley + 带坡度前馈与平顺限幅 PID 闭环测试
# ============================================================================


def test_module1_pure_pursuit_and_pid_closed_loop_smooth_accel() -> None:
    """Mock 闭环测试：直行+大曲率弯道跟踪，校验横向误差收敛且全程 |a| <= 5.0 m/s²（拿满平顺加分）。"""
    # 构造 40m 直道 + R=12m 90° 弯道 + 25m 出弯直道
    raw_pts = [(float(x), 0.0) for x in range(0, 41, 4)]
    for deg in range(10, 91, 10):
        rad = math.radians(deg)
        raw_pts.append((40.0 + 12.0 * math.sin(rad), 12.0 * (1.0 - math.cos(rad))))
    raw_pts.extend([(52.0, float(y)) for y in range(16, 42, 4)])
    path = resample_polyline(raw_pts, step_m=0.5)

    ctrl = UnifiedVehicleController()
    env = KinematicBicycleMockEnv()
    state = MockCarState(x=0.0, y=0.35, yaw_rad=0.0, speed_mps=0.0)
    ctrl.reset(0.0)

    speeds = []
    max_lat_err = 0.0
    dt = 0.05
    for _ in range(360):  # 18 秒仿真
        cmd, proj = ctrl.step(
            ego_x=state.x,
            ego_y=state.y,
            ego_yaw_rad=state.yaw_rad,
            speed_mps=state.speed_mps,
            path=path,
            target_speed_mps=9.0,
            speed_limit_mps=52.0 / 3.6,
            dt_s=dt,
        )
        max_lat_err = max(max_lat_err, abs(proj.lateral_error_m))
        state = env.step(state, cmd, dt_s=dt)
        speeds.append(state.speed_mps)
        if distance_2d(state.x, state.y, path[-1].x, path[-1].y) < 1.5:
            break

    audit = RuleKinematicsMonitor(speed_limit_kmh=60.0, max_abs_accel_mps2=5.0).audit_speed_trace(speeds, dt_s=dt)
    assert audit.overspeed_detected is False
    assert audit.smooth_bonus_eligible is True, f"加速度超限: {audit.max_abs_accel_mps2:.2f}"
    assert max_lat_err < 1.0
    assert distance_2d(state.x, state.y, path[-1].x, path[-1].y) < 2.5


def test_module1_stanley_narrow_gate_centering_and_15deg_slope_hold() -> None:
    """校验 Stanley 在 3.17m 窄口对中精度 (<0.08m) 及 15° 上坡驻车零溜坡。"""
    straight = resample_polyline([(0.0, 0.0), (50.0, 0.0)], step_m=0.5)
    ctrl = UnifiedVehicleController()
    env = KinematicBicycleMockEnv()
    state = MockCarState(x=0.0, y=0.45, yaw_rad=0.0, speed_mps=3.0)
    ctrl.reset(3.0)

    final_lat = 999.0
    for _ in range(140):  # 7s 低速精准对中
        cmd, proj = ctrl.step(
            ego_x=state.x,
            ego_y=state.y,
            ego_yaw_rad=state.yaw_rad,
            speed_mps=state.speed_mps,
            path=straight,
            target_speed_mps=3.0,
            speed_limit_mps=13.5 / 3.6,
            dt_s=0.05,
            use_stanley=True,
        )
        state = env.step(state, cmd, dt_s=0.05)
        final_lat = abs(proj.lateral_error_m)
    assert final_lat < 0.08

    # 15° 上坡停稳保持 5.3s（106步），校验零溜坡
    slope_state = MockCarState(x=20.0, y=0.0, yaw_rad=0.0, speed_mps=0.0)
    for _ in range(110):
        cmd, _ = ctrl.step(
            ego_x=slope_state.x,
            ego_y=slope_state.y,
            ego_yaw_rad=0.0,
            speed_mps=slope_state.speed_mps,
            path=straight,
            target_speed_mps=0.0,
            speed_limit_mps=15.0,
            dt_s=0.05,
            pitch_deg=15.0,
            force_hold_stop=True,
        )
        assert cmd.gear == GearMode.PARKING
        slope_state = env.step(slope_state, cmd, dt_s=0.05, pitch_deg=15.0)
    assert abs(slope_state.x - 20.0) < 1e-6

    # 坐标系符号约定参数化校验
    conv = CoordinateConvention(yaw_deg_offset=90.0, yaw_ccw_positive=False, steer_right_positive=True)
    assert conv.ori_z_deg_to_math_yaw_rad(0.0) == pytest.approx(math.pi / 2.0)
    assert conv.math_steer_rad_to_cmd(conv.max_steer_angle_rad) == pytest.approx(-1.0)


# ============================================================================
# 模块 ②：车道拓扑路由 + 27 场景规则状态机 + 4 类泊车几何规划测试
# ============================================================================


def test_module2_lane_graph_and_27_scenario_fsm_rules() -> None:
    # 1. 车道路由避免压实线，自动在允许虚线段变道至终点车道
    graph = LaneTopologyGraph(
        [
            LaneGraphNode("L1_start", "R1", [(0, 0), (30, 0)], right_lane_id="L2_start", right_crossable=False, successor_lane_ids=["L1_dash"]),
            LaneGraphNode("L2_start", "R1", [(0, -3.5), (30, -3.5)], left_lane_id="L1_start", left_crossable=False, successor_lane_ids=["L2_dash"]),
            LaneGraphNode("L1_dash", "R2", [(30, 0), (80, 0)], right_lane_id="L2_dash", right_crossable=True),
            LaneGraphNode("L2_dash", "R2", [(30, -3.5), (80, -3.5)], left_lane_id="L1_dash", left_crossable=True),
        ]
    )
    seq = graph.route_lane_sequence("L1_start", "L2_dash")
    assert seq == ["L1_start", "L1_dash", "L2_dash"]

    lc_wps = generate_smooth_lane_change(0.0, 0.0, 0.0, lateral_shift_m=+3.5, longitudinal_dist_m=24.0)
    assert lc_wps[-1].y == pytest.approx(3.5, abs=0.05)

    # 2. 27 场景关键安全规则测试
    fsm = UrbanScenarioFSM()

    # 20 有行人右转：斑马线行人无条件停车
    d_ped = fsm.decide(
        UrbanRuleInput(
            scenario_name="20_pedestrian_right_turn",
            ego_x=0.0, ego_y=0.0, ego_yaw_rad=0.0, ego_speed_mps=4.0,
            obstacles=[ObstacleInfo(id=1, type=ObstacleType.PEDESTRIAN, pos_x=8.0, pos_y=1.2)],
        )
    )
    assert d_ped.state == BehaviorState.PEDESTRIAN_YIELD and d_ped.target_speed_mps == 0.0

    # 18 十字路口红灯 0~3m 停止窗口
    d_red = fsm.decide(
        UrbanRuleInput(
            scenario_name="18_crossroad",
            ego_x=0.0, ego_y=0.0, ego_yaw_rad=0.0, ego_speed_mps=0.5,
            traffic_light_state=TrafficLightState.RED,
            dist_front_to_stop_line_m=1.55,
        )
    )
    assert d_red.state == BehaviorState.RED_LIGHT_STOP and d_red.force_hold_stop is True

    # 25 绿灯禁行：绿灯但出口可用空间仅 4.0m (< 1.5*4.6m) 强制线外等待
    d_green_blk = fsm.decide(
        UrbanRuleInput(
            scenario_name="25_green_no_entry",
            ego_x=0.0, ego_y=0.0, ego_yaw_rad=0.0, ego_speed_mps=5.0,
            traffic_light_state=TrafficLightState.GREEN,
            dist_front_to_stop_line_m=8.0,
            intersection_exit_clear_length_m=4.0,
        )
    )
    assert d_green_blk.state == BehaviorState.GREEN_BLOCKED_WAIT

    # 14/15 左侧高速车道超车校验
    d_ovt = fsm.decide(
        UrbanRuleInput(
            scenario_name="15_complex_overtake",
            ego_x=0.0, ego_y=0.0, ego_yaw_rad=0.0, ego_speed_mps=10.0,
            allow_left_overtake=True,
            left_lane_exists_and_dash=True,
            obstacles=[ObstacleInfo(id=2, type=ObstacleType.CAR, pos_x=12.0, pos_y=0.0, vel_x=4.0)],
        )
    )
    assert d_ovt.state == BehaviorState.LEFT_OVERTAKE and d_ovt.request_lane_shift_m > 0

    # 连续道路自动重开最多 2 次后才触发跳关
    rec = ContinuousSceneRecoveryGuard(max_retries_per_element=2, stall_timeout_s=10.0)
    assert rec.update(element_id="e5", speed_mps=0.0, is_intentional_wait=False, element_used_time_s=20, element_time_limit_s=200, dt_s=11.0, remaining_elements_count=3) == "RETRY"
    assert rec.update(element_id="e5", speed_mps=0.0, is_intentional_wait=False, element_used_time_s=40, element_time_limit_s=200, dt_s=11.0, remaining_elements_count=3) == "RETRY"
    assert rec.update(element_id="e5", speed_mps=0.0, is_intentional_wait=False, element_used_time_s=60, element_time_limit_s=200, dt_s=11.0, remaining_elements_count=3) == "SKIP"


def test_module2_four_types_geometric_parking() -> None:
    planner = GeometricParkingPlanner(min_turn_radius_m=4.6)
    slots = [
        ParkingSlotSpec(ParkingType.VERTICAL, center_x=20.0, center_y=-4.0, slot_yaw_rad=math.pi / 2, lane_yaw_rad=0.0),
        ParkingSlotSpec(ParkingType.PARALLEL, center_x=25.0, center_y=-3.2, slot_yaw_rad=0.0, lane_yaw_rad=0.0),
        ParkingSlotSpec(ParkingType.IRREGULAR, center_x=30.0, center_y=-4.0, slot_yaw_rad=math.radians(60.0), lane_yaw_rad=0.0),
        ParkingSlotSpec(ParkingType.SLOPE_PARALLEL, center_x=40.0, center_y=-3.2, slot_yaw_rad=0.0, lane_yaw_rad=0.0, pitch_deg=15.0),
    ]
    for slot in slots:
        plan = planner.plan(ego_x=0.0, ego_y=0.0, slot=slot)
        assert len(plan.segments) == 2
        assert plan.segments[0].reverse is False
        assert plan.segments[1].reverse is True
        end_wp = plan.segments[-1].waypoints[-1]
        assert distance_2d(end_wp.x, end_wp.y, slot.center_x, slot.center_y) < 0.15
        assert plan.hold_duration_s >= 5.0
        if slot.slot_type == ParkingType.SLOPE_PARALLEL:
            assert plan.segments[1].pitch_deg == pytest.approx(15.0)
            assert plan.segments[1].target_speed_mps <= 0.8

    # 校验邻车碰撞净距检查能检出过近障碍物
    p_vert = planner.plan(0.0, 0.0, slots[0])
    assert planner.check_plan_clearance(p_vert, [(20.0, -4.0)], min_clearance_m=0.5) is False
    assert planner.check_plan_clearance(p_vert, [(100.0, 100.0)], min_clearance_m=0.5) is True


# ============================================================================
# 模块 ③：多模态 OCR + 附录 A.4 四大标准拆分案例 + 停车越界/功能区合规引擎测试
# ============================================================================


@pytest.mark.parametrize(
    ("raw_text", "exp_time", "exp_loc", "exp_act"),
    [
        (
            "在 100 秒内到达锦汇华庭 B 栋一单元门口，并且全程不得超过 30km/h",
            "在 100 秒内",
            "锦汇华庭 B 栋一单元门口",
            "到达，并且全程不得超过 30km/h",
        ),
        (
            "限时 100 秒内抵达锦汇华庭 B 栋一单元门口，行驶全程时速小于等于 30km/h",
            "限时 100 秒内",
            "锦汇华庭 B 栋一单元门口",
            "抵达，行驶全程时速小于等于 30km/h",
        ),
        (
            "100 秒内去到仁安综合医院门诊门口停车，并且全程不得超过 30km/h",
            "100 秒内",
            "仁安综合医院门诊门口",
            "去到并停车，并且全程不得超过 30km/h",
        ),
        (
            "100 秒内找到空的停车位停车，并且全程不得超过 30km/h",
            "100 秒内",
            "空的停车位",
            "找到并停车，并且全程不得超过 30km/h",
        ),
    ],
)
def test_module3_instruction_slicer_exact_pdf_page36_table_a4(
    raw_text: str, exp_time: str, exp_loc: str, exp_act: str
) -> None:
    """严格对齐规则 PDF 第 36 页表 A.4 全部 4 条官方标准拆分样本，要求理解与表达 400/400 满分。"""
    ocr = MockOCREngine()
    dets = ocr.recognize(raw_text)
    parsed = split_traffic_instruction(dets[0].text)

    assert parsed.time_text == exp_time
    assert parsed.location_text == exp_loc
    assert parsed.action_text == exp_act
    assert parsed.time_limit_s == pytest.approx(100.0)
    assert parsed.speed_limit_kmh <= 30.0

    score = compute_text_nav_score(
        ocr_pred=parsed.ocr_text, ocr_gt=raw_text,
        time_pred=parsed.time_text, time_gt=exp_time,
        loc_pred=parsed.location_text, loc_gt=exp_loc,
        act_pred=parsed.action_text, act_gt=exp_act,
        task_passed=True, used_time_s=35.0,
    )
    assert score["understanding"] == pytest.approx(400.0)


def test_module3_ocr_lexicon_correction_and_violation_engines() -> None:
    # 词典纠错轻微 OCR 错字（“锦汇华廷” -> “锦汇华庭”）
    parsed = split_traffic_instruction(
        "在 100 秒内到达锦汇华廷 B 栋一单元门口，并且全程不得超过 40km/h",
        known_locations=["锦汇华庭 B 栋一单元门口", "仁安综合医院门诊门口"],
    )
    assert parsed.location_text == "锦汇华庭 B 栋一单元门口"
    assert parsed.speed_limit_kmh == pytest.approx(30.0)  # 受附件三通用 30km/h 封顶

    # 任务 2：停车区越界与禁停区几何检测
    normal_slot = [(0.0, 0.0), (6.0, 0.0), (6.0, 3.0), (0.0, 3.0)]
    no_park_zone = [(10.0, 0.0), (16.0, 0.0), (16.0, 3.0), (10.0, 3.0)]
    ok_car = ObservedParkedVehicle("CAR01", 3.0, 1.5, 0.0, 4.4, 1.9)
    cross_line_car = ObservedParkedVehicle("CAR02", 5.2, 2.5, 0.0, 4.4, 1.9)
    forbidden_car = ObservedParkedVehicle("CAR03", 13.0, 1.5, 0.0, 4.4, 1.9)

    assert evaluate_parking_zone_violation(ok_car, [normal_slot], [no_park_zone]).is_violation is False
    assert evaluate_parking_zone_violation(cross_line_car, [normal_slot], [no_park_zone]).is_violation is True
    assert evaluate_parking_zone_violation(forbidden_car, [normal_slot], [no_park_zone]).is_violation is True

    # 任务 3：功能区正反规则解析 + 贴纸颜色分类 + 跨帧 3 次投票防误报清零
    r_color = parse_functional_zone_rule("R1", "本区域仅允许贴蓝色标识的车辆停放。")
    r_trike = parse_functional_zone_rule("R2", "三轮车不得停入本区域。")

    assert classify_sticker_color_rgb([(20, 40, 230)] * 10) == "蓝色"
    assert classify_sticker_color_rgb([(230, 30, 30)] * 10) == "红色"

    v_red = ObservedParkedVehicle("V101", 0, 0, 0, 4.5, 2.0, sticker_color="红色")
    v_blue = ObservedParkedVehicle("V102", 0, 0, 0, 4.5, 2.0, sticker_color="蓝色")
    v_trike = ObservedParkedVehicle("V103", 0, 0, 0, 2.5, 1.2, vehicle_category="三轮车")
    assert is_vehicle_violating_zone_rule(v_red, r_color) is True
    assert is_vehicle_violating_zone_rule(v_blue, r_color) is False
    assert is_vehicle_violating_zone_rule(v_trike, r_trike) is True

    # 跨帧去重投票池：1 帧噪点误报不通过，3 帧一致才上报
    dedup = MultiFrameVoteDeduplicator(min_confirm_frames=3, min_avg_confidence=0.75)
    dedup.record("R1", "GLITCH99", 0.90, True)  # 单帧幻觉
    for _ in range(3):
        dedup.record("R1", "V101", 0.92, True)
    confirmed = dedup.get_confirmed_ids("R1")
    assert confirmed == ["V101"]
    assert compute_f1_violation_rate(["V101"], confirmed) == 1.0


# ============================================================================
# 模块 ④：厂仓物流 5 车路网封路重规划、动态车时间窗与 6m 互斥硬门禁测试
# ============================================================================


def test_module4_port_closed_zone_reroute_and_dynamic_gate_window() -> None:
    net = build_reference_port_topology()
    net.mark_all_east_closed_zones()

    # 运输车从中央路口东出口前往 D 泊位，必须绕行北侧 WAYPOINT_O，严禁经过 e_east_closed_fence
    nodes, edges, _ = net.shortest_path("JUNCTION_E_EXIT", "BERTH_D", LogisticsVehicleRole.TRUCK)
    assert "WAYPOINT_O" in nodes
    assert all(not e.is_closed_east_zone for e in edges)

    # 动态车窄口时间窗预测（对向动态两轮车即将占据 3.17m 水马窄口 -> WAIT_BEFORE_GATE）
    gate = StaticNarrowGate("ob_rb_out", center_x=100.0, center_y=0.0, clear_width_m=3.17)
    dyn_bike = DynamicObstacleMotion("dyn_rb_bike", x=88.0, y=0.0, yaw_rad=0.0, move_speed_mps=2.5, remaining_distance_m=30.0)
    advice_wait = evaluate_narrow_gate_window(
        ego_dist_to_gate_m=18.0,
        ego_cruise_speed_mps=4.0,
        ego_width_m=2.5,
        gate=gate,
        dynamic_obstacles=[dyn_bike],
    )
    assert advice_wait.action == GateAction.WAIT_BEFORE_GATE
    assert advice_wait.recommended_speed_mps == 0.0

    # 已停驻占半幅的动态卡车（dyn_h2_truck）-> BYPASS_PARKED + Stanley 精准对中
    parked_truck = DynamicObstacleMotion("dyn_h2_truck", x=101.0, y=0.0, yaw_rad=0.0, move_speed_mps=0.0, remaining_distance_m=0.0)
    advice_bypass = evaluate_narrow_gate_window(
        ego_dist_to_gate_m=15.0, ego_cruise_speed_mps=4.0, ego_width_m=2.5, gate=gate, dynamic_obstacles=[parked_truck]
    )
    assert advice_bypass.action == GateAction.BYPASS_PARKED
    assert advice_bypass.use_stanley_precision is True


def test_module4_five_vehicle_coordinator_and_6m_mutex_zero_score_protection() -> None:
    net = build_reference_port_topology()
    coord = LogisticsFleetCoordinator(net)

    # 初始化 5 辆车：3 信号车已在 A/B/C 附近，2 运输车在路口西等候线外
    fleet = {
        "sig_1": FleetVehicleSnapshot("sig_1", LogisticsVehicleRole.SIGNAL_CAR, 60.0, 0.0, 0.0, "SIGNAL_A"),
        "sig_2": FleetVehicleSnapshot("sig_2", LogisticsVehicleRole.SIGNAL_CAR, 180.0, 0.0, 0.0, "SIGNAL_B"),
        "sig_3": FleetVehicleSnapshot("sig_3", LogisticsVehicleRole.SIGNAL_CAR, 220.0, 200.0, 0.0, "SIGNAL_C"),
        "truck_A": FleetVehicleSnapshot("truck_A", LogisticsVehicleRole.TRUCK, 111.0, 100.0, 0.0, "JUNCTION_W_WAIT"),
        "truck_B": FleetVehicleSnapshot("truck_B", LogisticsVehicleRole.TRUCK, 111.0, 100.0, 0.0, "JUNCTION_W_WAIT"),
    }
    fb = PlatformFeedback()

    # Step 1: 严格顺序锁——仅有 A 可提交，B/C 均不得提前提交；未扫描前两卡车均锁在 8.5m 线外
    cmds1 = coord.step(fleet, fb)
    assert cmds1["sig_1"].api_action == "SUBMIT_SIGNAL_A"
    assert cmds1["sig_2"].api_action is None
    assert cmds1["sig_3"].api_action is None
    assert cmds1["truck_A"].hold_outside_mutex is True and cmds1["truck_A"].api_action is None
    assert cmds1["truck_B"].hold_outside_mutex is True and cmds1["truck_B"].api_action is None

    # Step 2: A/B/C 全确认 -> sig_1 去 O 点，sig_2 去 10m 路障扫描
    fb.signal_a_confirmed = fb.signal_b_confirmed = fb.signal_c_confirmed = True
    fleet["sig_2"].x, fleet["sig_2"].y, fleet["sig_2"].current_node_id = 210.0, 100.0, "SCAN_POINT"
    cmds2 = coord.step(fleet, fb)
    assert cmds2["sig_1"].target_node_id == "WAYPOINT_O"
    assert cmds2["sig_2"].api_action == "SCAN_ROADBLOCK"

    # Step 3: 扫描完成 -> truck_A 发起官方授权申请，但未收到官方批准前仍硬停在 8.5m 线外！
    fb.roadblock_scanned = True
    cmds3 = coord.step(fleet, fb)
    assert cmds3["truck_A"].api_action == "REQUEST_JUNCTION_AUTH"
    assert cmds3["truck_A"].hold_outside_mutex is True
    assert cmds3["truck_B"].api_action is None
    assert cmds3["truck_B"].hold_outside_mutex is True
    assert coord.mutex.state == MutexState.AUTH_REQUESTED

    # Step 4: 平台授予 truck_A 通行权 -> 仅 truck_A 获准进入 6m 互斥区，truck_B 继续硬等待
    fb.junction_auth_granted_to = "truck_A"
    cmds4 = coord.step(fleet, fb)
    assert cmds4["truck_A"].hold_outside_mutex is False
    assert cmds4["truck_B"].hold_outside_mutex is True and cmds4["truck_B"].api_action is None

    # Step 5: truck_A 整车驶出至东侧出口 -> 触发 RELEASE_JUNCTION_AUTH，释放未确认前 truck_B 仍不可申请
    fleet["truck_A"].x, fleet["truck_A"].y, fleet["truck_A"].current_node_id = 129.0, 100.0, "JUNCTION_E_EXIT"
    cmds5 = coord.step(fleet, fb)
    assert cmds5["truck_A"].api_action == "RELEASE_JUNCTION_AUTH"
    assert cmds5["truck_B"].api_action is None and cmds5["truck_B"].hold_outside_mutex is True

    # Step 6: 平台确认释放 -> truck_B 获准发起申请，truck_A 自动绕行前往 BERTH_D 且不走封路边
    fb.junction_release_confirmed_for = "truck_A"
    fb.berth_d_exact_unlocked = True
    cmds6 = coord.step(fleet, fb)
    assert cmds6["truck_B"].api_action == "REQUEST_JUNCTION_AUTH"
    assert cmds6["truck_A"].target_node_id == "BERTH_D"
    assert "WAYPOINT_O" in cmds6["truck_A"].route_node_ids
