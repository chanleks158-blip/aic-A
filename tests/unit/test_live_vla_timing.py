from types import SimpleNamespace as NS

from metacar.models import RegionType
from scripts import run_vla_live


def test_inspection_keeps_driving_without_early_submission(tmp_path, monkeypatch):
    region = NS(id="zone", type=RegionType.NORMAL_PARKING, pos_x=22, pos_y=0,
                ori_z=0, width=6, length=30)
    task = NS(buildings=[], regions=[region], model_dump_json=lambda: "{}")
    msg = NS(scene_status=NS(sub_scene_name="停车区违规检测任务", used_time=1),
             pose_gnss=NS(pos_x=0, pos_y=0, ori_z=0), main_vehicle=NS(speed=0),
             sensor=NS(model_dump_json=lambda: "{}", ego_rgb_cams=[]), obstacles=[])
    commands = []
    api = NS(main_loop=lambda: iter([(msg, []), (msg, [])]),
             set_vehicle_control=lambda control, output: commands.append((control, output)))
    monkeypatch.setattr(run_vla_live, "ROOT", tmp_path)
    run_vla_live.run_session(api, NS(vla_extension=task), engine=object())
    assert len(commands) == 2
    assert all(control.throttle > 0 and output is None for control, output in commands)

def test_visually_detected_empty_space_excludes_occupied_bay():
    import cv2
    import numpy as np
    from src.perception.live_empty_slot import visible_empty_slots

    camera=NS(position=NS(x=0,y=0,z=1.9),orientation=NS(ori_x=0,ori_y=0,ori_z=0),
              intrinsic_matrix=[184.75,0,320,0,138.56,240,0,0,1],image_width=640,image_height=480)
    image=np.full((480,640,3),(90,95,110),dtype=np.uint8)
    def rectangle(start,end,width):
        return np.int32([(round(320+184.75*r/d),round(240+138.56*1.9/d))
                         for d,r in ((start,-width/2),(end,-width/2),(end,width/2),(start,width/2))])
    cv2.polylines(image,[rectangle(6,11,3)],True,(255,255,255),2)
    assert any(8<x<9 and abs(y)<0.1 for (x,y),_,_ in visible_empty_slots(image,camera,(0,0,0)))
    cv2.fillConvexPoly(image,rectangle(6.5,10,2),(30,20,180))
    assert not visible_empty_slots(image,camera,(0,0,0))


def test_preserves_complete_time_prefix_from_camera():
    from src.multimodal.instruction_slicer import split_traffic_instruction
    sentence="最迟在100秒内抵达目标楼栋二单元门口停车，途中最高车速须小于等于30km/h"
    instruction=split_traffic_instruction(sentence)
    assert instruction.ocr_text==sentence
    assert instruction.time_text=="最迟在100秒内"
    assert instruction.location_text=="目标楼栋二单元门口"

def test_color_and_vehicle_category_must_both_match():
    from src.multimodal.violation_engine import parse_functional_zone_rule,is_vehicle_violating_zone_rule
    rule=parse_functional_zone_rule("rule","禁止蓝色小轿车")
    assert is_vehicle_violating_zone_rule(NS(sticker_color="蓝色",vehicle_category="轿车"),rule)
    assert not is_vehicle_violating_zone_rule(NS(sticker_color="蓝色",vehicle_category="三轮车"),rule)
    assert not is_vehicle_violating_zone_rule(NS(sticker_color="红色",vehicle_category="轿车"),rule)


def test_board_joins_partial_number_with_earlier_readable_rule():
    import numpy as np
    from src.perception.live_sticker_observations import LiveStickerObservations

    zone = NS(id="test-area", type=NS(value=2), pos_x=0, pos_y=0, ori_z=0, width=50, length=50)
    tracker = LiveStickerObservations([zone])
    camera = NS(position=NS(x=0,y=0,z=1.9), orientation=NS(ori_x=0,ori_y=0,ori_z=0),
                intrinsic_matrix=[70,0,80,0,70,60,0,0,1], image_width=160,image_height=120)
    frames = {"front": np.zeros((120,160,3), dtype=np.uint8)}
    for offset, text in enumerate(("01不允许蓝色小轿车","R01.不九许熊色小率")):
        tracker.observe([("front",[(text,0.94,(70,40,115,46))])], {"front":camera}, (offset,0,0), frames)
    assert tracker.rules["R01"].target_values == {"蓝色"}


def test_inspection_orbit_has_a_single_deadline_submission(tmp_path, monkeypatch):
    import math
    region = NS(id="zone",type=RegionType.NORMAL_PARKING,pos_x=22,pos_y=0,ori_z=0,width=6,length=30)
    task = NS(buildings=[],regions=[region],model_dump_json=lambda:"{}")
    # 持续绕圈的车一直有速度，也不能无限等待下一个巡检点。
    def messages():
        for t in range(210):
            clock[0]=float(t)
            yield NS(scene_status=NS(sub_scene_name="违规检测",used_time=t),
                     pose_gnss=NS(pos_x=3*math.cos(t/4),pos_y=3*math.sin(t/4),ori_z=0),
                     main_vehicle=NS(speed=1),sensor=NS(ego_rgb_cams=[],model_dump_json=lambda:"{}"),
                     obstacles=[]), []
    clock=[0.0]
    submissions=[]
    api=NS(main_loop=messages,set_vehicle_control=lambda control,output:
           submissions.append(clock[0]) if output is not None else None)
    monkeypatch.setattr(run_vla_live,"ROOT",tmp_path)
    monkeypatch.setattr(run_vla_live,"time",NS(monotonic=lambda:clock[0]))
    monkeypatch.setattr(run_vla_live,"inspection_points",lambda *args:[(30+i,0) for i in range(50)])
    run_vla_live.run_session(api,NS(vla_extension=task),engine=object())
    assert submissions==[190.0]


def test_rule_parser_recovers_ocr_lookalikes_and_sibling_prefix():
    import numpy as np
    from src.perception.live_sticker_observations import LiveStickerObservations

    zone = NS(id="fn-zone", type=NS(value=2), pos_x=0, pos_y=0, ori_z=0, width=50, length=50)
    tracker = LiveStickerObservations([zone])
    camera = NS(position=NS(x=0, y=0, z=1.9), orientation=NS(ori_x=0, ori_y=0, ori_z=0),
                intrinsic_matrix=[70, 0, 80, 0, 70, 60, 0, 0, 1], image_width=160, image_height=120)
    frames = {"front": np.zeros((120, 160, 3), dtype=np.uint8)}
    tracker.observe([("front", [("R02禁止三轮车", 0.96, (20, 20, 120, 35)),
                                ("01不充许蓝色小桥车", 0.92, (20, 36, 120, 50))])],
                    {"front": camera}, (30, -4, 3.14), frames)
    assert set(tracker.rules.keys()) == {"R01", "R02"}
    assert tracker.rules["R01"].target_values == {"蓝色"}
    assert "轿车" in tracker.rules["R01"].required_categories
    assert tracker.rules["R02"].target_values == {"三轮车"}


def test_functional_zone_route_passes_entrance_board_straight_first():
    zone = NS(id="fn-zone", type=RegionType.FUNCTION_ZONE, pos_x=0, pos_y=0, ori_z=0, width=50, length=50)
    pts = run_vla_live.inspection_points([zone], (34.6, -4.05))
    # 第一个路点正对入口规则牌沿起始车道直穿进入，保证读取正面规则牌。
    assert abs(pts[0][1] - (-4.05)) < 0.2
    assert 10.0 <= pts[0][0] <= 20.0
    assert len(pts) >= 7
    # 入口侧南北折返边须距入口规则牌立杆（x=+25.0）留足 >=2.8m 横向余量，避免被立杆卡阻。
    assert pts[4][0] >= 27.8 and pts[5][0] >= 27.8


def test_normal_parking_interpolates_occluded_divider_for_straddling_car():
    from src.perception.live_sticker_observations import LiveStickerObservations

    normal = NS(id="p0", type=RegionType.NORMAL_PARKING, pos_x=26.2, pos_y=0.0, ori_z=0.0, length=30.0, width=6.0)
    restricted = NS(id="p1", type=RegionType.RESTRICTED_PARKING, pos_x=26.2, pos_y=21.9, ori_z=0.0, length=30.0, width=30.0)
    tracker = LiveStickerObservations([normal, restricted])
    # 车位宽 3m（隔线在 -15,-12,-9,-6,-3,0,3...），假设 -6 隔线被跨线车遮挡未直接观测到。
    for off in (-15.0, -12.0, -9.0, -3.0, 0.0, 3.0):
        tracker.dividers["p0"].append([off, [(10.0, 5.0), (20.0, -7.0)]])
    # B-01 正好骑在被遮挡的 -6.0 隔线上（x = 26.2 - 6.0 = 20.2）；B-02 规范停在 (-12,-9) 中心（x = 15.7）。
    for tag, gx in (("B-01", 20.2), ("B-02", 15.7)):
        tr = tracker.tracks[tag]
        tr.ground_points = [(gx, 0.0), (gx + 0.05, 0.05)]
        tr.colors = ["红色", "红色"]
        tr.categories = ["轿车", "轿车"]
        tr.hatched_ground = [False, False]
    parked, _ = tracker.reports()
    assert "B-01" in parked
    assert "B-02" not in parked


def test_forbidden_parking_filters_low_confidence_prefix_duplicate():
    from src.perception.live_sticker_observations import LiveStickerObservations

    zone = NS(id="restricted", type=RegionType.RESTRICTED_PARKING,
              pos_x=0.0, pos_y=0.0, ori_z=0.0, width=30.0, length=30.0)
    tracker = LiveStickerObservations([zone])
    confirmed = tracker.tracks["T-12"]
    confirmed.rays = [(0.0, 10.0, -1.5), (0.3, 10.1, -1.6)]
    confirmed.ground_points = [(0.0, 0.0), (0.1, 0.2)]
    confirmed.hatched_ground = [True, True]
    confirmed.confidences = [0.93, 0.87]
    uncertain = tracker.tracks["IT-12"]
    uncertain.rays = [(0.0, 10.0, -1.2)]
    uncertain.ground_points = [(3.0, 0.1)]
    uncertain.hatched_ground = [True]
    uncertain.confidences = [0.76]
    assert tracker.reports()[0] == ["T-12"]


def test_parking_strip_edge_requires_agreement_when_seen_from_one_side():
    from src.perception.live_sticker_observations import LiveStickerObservations

    zone = NS(id="normal", type=RegionType.NORMAL_PARKING,
              pos_x=0.0, pos_y=0.0, ori_z=0.0, width=6.0, length=30.0)
    tracker = LiveStickerObservations([zone])
    track = tracker.tracks["T-17"]
    track.ground_points = [(-15.9, -0.8), (-14.8, 1.2), (-14.05, 1.0)]
    track.hatched_ground = [False] * 3
    assert tracker.reports()[0] == []
    track.ground_points = [(-16.2, -0.8), (-16.1, 0.2), (-16.4, 1.0)]
    assert tracker.reports()[0] == ["T-17"]


def test_function_zone_canopy_suffix_requires_a_visually_confirmed_format():
    from src.multimodal.violation_engine import parse_functional_zone_rule
    from src.perception.live_sticker_observations import LiveStickerObservations

    zone = NS(id="zone", type=RegionType.FUNCTION_ZONE,
              pos_x=0.0, pos_y=0.0, ori_z=0.0, width=50.0, length=50.0)
    tracker = LiveStickerObservations([zone])
    tracker.rules["R17"] = parse_functional_zone_rule("R17", "禁止三轮车")
    tracker.rule_regions["R17"] = zone.id
    candidate = tracker.canopy_suffixes["38"]
    candidate.ground_points = [(3.1, 4.0)]
    candidate.categories = ["三轮车"]
    candidate.confidences = [0.93]
    tracker.tracks["Q-19"].confidences = [0.90]
    assert tracker.reports()[1] == {"R17": []}
    tracker.tracks["Q-24"].confidences = [0.88]
    assert tracker.reports()[1] == {"R17": ["Q-38"]}
    tracker.tracks["S-49"].confidences = [0.92]
    tracker.tracks["S-66"].confidences = [0.89]
    assert tracker.reports()[1] == {"R17": []}


def test_inspection_points_sweeps_wide_and_narrow_gap_restricted_zones():
    import math
    from scripts.run_vla_live import inspection_points

    normal = NS(id="16606", type=RegionType.NORMAL_PARKING,
                pos_x=26.2, pos_y=0.0, ori_z=0.0, length=30.0, width=6.0)
    # 1) 原版 30x30 (gap=3.9m)：保持 9 点内部巡检，第一条走廊 y=4.95 不变
    restricted_v1 = NS(id="16846", type=RegionType.RESTRICTED_PARKING,
                       pos_x=26.2, pos_y=21.9, ori_z=0.0, length=30.0, width=30.0)
    pts_v1 = inspection_points([normal, restricted_v1], (-0.15, 0.0))
    assert len(pts_v1) == 9
    assert abs(pts_v1[0][1] - 4.95) < 1e-6

    # 2) 泛化版 40x40 (gap=3.1m)：首段走间隙通道 middle + 3 条内部东西向横穿走廊（正对车门/顶牌）+ 外侧掉头
    restricted_v2 = NS(id="16846", type=RegionType.RESTRICTED_PARKING,
                       pos_x=26.2, pos_y=26.1, ori_z=0.0, length=40.0, width=40.0)
    pts_v2 = inspection_points([normal, restricted_v2], (-0.15, 0.0))
    ys_v2 = sorted({round(p[1], 2) for p in pts_v2})
    assert len(ys_v2) == 4
    assert ys_v2[0] >= 4.50
    assert len([y for y in ys_v2 if 6.1 < y < 46.1]) == 3
    assert any(p[0] > 48.0 for p in pts_v2) and any(p[0] < 4.0 for p in pts_v2)

    # 3) 极端泛化：零间隙/大旋转禁停区兜底仍必须进入禁停区内部扫描
    restricted_rot = NS(id="rot", type=RegionType.RESTRICTED_PARKING,
                        pos_x=26.2, pos_y=23.5, ori_z=45.0, length=36.0, width=36.0)
    pts_rot = inspection_points([normal, restricted_rot], (0.0, 0.0))
    interior_rot = [p for p in pts_rot if math.hypot(p[0] - 26.2, p[1] - 23.5) < 17.0]
    assert len(interior_rot) >= 4


def test_public_obstacle_hazard_yields_to_crossing_moving_car():
    from scripts.run_vla_live import _public_obstacle_hazard

    crossing_car = NS(
        id=1, type=NS(name="CAR"),
        pos_x=6.0, pos_y=4.0, vel_x=0.0, vel_y=-4.0,
        length=4.6, width=2.0, ori_z=90.0,
    )
    slot = NS(
        id=2, type=NS(name="PARKING_SLOT"),
        pos_x=3.0, pos_y=0.0, vel_x=0.0, vel_y=0.0,
        length=5.5, width=2.5, ori_z=0.0,
    )
    clearance, is_moving, statics, dyn_keepouts, evade, _ = _public_obstacle_hazard([crossing_car, slot], 0.0, 0.0, 0.0, 2.5)
    assert is_moving is True
    assert clearance is not None and clearance <= 6.0
    assert statics == []
    assert len(dyn_keepouts) == 3
    assert evade is None  # 穿越前方 6m 处，停在原地 (0,0) 安全，无需侧向逃逸

    # 侧方直冲车身（即使 SDK vel_x=vel_y=0，通过相邻帧差分测出真实来车速度，触发垂直于来车射线的逃逸向量）
    cache = {}
    ram_t0 = NS(id=9, type=NS(name="CAR"), pos_x=0.0, pos_y=10.0, vel_x=0.0, vel_y=0.0, length=4.6, width=2.0, ori_z=90.0)
    ram_t1 = NS(id=9, type=NS(name="CAR"), pos_x=0.0, pos_y=9.6, vel_x=0.0, vel_y=0.0, length=4.6, width=2.0, ori_z=90.0)
    _public_obstacle_hazard([ram_t0], 0.0, 0.0, 0.0, 0.0, obs_velocity_cache=cache, now_t=1.0)
    _, is_moving_ram, _, _, evade_ram, _ = _public_obstacle_hazard([ram_t1], 0.0, 0.0, 0.0, 0.0, obs_velocity_cache=cache, now_t=1.1)
    assert is_moving_ram is True
    assert evade_ram is not None and abs(evade_ram[0]) > 0.7

    static_cone = NS(
        id=3, type=NS(name="CONE"),
        pos_x=8.0, pos_y=0.5, vel_x=0.0, vel_y=0.0,
        length=1.0, width=1.0, ori_z=0.0,
    )
    clearance2, is_moving2, statics2, _, evade2, _ = _public_obstacle_hazard([static_cone], 0.0, 0.0, 0.0, 2.0)
    assert is_moving2 is False
    assert clearance2 is not None and clearance2 < 10.5
    assert len(statics2) == 1
    assert evade2 is None


def test_functional_zone_ghost_dedup_and_rule_suspect_priority():
    from src.multimodal.violation_engine import parse_functional_zone_rule
    from src.perception.live_sticker_observations import LiveStickerObservations, SurveyObstacle

    zone = NS(id="fn", type=RegionType.FUNCTION_ZONE, pos_x=0.0, pos_y=0.0, ori_z=0.0, width=50.0, length=50.0)
    tracker = LiveStickerObservations([zone])
    tracker.rules["R01"] = parse_functional_zone_rule("R01", "不允许红色小轿车")
    tracker.rules["R02"] = parse_functional_zone_rule("R02", "禁止三轮车")
    tracker.rule_regions["R01"] = zone.id
    tracker.rule_regions["R02"] = zone.id

    # 1) 同体单帧重影（C-07 距离 4 视点 C-01 仅 3.6m，同绿三轮车）应被抑制
    tr1 = tracker.tracks["C-01"]
    tr1.rays = [(25.0, -4.0, 2.3), (24.0, -3.0, 2.2), (22.0, 5.0, -1.8), (15.0, 2.0, -0.2)]
    tr1.ground_points = [(20.3, 1.2), (19.9, 1.0), (20.8, 1.3)]
    tr1.colors = ["绿色", "绿色", "绿色", "绿色"]
    tr1.categories = ["三轮车", "三轮车", "三轮车", "三轮车"]
    tr1.confidences = [0.92, 0.90, 0.89, 0.91]

    ghost = tracker.tracks["C-07"]
    ghost.rays = [(13.0, -5.0, 0.7)]
    ghost.ground_points = [(17.4, -1.1)]
    ghost.colors = ["绿色"]
    ghost.categories = ["三轮车"]
    ghost.confidences = [0.80]

    red_car = tracker.tracks["C-05"]
    red_car.rays = [(-12.0, 18.0, -2.5)]
    red_car.ground_points = [(-18.9, 14.8)]
    red_car.colors = ["红色"]
    red_car.categories = ["轿车"]
    red_car.confidences = [0.85]

    _, violations = tracker.reports()
    assert violations["R02"] == ["C-01"]
    assert violations["R01"] == ["C-05"]

    # 2) 车身视觉色别规则疑似优先级：红车/三轮车应命中疑似违规，蓝车不命中
    b_red = SurveyObstacle(-15.0, 14.0, observations=50)
    b_red.color_counts["红色"] = 45
    b_red.category_counts["轿车"] = 45
    b_blue = SurveyObstacle(10.0, -15.0, observations=80)
    b_blue.color_counts["蓝色"] = 80
    b_blue.category_counts["轿车"] = 80
    b_tri = SurveyObstacle(18.0, 1.0, observations=60)
    b_tri.color_counts["绿色"] = 50
    b_tri.category_counts["三轮车"] = 50
    assert tracker.is_body_rule_suspect(b_red) is True
    assert tracker.is_body_rule_suspect(b_tri) is True
    assert tracker.is_body_rule_suspect(b_blue) is False


def test_dynamic_perimeter_patrol_covers_four_sides_for_dynamic_scenes():
    from scripts.run_vla_live import _dynamic_perimeter_patrol

    fn = NS(id="fn", type=RegionType.FUNCTION_ZONE, pos_x=0.0, pos_y=0.0, ori_z=0.0, length=50.0, width=50.0)
    pts_fn = _dynamic_perimeter_patrol([fn], (28.0, -4.0), functional_survey=True)
    assert len(pts_fn) == 8
    assert pts_fn[0][0] >= 25.5 and pts_fn[0][1] >= 25.5
    assert any(p[1] <= -25.5 for p in pts_fn) and any(p[0] <= -25.5 for p in pts_fn)

    normal = NS(id="n", type=RegionType.NORMAL_PARKING, pos_x=26.2, pos_y=0.0, ori_z=0.0, length=30.0, width=6.0)
    wide = NS(id="r", type=RegionType.RESTRICTED_PARKING, pos_x=26.2, pos_y=26.1, ori_z=0.0, length=40.0, width=40.0)
    pts_pk = _dynamic_perimeter_patrol([normal, wide], (49.0, 4.55), functional_survey=False)
    assert len(pts_pk) == 6
    assert 45.0 <= pts_pk[0][0] <= 46.5 and abs(pts_pk[0][1] - 26.1) < 1e-6
    assert any(p[1] >= 46.5 for p in pts_pk) and any(p[0] <= 7.0 for p in pts_pk)


def test_normal_parking_end_slot_snaps_divider_pitch_without_drift_false_positive():
    from src.perception.live_sticker_observations import LiveStickerObservations

    normal = NS(id="n", type=RegionType.NORMAL_PARKING, pos_x=26.2, pos_y=0.0, ori_z=0.0, length=30.0, width=6.0)
    wide = NS(id="r", type=RegionType.RESTRICTED_PARKING, pos_x=26.2, pos_y=26.1, ori_z=0.0, length=40.0, width=40.0)
    tracker = LiveStickerObservations([normal, wide])
    # 模拟宽 FOV 相机观测到略有 -0.06m 误差的车位隔线（若仅从左端累加 11 次将漂移 -0.66m 误判右端合法车）
    for offset in (-12.50, -10.06, -7.62, -5.18):
        tracker.dividers["n"].append([offset, [(10.0, 4.5), (14.0, 4.5)]])
    legal = tracker.tracks["B-01"]
    legal.rays = [(38.0, 4.5, -1.2), (40.0, 4.5, -1.5), (42.0, 4.5, -2.0)]
    legal.ground_points = [(40.19, 0.25), (40.05, 0.68), (40.23, 0.74)]
    legal.hatched_ground = [False, False, False]
    legal.colors = ["红色", "红色", "红色"]
    legal.categories = ["轿车", "轿车", "轿车"]
    legal.confidences = [0.92, 0.90, 0.91]
    parked, _ = tracker.reports()
    assert "B-01" not in parked

    # 真正骑线停放的车（along=0.0 正压中线）仍必须被稳定检出
    illegal = tracker.tracks["B-09"]
    illegal.rays = [(24.0, 4.5, -1.1), (26.2, 4.5, -1.57), (28.4, 4.5, -2.0)]
    illegal.ground_points = [(26.2, 0.1), (26.15, 0.2), (26.25, -0.1)]
    illegal.hatched_ground = [False, False, False]
    illegal.colors = ["红色", "红色", "红色"]
    illegal.categories = ["轿车", "轿车", "轿车"]
    illegal.confidences = [0.92, 0.90, 0.91]
    parked2, _ = tracker.reports()
    assert "B-09" in parked2 and "B-01" not in parked2

    # 即使暂未观测到任何隔线，宽 6m 单排正常区端头合法车仍须按垂直车位核验，不得误报
    tracker_nomark = LiveStickerObservations([normal, wide])
    legal2 = tracker_nomark.tracks["B-03"]
    legal2.rays = [(38.0, 4.5, -1.2), (40.0, 4.5, -1.5), (42.0, 4.5, -2.0)]
    legal2.ground_points = [(40.35, 1.16), (40.05, 1.19), (40.76, 0.93)]
    legal2.hatched_ground = [False, False, False]
    legal2.colors = ["红色", "红色", "红色"]
    legal2.categories = ["轿车", "轿车", "轿车"]
    legal2.confidences = [0.92, 0.90, 0.91]
    # 跨车误读清洗：B-02 在 B-03 处误读 1 帧 + 在禁停区实读 1 帧，清洗后仍正确检出 B-02 且不误报 B-03
    split = tracker_nomark.tracks["B-02"]
    split.rays = [(39.0, 4.5, -1.4), (7.0, 24.3, 0.0)]
    split.ground_points = [(40.60, 0.20), (14.83, 24.37)]
    split.hatched_ground = [False, True]
    split.colors = ["红色", "红色"]
    split.categories = ["轿车", "轿车"]
    split.confidences = [0.85, 0.88]
    parked3, _ = tracker_nomark.reports()
    assert "B-03" not in parked3 and "B-02" in parked3


def test_functional_zone_retains_roof_spread_and_ignores_sandy_ground():
    import cv2
    import numpy as np
    from src.multimodal.violation_engine import parse_functional_zone_rule
    from src.perception.live_sticker_observations import LiveStickerObservations, inspection_corridor

    # 1) 功能区 5 视点三轮车纵深扩散 ~2.8m 不应被 2.5m 门限误丢弃；且 1 视点同色重影靠近确认车中位落点时应被抑制
    zone = NS(id="fn", type=RegionType.FUNCTION_ZONE, pos_x=0.0, pos_y=0.0, ori_z=0.0, width=50.0, length=50.0)
    tracker = LiveStickerObservations([zone])
    tracker.rules["R01"] = parse_functional_zone_rule("R01", "不允许蓝色小轿车")
    tracker.rules["R02"] = parse_functional_zone_rule("R02", "禁止三轮车")
    tracker.rule_regions["R01"] = zone.id
    tracker.rule_regions["R02"] = zone.id

    tri = tracker.tracks["C-03"]
    tri.rays = [(25.0, -5.0, 2.2), (25.0, -4.0, 2.18), (25.0, -3.0, 2.15), (25.0, -2.0, 2.12), (25.0, -1.0, 2.10)]
    tri.ground_points = [(20.4, 1.3), (19.5, 4.9), (18.7, 4.4), (20.2, 1.5), (17.2, 5.2)]
    tri.colors = ["绿色"] * 5
    tri.categories = ["三轮车"] * 5
    tri.confidences = [0.89] * 5

    blue_car = tracker.tracks["C-04"]
    # 浅交角射线在 (15.9, 13.9) 相交，而真实地面中位落点在 (20.5, 10.7)
    blue_car.rays = [(25.0, 5.0, 2.38), (25.0, 7.0, 2.48)]
    blue_car.ground_points = [(20.5, 10.7), (20.6, 10.8), (20.4, 10.6)]
    blue_car.colors = ["蓝色", "蓝色"]
    blue_car.categories = ["轿车", "轿车"]
    blue_car.confidences = [0.92, 0.91]

    ghost = tracker.tracks["C-02"]
    ghost.rays = [(22.0, 6.0, 2.5)]
    ghost.ground_points = [(17.8, 9.0)]  # 距 (20.5, 10.7) 仅 3.2m
    ghost.colors = ["蓝色"]
    ghost.categories = ["轿车"]
    ghost.confidences = [0.82]

    _, violations = tracker.reports()
    assert violations["R02"] == ["C-03"]
    assert violations["R01"] == ["C-04"]

    # 2) 蓝底边界外低饱和沙土路面（H=18, S=90）不得被误判为橙色车体障碍；高饱和橙车（S=190）应稳定检出
    cam = NS(
        image_width=640, image_height=360,
        intrinsic_matrix=[184.75, 0.0, 320.0, 0.0, 184.75, 180.0, 0.0, 0.0, 1.0],
        position=NS(x=0.0, y=0.0, z=1.5),
    )
    hsv_scene = np.zeros((360, 640, 3), dtype=np.uint8)
    hsv_scene[:, :400] = (102, 120, 180)   # 浅蓝功能区路面（占多数行宽）
    hsv_scene[:, 400:] = (18, 90, 175)     # 区外沙土路面（低饱和，S=90）
    bgr_sand = cv2.cvtColor(hsv_scene, cv2.COLOR_HSV2BGR)
    vis_sand, body_sand = inspection_corridor(bgr_sand, cam, include_amber=True)
    assert vis_sand is True and body_sand is None

    hsv_car = hsv_scene.copy()
    hsv_car[210:255, 290:350] = (16, 190, 170)  # 正前方饱和橙棕色车体
    bgr_car = cv2.cvtColor(hsv_car, cv2.COLOR_HSV2BGR)
    vis_car, body_car = inspection_corridor(bgr_car, cam, include_amber=True)
    assert vis_car is True and body_car is not None and body_car[0] < 10.0
