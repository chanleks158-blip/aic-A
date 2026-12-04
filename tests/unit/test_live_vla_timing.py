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
