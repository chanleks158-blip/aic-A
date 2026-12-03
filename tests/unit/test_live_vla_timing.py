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
