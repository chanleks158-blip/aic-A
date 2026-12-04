"""VLA 训练入口，使用官方摄像头、任务区域、主车定位与结构化输出。"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters.live_metacar_bridge import (build_vla_extension_output, extract_vla_buildings_lexicon,
                                              to_metacar_vehicle_control)
from src.adapters.schemas import GearMode, VehicleControlCmd
from src.driving.controllers import LateralParams, PurePursuitController
from src.driving.geometry import resample_polyline, world_to_vehicle_frame
from src.multimodal.instruction_slicer import split_traffic_instruction
from src.perception.ocr_interface import OCRDetection, RapidOCRLazyAdapter
from src.planning.building_navigation import entrance_path, path_around_buildings


def recognize(frames, engine, parking_survey=False, read_rule_board=False, sticker_memory=None):
    import numpy as np
    results = []
    for frame in frames:
        image=frame.frame
        detections=[] if parking_survey else engine.recognize(image)
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,(14,90,90),(43,255,255))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        proposals=[]
        if read_rule_board:
            dark=cv2.inRange(hsv,(0,0,0),(180,255,64))
            dark=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(7,3)))
            boards=cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in sorted(boards,key=cv2.contourArea,reverse=True)[:6]:
                x,y,w,h=cv2.boundingRect(contour)
                if w<45 or h<15 or not 1.3*h<w<6*h or y+h>image.shape[0]*0.7:
                    continue
                enlarged=cv2.resize(image[y:y+h,x:x+w],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                for hit in engine.recognize(enlarged):
                    a,b,c,d=hit.bbox_xyxy
                    detections.append(OCRDetection(hit.text,hit.confidence,(x+a/3,y+b/3,x+c/3,y+d/3)))
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            survey=parking_survey or read_rule_board
            if w>=9 and h>=4 and 1.2*h<=w<=10*h and w<image.shape[1]*0.75 and y<image.shape[0]*0.8:
                if survey and (y>image.shape[0]*0.67 or y+h<image.shape[0]*0.36):
                    continue
                score=w*h
                if survey:
                    score=min(w,110)*min(h,37)/(1+abs(y+h/2-image.shape[0]*0.50)/35)
                proposals.append((score,x,y,w,h,contour))
                if (parking_survey or read_rule_board) and w>4*h and h>=8:
                    # 顶棚的黄色横带可能与上方编号牌粘连，单独读取横带以上的小矩形。
                    local=(mask[y:y+h,x:x+w]>0)
                    counts=np.sum(local,axis=1)
                    wide=np.flatnonzero(counts>0.48*w)
                    if len(wide) and wide[0]>=4:
                        cut=int(wide[0])
                        ys,xs=np.nonzero(local[:cut])
                        if len(xs):
                            left,right=int(xs.min()),int(xs.max()+1)
                            if 1.2*cut<right-left<5*cut:
                                sx,sw=x+left,right-left
                                poly=np.int32([[[sx,y]],[[sx+sw,y]],[[sx+sw,y+cut]],[[sx,y+cut]]])
                                proposals.append((min(sw,110)*min(cut,37),sx,y,sw,cut,poly))
        for _,x,y,w,h,contour in sorted(proposals,key=lambda p:p[0],reverse=True)[:5 if parking_survey or read_rule_board else 3]:
            if parking_survey or w < 125:
                crop = image[y:y+h, x:x+w]
                enlarged = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                hits=engine.recognize_line(enlarged)
                tag_pattern=r"[A-Za-z]{1,3}[-－][0-9]{1,5}"
                if (parking_survey or read_rule_board) and not any(re.fullmatch(tag_pattern,hit.text) and hit.confidence>0.75 for hit in hits):
                    padded=cv2.copyMakeBorder(crop,2,2,3,3,cv2.BORDER_REPLICATE)
                    padded=cv2.resize(padded,(155,48),interpolation=cv2.INTER_CUBIC)
                    candidates=engine.recognize_line(padded)+engine.recognize_line(cv2.flip(padded,1))
                    qualified=[h for h in candidates if re.fullmatch(tag_pattern,h.text) and h.confidence>0.75]
                    if qualified:
                        hits=[max(qualified,key=lambda h:h.confidence)]
                if (parking_survey or read_rule_board) and not any(re.fullmatch(tag_pattern,hit.text) and hit.confidence>0.75 for hit in hits):
                    polygon=cv2.approxPolyDP(contour,0.055*cv2.arcLength(contour,True),True)
                    if len(polygon)==4 and cv2.isContourConvex(polygon):
                        pts=polygon.reshape(4,2).astype(np.float32)
                        pts=pts[np.argsort(pts[:,1])]
                        top=pts[:2][np.argsort(pts[:2,0])]
                        bottom=pts[2:][np.argsort(pts[2:,0])]
                        source=np.float32([top[0],top[1],bottom[1],bottom[0]])
                        matrix=cv2.getPerspectiveTransform(source,np.float32([[0,0],[127,0],[127,39],[0,39]]))
                        face=cv2.warpPerspective(image,matrix,(128,40))
                        for variant in (face,cv2.flip(face,1)):
                            extra=engine.recognize_line(variant)
                            valid=[hit for hit in extra if re.fullmatch(tag_pattern,hit.text) and hit.confidence>0.73]
                            if valid:
                                hits=valid
                                break
                if parking_survey or read_rule_board:
                    sticker_format=r"[A-Z]{1,3}[-－][0-9]{1,5}"
                    if not any(re.fullmatch(sticker_format,h.text.strip().upper()) and h.confidence>=0.75 for h in hits):
                        mirrored=engine.recognize_line(cv2.flip(enlarged,1))
                        plausible=[h for h in mirrored if re.fullmatch(sticker_format,h.text.strip().upper()) and h.confidence>=0.75]
                        if plausible:
                            hits=plausible
                if sticker_memory is not None and (parking_survey or read_rule_board):
                    prefixes=sticker_memory.setdefault("prefixes",set())
                    counts=sticker_memory.setdefault("candidate_views",{})
                    strong=[item for item in hits + detections if re.fullmatch(tag_pattern,item.text)
                            and item.confidence>=0.82]
                    if strong:
                        prefixes.update(item.text.upper().replace("－","-").split("-")[0] for item in strong)
                    if prefixes and w>=12 and h>=4 and not any(
                            re.fullmatch(tag_pattern,item.text) and item.confidence>=0.82 for item in hits):
                        padded=cv2.resize(cv2.copyMakeBorder(crop,2,2,3,3,cv2.BORDER_REPLICATE),(155,48),
                                          interpolation=cv2.INTER_CUBIC)
                        tag=engine.recognize_sticker_candidate(padded,prefixes)
                        if tag:
                            views=counts.setdefault(tag,set())
                            views.add((str(frame.id),round((x+w/2)/12),round(w/4)))
                            same_body=any(
                                item.text.upper().replace("－","-")==tag and item.confidence>=0.82
                                and y+h < (item.bbox_xyxy[1]+item.bbox_xyxy[3])/2 < y+3*w
                                and abs((item.bbox_xyxy[0]+item.bbox_xyxy[2])/2-x-w/2)<2*w
                                for item in detections)
                            if len(views)>=2 or same_body:
                                hits=[OCRDetection(tag,0.77)]
                if survey and sticker_memory is not None:
                    known=sticker_memory.get("prefixes",())
                    normalized=[]
                    for hit in hits:
                        marker=re.fullmatch(r"([A-Za-z]{1,3})[.·•－—]([0-9]{1,5})",hit.text)
                        if marker and hit.confidence>=0.85 and marker[1].upper() in known:
                            normalized.append(OCRDetection(f"{marker[1].upper()}-{marker[2]}",hit.confidence))
                        else:
                            normalized.append(hit)
                    hits=normalized
                for hit in hits:
                    if (parking_survey or read_rule_board) and re.fullmatch(tag_pattern,hit.text) and hit.confidence>=0.75:
                        # 同一车身侧面与车顶均已读出时，用车顶位置做地面投影。
                        detections=[item for item in detections if not (
                            item.text.upper()==hit.text.upper() and item.bbox_xyxy[1]>y+h
                            and item.bbox_xyxy[1]<y+3*w
                            and abs((item.bbox_xyxy[0]+item.bbox_xyxy[2])/2-x-w/2)<2*w)]
                    if hit.text and hit.confidence>=0.55 and hit.text not in {d.text for d in detections}:
                        detections.append(OCRDetection(hit.text, hit.confidence, (x,y,x+w,y+h)))
        if parking_survey or read_rule_board:
            # 部分车顶牌与车篷同色相连，车身侧面的白字提供第二个真实读数。
            low=int(image.shape[0]*0.50)
            high=int(image.shape[0]*0.81)
            whites=cv2.inRange(hsv[low:high],(0,0,155),(180,90,255))
            joined=cv2.morphologyEx(whites,cv2.MORPH_CLOSE,np.ones((2,5),np.uint8))
            strips=[]
            for cont in cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                x,y,w,h=cv2.boundingRect(cont)
                if 14<=w<=110 and 4<=h<=23 and 1.8*h<w<7.0*h:
                    strips.append((w*h,x,y+low,w,h))
            for _,x,y,w,h in sorted(strips,reverse=True)[:3]:
                crop=image[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
                text_img=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                for hit in engine.recognize_line(text_img):
                    if hit.confidence<0.83 or not re.fullmatch(r"[A-Za-z]{1,3}-[0-9]{1,5}",hit.text):
                        continue
                    if any(d.text.upper()==hit.text.upper() for d in detections):
                        continue
                    # 找同车上方实际标牌，统一按车顶标牌描述相机方位及车身颜色。
                    candidates=[(px,py,pw,ph) for _,px,py,pw,ph,_cont in proposals
                                if py+ph<y and y-py<4*w and 0.45*w<=pw<=2.8*w and abs(px+pw/2-x-w/2)<1.7*w]
                    if candidates:
                        px,py,pw,ph=min(candidates,key=lambda a:abs(a[0]+a[2]/2-x-w/2)+0.18*(y-a[1]))
                        detections.append(OCRDetection(hit.text,hit.confidence,(px,py,px+pw,py+ph)))
        results.append((str(frame.id), [(item.text, item.confidence, item.bbox_xyxy) for item in detections]))
    return results


def inspection_points(regions, origin):
    """沿停放区域外轮廓巡检；单个功能区再从两条内部通道观察贴纸。"""
    from src.driving.geometry import vehicle_obb_corners
    import numpy as np

    allowed=[region for region in regions if region.type.value==0]
    restricted_regions=[region for region in regions if region.type.value==1]
    if len(allowed)==1 and len(restricted_regions)==1:
        a,b=allowed[0],restricted_regions[0]
        yaw=-math.radians(a.ori_z)
        u,v=world_to_vehicle_frame(a.pos_x,a.pos_y,yaw,b.pos_x,b.pos_y)
        gap=abs(v)-(a.width+b.width)/2
        if 3.6<gap<12 and abs(math.sin(math.radians(b.ori_z-a.ori_z)))<0.1:
            sign=math.copysign(1,v)
            local_start=world_to_vehicle_frame(a.pos_x,a.pos_y,yaw,*origin)
            low=min(-a.length/2,u-b.length/2)
            high=max(a.length/2,u+b.length/2)
            left_first=abs(local_start[0]-low)<abs(local_start[0]-high)
            near,far=(low-6,high+6) if left_first else (high+6,low-6)
            outer=math.copysign(1,near-far)
            middle=sign*(a.width/2+gap/2)
            # 从两个停车区间的平直通道开始，预留外侧转弯半径再沿边界巡检。
            first_lane=v-sign*b.width/4
            second_lane=v+sign*b.width/4
            checked=[(near,middle),(far,middle),(far-outer*2,first_lane),
                     (near,first_lane),(near+outer*2,second_lane),(far,second_lane),
                     (far,-sign*(a.width/2+5)),(near,-sign*(a.width/2+5))]
            return [(a.pos_x+u*math.cos(yaw)-v*math.sin(yaw),
                     a.pos_y+u*math.sin(yaw)+v*math.cos(yaw)) for u,v in checked]

    corners = [point for region in regions
               for point in vehicle_obb_corners(region.pos_x, region.pos_y, -math.radians(region.ori_z),
                                               region.length+7, region.width+7)]
    if not corners:
        return []
    perimeter = cv2.convexHull(np.array(corners,dtype=np.float32)).reshape(-1,2).tolist()
    first = min(range(len(perimeter)), key=lambda i: math.dist(origin, perimeter[i]))
    points = [tuple(p) for p in perimeter[first:]+perimeter[:first]]
    if len(regions)==1 and regions[0].type.value==2:
        reg=regions[0]
        yaw=-math.radians(reg.ori_z)
        u,v=world_to_vehicle_frame(reg.pos_x,reg.pos_y,yaw,*origin)
        # 入口已在起点。先从起点向区域另一端穿行，再按相机可读距离覆盖相邻行。
        if abs(v)/max(reg.width,1)>abs(u)/max(reg.length,1):
            yaw+=math.pi/2
            u,v=v,-u
            length,width=reg.width,reg.length
        else:
            length,width=reg.length,reg.width
        reach=math.copysign(length/2+4,u)
        count=max(2,math.ceil(width/11))
        lanes=[-width/2+(k+0.5)*width/count for k in range(count)]
        board_side=v+math.copysign(min(10.0,width/5),v or 1.0)
        nearest=min(range(count),key=lambda k:abs(lanes[k]-board_side))
        preferred=-1 if nearest<count/2 else 1
        order=[nearest]
        for direction in (preferred,-preferred):
            n=nearest+direction
            while 0<=n<count:
                order.append(n)
                n+=direction
        local=[(reach,board_side)]
        side=reach
        for index,row in enumerate(order):
            if index>0:
                local.append((side,lanes[row]))
            side=-side
            local.append((side,lanes[row]))
        return [(reg.pos_x+a*math.cos(yaw)-b*math.sin(yaw),
                 reg.pos_y+a*math.sin(yaw)+b*math.cos(yaw)) for a,b in local]
    if len(regions)>1:
        points.append(points[0])
        # 在并排正常区和禁停区之间沿可通行间隙读取车身贴纸。
        normal=[r for r in regions if r.type.value==0]
        restricted=[r for r in regions if r.type.value==1]
        for a in normal:
            yaw=-math.radians(a.ori_z)
            for b in restricted:
                if abs(math.sin(math.radians(b.ori_z-a.ori_z)))>0.10:
                    continue
                along,side=world_to_vehicle_frame(a.pos_x,a.pos_y,yaw,b.pos_x,b.pos_y)
                gap=abs(side)-(a.width+b.width)/2
                if gap<3.6 or gap>12:
                    continue
                ylocal=math.copysign(a.width/2+gap/2,side)
                low=max(-a.length/2,along-b.length/2)-2
                high=min(a.length/2,along+b.length/2)+2
                if high-low<5:
                    continue
                # 从车道外侧进入，避开两区内已停车辆。
                ends=[(a.pos_x+d*math.cos(yaw)-ylocal*math.sin(yaw),
                       a.pos_y+d*math.sin(yaw)+ylocal*math.cos(yaw)) for d in (low,high)]
                ends.sort(key=lambda pt:math.dist(points[-1],pt))
                points.extend(ends)
    return points



def run_session(api, static, engine=None):
    from src.perception.live_sticker_observations import LiveStickerObservations, SurveyObstacle, inspection_corridor
    engine = engine or RapidOCRLazyAdapter()
    buildings = extract_vla_buildings_lexicon(static)
    regions = list(static.vla_extension.regions)
    prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = ROOT / "experiments" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"live_vla_{prefix}.csv"
    observations = folder / f"vla_{prefix}.jsonl"
    mode = "navigation" if buildings and not regions else "inspection"
    print(f"[已握手连接] VLA 类型={mode} 楼宇数={len(buildings)} 区域数={len(regions)}", flush=True)
    print("[公开VLA任务] " + static.vla_extension.model_dump_json(), flush=True)
    target = None
    current_path = []
    next_photo = 0.0
    functional_survey=any(r.type.value==2 for r in regions)
    sticker_memory={}
    sampled_at=-math.inf
    processed_sample=-math.inf
    next_report = 0.0
    parked,violations=[],{}
    future = None
    instruction = None
    best_text = 0
    active_building = None
    visual_goal = None
    door_viewpoints = []
    saved_door_view = False
    slot_center = None
    slot_entry = None
    search_points = None
    observed_slots = []
    last_slot_scan = -2.0
    stationary_since = None
    door_probes = []
    base_door = None
    steer = PurePursuitController(LateralParams(wheelbase_m=2.88))
    frames_seen = 0
    previous_xy = None
    restarts = 0
    last_sim_used = None
    last_vision_report = (None,None)
    t0 = time.monotonic()
    last_speed = 0.0
    last_update = -10.0
    patrol = None
    finished_survey = None
    submitted = False
    last_nav_output = None
    last_movement = 0.0
    movement_anchor = None
    inspector = LiveStickerObservations(regions)
    last_parking_route = -10.0
    paused_target = None
    viewing_until = None
    waiting_for_image = None
    focused_car = None
    approach_started = 0.0
    active_waypoint = None
    waypoint_best = math.inf
    waypoint_progress = 0.0
    next_inspection = 0.0
    next_corridor = 0.0
    survey_throttle=0.016
    previous_sample=0.0
    filtered_accel=0.0
    front_body = None
    rear_clear = False
    retreat = None
    reverse_ready = False
    stop_after_retreat = False
    previous_retreats = []
    recovery_wait = 0.0
    view = None
    with ThreadPoolExecutor(max_workers=1) as worker, csv_path.open("w", newline="",encoding="utf-8") as out, observations.open("w",encoding="utf-8") as vision:
        writer = csv.writer(out)
        writer.writerow(("t","scene","x","y","ori_z","speed_mps","a_30hz","target","ocr"))
        for idx,(msg, frames) in enumerate(api.main_loop()):
            frames_seen += 1
            if idx==0:
                name=msg.scene_status.sub_scene_name.lower()
                if any(label in name for label in ("文本导航","textnav")):
                    mode="navigation"
                elif any(label in name for label in ("违规","合规","illegal","zonecompliance")):
                    mode="inspection"
            elapsed = time.monotonic()-t0
            pose = msg.pose_gnss
            x,y=pose.pos_x,pose.pos_y
            used = msg.scene_status.used_time
            if previous_xy and (math.dist(previous_xy,(x,y))>8 or (last_sim_used is not None and used<last_sim_used-5)):
                restarts+=1
                print(f"[平台自动重开] 次数={restarts} 场景={msg.scene_status.sub_scene_name}",flush=True)
                print("[训练中止] 已确认官方计时或位置重置，本轮按未结算登记",flush=True)
                break
            previous_xy=(x,y)
            last_sim_used=used
            yaw = -math.radians(pose.ori_z)
            v=abs(msg.main_vehicle.speed)
            interval=max(0.02,min(0.20,elapsed-previous_sample))
            filtered_accel+=min(1.0,interval/0.25)*((v-last_speed)/interval-filtered_accel)
            previous_sample=elapsed
            accel=(v-last_speed)*30
            last_speed=v
            if idx==0:
                print(f"[相机] {[(f.id, f.frame.shape) for f in frames]} 主车=({x:.2f},{y:.2f}) 元素={msg.scene_status.sub_scene_name}", flush=True)
                from collections import Counter
                print(f"[公开道路物体] {dict(Counter(obj.type.name for obj in msg.obstacles))}",flush=True)
                print("[相机标定] " + msg.sensor.model_dump_json(), flush=True)
                for j, frame in enumerate(frames):
                    cv2.imencode(".jpg",frame.frame)[1].tofile(str(folder / f"vla_{prefix}_cam{j}.jpg"))
            if future and future.done():
                observed = future.result()
                processed_sample=sampled_at
                future = None
                if mode=="inspection" and view is not None:
                    inspector.observe(observed,*view)
                    for camera, detections in observed:
                        if detections and camera in view[2]:
                            cv2.imencode(".jpg", view[2][camera])[1].tofile(
                                str(folder / f"vla_{prefix}_observation_cam{camera}.jpg"))
                            for word,score,box in detections:
                                if score>0.8 and re.fullmatch(r"[A-Z]{1,3}-[0-9]{1,5}",word):
                                    evidence=folder/f"vla_{prefix}_sticker_{word}_cam{camera}.jpg"
                                    if not evidence.exists():
                                        cv2.imencode(".jpg",view[2][camera])[1].tofile(str(evidence))
                vision.write(json.dumps({"t":round(elapsed,2),"cameras":observed},ensure_ascii=False)+"\n")
                vision.flush()
                for camera, detections in observed:
                    if mode=="navigation" and instruction and active_building and view:
                        from src.perception.live_sticker_observations import StickerTrack
                        cam=view[0].get(camera)
                        cx,cy,eyaw=view[1]
                        for word,conf,box in detections:
                            marker=re.search(r"([A-Z]栋)?([一二三四1234])单元",word.replace(" ",""),re.I)
                            wanted=re.search(r"([一二三四1234])单元",instruction.location_text.replace(" ",""))
                            # 指令牌整句不是楼门标识。
                            if not marker or not wanted or len(word)>15 or conf<0.72 or cam is None:
                                continue
                            digits=str.maketrans("一二三四","1234")
                            if marker[2].translate(digits)!=wanted[1].translate(digits):
                                continue
                            if marker[1] and marker[1].upper() not in active_building.name.upper():
                                continue
                            if math.hypot(cx-active_building.pos_x,cy-active_building.pos_y)>45:
                                continue
                            K=cam.intrinsic_matrix
                            if len(K)<9 or K[0]<=0:
                                continue
                            bearing=eyaw-math.radians(cam.orientation.ori_z)-math.atan2((box[0]+box[2])/2-K[2],K[0])
                            camera_x=cx+cam.position.x*math.cos(eyaw)-cam.position.y*math.sin(eyaw)
                            camera_y=cy+cam.position.x*math.sin(eyaw)+cam.position.y*math.cos(eyaw)
                            byaw=-math.radians(active_building.ori_z)
                            _,camera_side=world_to_vehicle_frame(active_building.pos_x,active_building.pos_y,
                                                                byaw,camera_x,camera_y)
                            normal_component=math.sin(bearing-byaw)
                            point=None
                            if abs(normal_component)>0.35:
                                wall_side=math.copysign(active_building.width/2,camera_side)
                                depth=(wall_side-camera_side)/normal_component
                                if 0.6<depth<25:
                                    point=(camera_x+depth*math.cos(bearing),camera_y+depth*math.sin(bearing))
                            if point is None:
                                if any(math.hypot(camera_x-a,camera_y-b)<1 for a,b,_ in door_viewpoints):
                                    continue
                                door_viewpoints.append((camera_x,camera_y,bearing))
                                point=StickerTrack(rays=door_viewpoints).locate()
                                if point is None:
                                    continue
                            fwd,side=world_to_vehicle_frame(active_building.pos_x,active_building.pos_y,byaw,*point)
                            if abs(fwd)>active_building.length/2+1.5 or abs(abs(side)-active_building.width/2)>3.5:
                                continue
                            sign=1 if side>=0 else -1
                            corrected=(point[0]-3.0*sign*math.sin(byaw),point[1]+3.0*sign*math.cos(byaw))
                            if target and math.dist(target,corrected)<active_building.length/2 and math.dist((x,y),target)<13:
                                if visual_goal is None or math.dist(visual_goal,corrected)>0.8:
                                    visual_goal=corrected
                                    target=corrected
                                    if math.dist((x,y),corrected)>0.7:
                                        stationary_since=None
                                    current_path=[]
                                    print(f"[楼门标牌定位] {word} 门前目标={corrected}",flush=True)
                    words = [word for word,score,_ in detections if score>=0.55]
                    raw = "".join(words)
                    start = re.search(r"(?:请在|要求在|在|限时)?\s*\d+(?:\.\d+)?\s*(?:分钟|秒钟|秒|分)(?:(?:时间限制|时间|时限|限制)?(?:以内|之内|内))",raw)
                    if mode=="navigation" and start:
                        # 保留计时数字所在原始行的前缀，例如“最迟在”。只舍弃牌外的前置识别行。
                        offset=0
                        for word in words:
                            if offset+len(word)>start.start():
                                break
                            offset+=len(word)
                        text=raw[offset:]
                        finish=re.search(r"km[/／]h|公里[/／]小时|千米每小时",text, re.I)
                        if finish:
                            text=text[:finish.end()]
                        candidate=split_traffic_instruction(text)
                        quality = (20 if finish else 0) + min(80,len(text))
                        # 更近的一帧认出完整时间词时，直接选中那一帧的原句。
                        if candidate.time_text and text.startswith(candidate.time_text):
                            quality+=15
                        location = re.sub(r"\s+", "", candidate.location_text)
                        names = [(len(name),name) for name in buildings if re.sub(r"\s+","",name) in location]
                        if not names:
                            building_code = re.search(r"([A-Za-z0-9]+)[栋幢]",location)
                            if building_code:
                                same_code = [name for name in buildings if re.search(
                                    r"(?<![A-Za-z0-9])"+re.escape(building_code[1])+r"[栋幢]",
                                    name.replace(" ",""), re.I)]
                                if len(same_code)==1:
                                    names = [(len(same_code[0]),same_code[0])]
                        quality += 100 if names else 0
                        if quality > best_text:
                            instruction=candidate
                            best_text=quality
                            if names:
                                name=max(names)[1]
                                building=next(b for b in static.vla_extension.buildings if b.name==name)
                                active_building=building
                                target,current_path=entrance_path((x,y),building,static.vla_extension.buildings,candidate.location_text)
                                base_door=target
                                if base_door:
                                    door_yaw=-math.radians(building.ori_z)
                                    # 在门前中心附近依次核验近侧、远侧门前位置，范围受8m目标区域约束。
                                    door_probes=[(base_door[0]+s*math.cos(door_yaw),base_door[1]+s*math.sin(door_yaw)) for s in (3.0,5.5)]
                            print(f"[相机文本] {camera} {text} 目标={target}",flush=True)
            if frames and future is None and elapsed>=next_photo:
                view=({str(c.id):c for c in msg.sensor.ego_rgb_cams},(x,y,yaw),{str(f.id):f.frame for f in frames})
                read_board=(mode=="inspection" and functional_survey
                            and (elapsed<18 or int(elapsed)%9==0))
                parking_survey = mode=="inspection" and not read_board
                sampled_at=elapsed
                future=worker.submit(recognize,frames,engine,parking_survey,read_board,sticker_memory)
                next_photo=elapsed+(0.35 if parking_survey else 1.0)

            if mode=="inspection":
                if elapsed>=next_corridor:
                    next_corridor=elapsed+0.3
                    front_body=None
                    rear_clear=False
                    cams={str(c.id):c for c in msg.sensor.ego_rgb_cams}
                    for frame in frames:
                        cam=cams.get(str(frame.id))
                        if cam is None:
                            continue
                        angle=math.remainder(cam.orientation.ori_z,360)
                        if min(abs(angle),180-abs(angle))>12:
                            continue
                        visible,body=inspection_corridor(frame.frame,cam)
                        if abs(angle)>168:
                            rear_clear=visible and body is None
                        elif body:
                            front_body=(cam.position.x+body[0],cam.position.y-body[1])
                previous_retreats=[p for p in previous_retreats if math.dist((x,y),p)<12]
                stationary_block=target and elapsed-last_movement>7 and viewing_until is None
                imminent=front_body and front_body[0]<4.8
                if (retreat is None and finished_survey is None and elapsed>=recovery_wait and target
                        and elapsed<181 and rear_clear and len(previous_retreats)<2 and (stationary_block or imminent)):
                    if front_body:
                        dx,dy=front_body
                        ox=x+dx*math.cos(yaw)-dy*math.sin(yaw)
                        oy=y+dx*math.sin(yaw)+dy*math.cos(yaw)
                        if not any(math.hypot(b.pos_x-ox,b.pos_y-oy)<2.6 for b in inspector.parked_bodies):
                            inspector.parked_bodies.append(SurveyObstacle(ox,oy,observations=3))
                    reverse_ready=False
                    retreat=(x,y,elapsed)
                    previous_retreats.append((x,y))
                    print("[巡检避让] 前进受阻，后方相机通道可见，停车后短距退让",flush=True)
                if retreat is not None:
                    last_movement=elapsed
                    if not rear_clear or math.dist((x,y),retreat[:2])>=2.1 or elapsed-retreat[2]>=7:
                        retreat=None
                        stop_after_retreat=True
                        recovery_wait=elapsed+3
                        next_inspection=elapsed+9
                        if paused_target is not None:
                            target,paused_target=paused_target,None
                            viewing_until=None
                        current_path=[]
                        steer.reset()
                if patrol is None:
                    patrol = inspection_points(regions, (x,y))
                if (not functional_survey or elapsed>18) and retreat is None and paused_target is None and target and math.dist((x,y),target)>6 and elapsed>=next_inspection and elapsed<177 and finished_survey is None:
                    bodies=[b for b in inspector.parked_bodies if b.observations>=3]
                    identified=[track.locate() or (track.ground_points[-1] if track.ground_points else None)
                                for track in inspector.tracks.values()]
                    candidates=sorted((b for b in bodies if b.inspection_attempts<2 and
                                       4.5 < math.hypot(b.pos_x-x,b.pos_y-y) < 19 and
                                       not any(p and math.dist(p,(b.pos_x,b.pos_y))<3.2 for p in identified)),
                                      key=lambda b:math.hypot(b.pos_x-x,b.pos_y-y))
                    next_inspection=elapsed+1.2
                    for body in candidates[:2]:
                        bearing=math.atan2(y-body.pos_y,x-body.pos_x)
                        camera_distance=5.2 if body.inspection_attempts==0 else 4.65
                        others=[b for b in bodies if math.hypot(b.pos_x-x,b.pos_y-y)>3.8]
                        for angle in ((0.0,0.6,-0.6) if body.inspection_attempts==0 else (0.85,-0.85,0.0)):
                            look=(body.pos_x+camera_distance*math.cos(bearing+angle),
                                  body.pos_y+camera_distance*math.sin(bearing+angle))
                            if math.dist(look,(x,y))<1.5:
                                continue
                            _,approach=path_around_buildings((x,y),look,others)
                            if approach and approach[-1].s_m<18 and abs(math.remainder(
                                    approach[min(3,len(approach)-1)].yaw_rad-yaw,2*math.pi))<1.5:
                                approach_started=elapsed
                                paused_target=target
                                target,current_path=look,approach
                                focused_car=body
                                focused_car.inspection_attempts+=1
                                waiting_for_image=None
                                print(f"[近距巡检] 按可见车身选择读牌位置，路径 {approach[-1].s_m:.1f}m",flush=True)
                                break
                        if paused_target is not None:
                            break
                # 观察点在最小转弯半径以内时，车一直在动却无法抵达。用到目标的净进展判定。
                remaining=math.dist((x,y),target) if target else 0.0
                if target != active_waypoint or remaining < waypoint_best-0.8:
                    active_waypoint=target
                    waypoint_best=remaining
                    waypoint_progress=elapsed
                if finished_survey is None and elapsed>=188:
                    patrol.clear()
                    paused_target=None
                    viewing_until=None
                    current_path=[]
                    target=None
                    finished_survey=elapsed
                    print("[巡检交卷准备] 已到巡检时间预算，停车汇总观测",flush=True)
                if movement_anchor is None or math.dist((x,y),movement_anchor)>1.0:
                    movement_anchor = (x,y)
                    last_movement = elapsed
                if paused_target is not None and target and (viewing_until is not None or remaining<2.0):
                    if viewing_until is None:
                        viewing_until=elapsed+5.5
                    if waiting_for_image is None and v<0.10:
                        waiting_for_image=elapsed
                        next_photo=min(next_photo,elapsed)
                    image_ready=waiting_for_image is not None and processed_sample>=waiting_for_image
                    if elapsed>=viewing_until or image_ready:
                        print(f"[近距取图] 目标车体尝试={focused_car.inspection_attempts} 取得停稳后识字={image_ready}",flush=True)
                        target,paused_target=paused_target,None
                        current_path=[]
                        viewing_until=None
                        waiting_for_image=None
                        focused_car=None
                        next_inspection=elapsed+7.0
                elif paused_target is not None and (elapsed-last_movement>7 or elapsed-approach_started>13):
                    target,paused_target=paused_target,None
                    current_path=[]
                    viewing_until=None
                    next_inspection=elapsed+7.0
                    last_movement=elapsed
                elif paused_target is None and (target is None or remaining<max(2.2,1.1*v)
                                                 or elapsed-waypoint_progress>12):
                    if patrol:
                        target = patrol.pop(0)
                        active_waypoint=None
                        current_path = []
                        print(f"[巡检路线] 余点={len(patrol)} 目标={target}",flush=True)
                    elif finished_survey is None:
                        finished_survey = elapsed
                        target = None
                        current_path = []
                elif elapsed-last_movement>12 and not submitted:
                    print("[巡检受阻] 连续12秒未移动，车辆停车并提交本次实际观测",flush=True)
                    patrol.clear()
                    target=None
                    current_path=[]
                    finished_survey=elapsed
            if mode=="navigation" and instruction and instruction.requires_empty_slot_search:
                if slot_center is None:
                    slots=[r for r in regions if r.type.value==0]
                    slots.extend(o for o in msg.obstacles if o.type.name in ("PAPKING_SLOT","PARKING_SLOT"))
                    occupied=[o for o in msg.obstacles if o.type.name in ("CAR","TRUCK","BUS")]
                    available=[]
                    for slot in slots:
                        if slot.width<1.8 or slot.length<4 or slot.width>5 or slot.length>9:
                            continue
                        direction=-math.radians(slot.ori_z)
                        clear=True
                        for car in occupied:
                            along,side=world_to_vehicle_frame(slot.pos_x,slot.pos_y,direction,car.pos_x,car.pos_y)
                            if abs(along)<(slot.length+car.length)/2 and abs(side)<(slot.width+car.width)/2:
                                clear=False
                                break
                        if clear:
                            available.append(slot)
                    if available:
                        slot=min(available,key=lambda r:math.hypot(r.pos_x-x,r.pos_y-y))
                        direction=-math.radians(slot.ori_z)
                        center=(slot.pos_x,slot.pos_y)
                        reach=slot.length/2+4.0
                        openings=[(center[0]+sign*reach*math.cos(direction),center[1]+sign*reach*math.sin(direction)) for sign in (-1,1)]
                        for entry in sorted(openings,key=lambda pt:math.dist((x,y),pt)):
                            entry,path=path_around_buildings((x,y),entry,static.vla_extension.buildings)
                            if path:
                                slot_center,slot_entry=center,entry
                                current_path,target=path,entry
                                print(f"[空车位观测] 可用车位={len(available)} 入口={entry} 车位中心={center}",flush=True)
                                break
                    if slot_center is None and elapsed-last_slot_scan>=0.6:
                        from src.perception.live_empty_slot import visible_empty_slots
                        cams={str(c.id):c for c in msg.sensor.ego_rgb_cams}
                        last_slot_scan=elapsed
                        latest=[candidate for frame in frames if str(frame.id) in cams
                                for candidate in visible_empty_slots(frame.frame,cams[str(frame.id)],(x,y,yaw))]
                        for center,direction,length in sorted(latest,key=lambda c:math.dist((x,y),c[0])):
                            if not any(math.dist(center,previous)<1.1 for previous in observed_slots):
                                continue
                            reach=length/2+3
                            openings=[(center[0]+n*reach*math.cos(direction),center[1]+n*reach*math.sin(direction)) for n in (-1,1)]
                            for entry in sorted(openings,key=lambda pt:math.dist((x,y),pt)):
                                entry,path=path_around_buildings((x,y),entry,static.vla_extension.buildings)
                                if path:
                                    slot_center,slot_entry=center,entry
                                    target,current_path=entry,path
                                    print(f"[视觉空车位] 两帧地面白线确认，车位中心={center}",flush=True)
                                    break
                            if slot_center:
                                break
                        observed_slots=[c[0] for c in latest]
                    if slot_center is None and (target is None or math.dist((x,y),target)<3):
                        if search_points is None:
                            search_points=[]
                            for block in static.vla_extension.buildings:
                                direction=-math.radians(block.ori_z)
                                for side in (-1,1):
                                    gap=side*(block.width/2+8)
                                    search_points.append((block.pos_x-gap*math.sin(direction),block.pos_y+gap*math.cos(direction)))
                            search_points.sort(key=lambda pt:math.dist((x,y),pt))
                        while search_points:
                            survey=search_points.pop(0)
                            if math.dist((x,y),survey)<3:
                                continue
                            target,current_path=path_around_buildings((x,y),survey,static.vla_extension.buildings)
                            if current_path:
                                print(f"[空车位巡查] 前往楼间通道观察车位线 {target}",flush=True)
                                break
                elif slot_entry is not None and math.dist((x,y),slot_entry)<1.8:
                    slot_entry=None
                    target=slot_center
                    current_path=resample_polyline([(x,y),slot_center])
            if mode=="navigation" and target is None and elapsed>22:
                print("[训练中止] 22秒内未取得可执行导航目标，本次留存相机文本",flush=True)
                break
            inspect_parking = mode=="inspection" and bool(inspector.parked_bodies)
            if target and inspect_parking and (not current_path or elapsed-last_parking_route>1.3):
                last_parking_route=elapsed
                # 把视觉观测到的车体当作不可穿越的物体。保持当前行驶走廊，
                # 只在已有线路确实接近车辆时重新规划，避免频繁换向。
                bodies=[body for body in inspector.parked_bodies if body.observations>=2
                        and (abs(x-body.pos_x)>body.length/2+2.15 or abs(y-body.pos_y)>body.width/2+2.15)]
                ahead=[p for p in current_path if math.hypot(p.x-x,p.y-y)<15]
                at_risk=any(math.hypot(p.x-b.pos_x,p.y-b.pos_y)<3.0 for p in ahead for b in bodies)
                if not current_path or at_risk:
                    _,safe_path=path_around_buildings((x,y),target,bodies)
                    if safe_path:
                        current_path=safe_path
                    elif paused_target is not None:
                        target,paused_target=paused_target,None
                        viewing_until=None
                        next_inspection=elapsed+6
                        current_path=[]
                    elif patrol:
                        target=patrol.pop(0)
                        current_path=[]
                    else:
                        current_path=[]
                        target=None
                        finished_survey=elapsed
            elif target and not current_path:
                current_path=resample_polyline([(x,y),target])
            dist=math.dist((x,y),target) if target else 0.0
            cmd=VehicleControlCmd(brake=0.35,gear=GearMode.PARKING)
            surveying_slots=bool(instruction and instruction.requires_empty_slot_search and slot_center is None)
            if mode=="navigation" and target and not surveying_slots and slot_entry is None and dist<1.7 and v<0.06:
                if stationary_since is None:
                    stationary_since=elapsed
                    print(f"[门前驻车] 实际位置=({x:.2f},{y:.2f}) 目标误差={dist:.2f}m",flush=True)
                    if not saved_door_view:
                        for frame in frames:
                            cv2.imencode(".jpg",frame.frame)[1].tofile(str(folder/f"vla_{prefix}_park_cam{frame.id}.jpg"))
                        saved_door_view=True
                if door_probes and elapsed-stationary_since>=6.0 and visual_goal is None:
                    target=door_probes.pop(0)
                    current_path=resample_polyline([(x,y),target])
                    dist=math.dist((x,y),target)
                    stationary_since=None
                    print(f"[门前停靠复核] 当前目标={target}",flush=True)
            elif v>0.08:
                stationary_since=None
            stop_radius=0.4 if mode=="navigation" else 1.7
            if current_path and target and dist>stop_radius and stationary_since is None:
                steering,_=steer.compute_steering_cmd(x,y,yaw,v,current_path,dt_s=1/30)
                speed_goal=min(4.4,math.sqrt(max(0,2*(dist-0.25 if mode=="navigation" else dist-1.3))))
                drive = (0.0084 if v<2.15 else 0.014) if v<speed_goal and accel<0.35 else 0.0
                cmd=VehicleControlCmd(gear=GearMode.DRIVE,throttle=drive,steering=steering,
                                      brake=0.033 if v>speed_goal+0.15 else 0.0)
            elif v>0.06:
                cmd=VehicleControlCmd(brake=0.035,gear=GearMode.DRIVE)
            if mode=="inspection" and target and current_path and cmd.gear==GearMode.DRIVE and dist>4.0 and retreat is None:
                bend_limit=math.sqrt(1.65*2.88/max(0.03,abs(math.tan(math.radians(32)*cmd.steering))))
                limit=min(speed_goal,2.4 if functional_survey and elapsed<18 else 3.8,bend_limit)
                desired=max(-1.2,min(1.35,0.8*(limit-v)))
                survey_throttle=max(0.008,min(0.090,survey_throttle+0.015*interval*(desired-filtered_accel)))
                if v<limit-0.08 and filtered_accel<1.8:
                    cmd.throttle=survey_throttle
                    cmd.brake=0.0
                else:
                    cmd.throttle=0.0
                    cmd.brake=0.028 if v>limit+0.18 else 0.0
            else:
                survey_throttle=min(survey_throttle,0.017)
            if retreat is not None:
                # 先停稳再挂倒档，退让距离按当前实测位移收束。
                if v<0.07:
                    reverse_ready=True
                if not reverse_ready or elapsed-retreat[2]<0.4:
                    cmd=VehicleControlCmd(gear=GearMode.DRIVE,brake=0.045)
                else:
                    cmd=VehicleControlCmd(gear=GearMode.REVERSE,throttle=0.012 if v<0.8 else 0.0,
                                          brake=0.025 if v>1.0 else 0.0)
            elif stop_after_retreat:
                cmd=VehicleControlCmd(gear=GearMode.REVERSE,brake=0.045)
                stop_after_retreat=v>0.06
            elif viewing_until is not None:
                if v>0.06:
                    cmd=VehicleControlCmd(gear=GearMode.DRIVE,brake=0.035)
                else:
                    cmd=VehicleControlCmd(gear=GearMode.PARKING,brake=0.35)
            fresh_report=mode=="inspection" and (idx==0 or elapsed>=next_report)
            if fresh_report:
                parked,violations=inspector.reports()
                next_report=elapsed+0.75
            if fresh_report:
                report_key=(tuple(parked),tuple((key,tuple(values)) for key,values in sorted(violations.items())))
                if report_key!=last_vision_report:
                    print(f"[巡检观测] 停车编号={parked} 分区编号={violations}",flush=True)
                    last_vision_report=report_key
            has_functions=functional_survey
            output = None
            if mode == "navigation" and instruction:
                nav_status=(instruction.ocr_text, stationary_since is not None)
                if nav_status != last_nav_output:
                    output = build_vla_extension_output(nav_instruction=instruction)
                    last_nav_output=nav_status
                    print(f"[导航文本上报] 字数={len(instruction.ocr_text)} 已到达停稳={nav_status[1]}",flush=True)
            if mode == "inspection" and not submitted and finished_survey is not None and elapsed-finished_survey >= 2:
                parked,violations=inspector.reports()
                if has_functions:
                    output = build_vla_extension_output(function_zone_violations=violations)
                else:
                    output = build_vla_extension_output(parking_violating_ids=parked)
                submitted = True
                for tag,track in inspector.tracks.items():
                    print(f"[车号依据] 编号={tag} 视线={len(track.rays)} 交点={track.locate()} 地点={track.ground_points[-4:]} 黄网={track.hatched_ground} 颜色={track.colors[-6:]} 类别={track.categories[-6:]}",flush=True)
                print(f"[巡检交卷] 车号观测={len(inspector.tracks)} 停车编号={parked} 分区编号={violations}",flush=True)
            api.set_vehicle_control(to_metacar_vehicle_control(cmd),output)
            writer.writerow((round(elapsed,3),msg.scene_status.sub_scene_name,x,y,pose.ori_z,v,accel,target,instruction.ocr_text if instruction else ""))
            if elapsed-last_update>=8:
                print(f"[运行监看] t={elapsed:.1f}s 图像={len(frames)} 速度={v:.2f} 目标距离={dist:.2f}m 已识别规则={len(inspector.rules)}",flush=True)
                last_update=elapsed
                out.flush()
    print(f"[Team_A 实测审计] VLA 帧数={frames_seen} 耗时={time.monotonic()-t0:.2f}s 黑匣子日志: {csv_path}",flush=True)


if __name__=="__main__":
    from scripts.run_urban_live import run_once
    run_once()
