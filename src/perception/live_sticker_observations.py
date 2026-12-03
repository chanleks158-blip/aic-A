"""依据相机中的编号和不同视点的方位角估计贴纸位置。"""
from collections import defaultdict
from dataclasses import dataclass, field
import math
import re

import numpy as np

from src.driving.geometry import vehicle_obb_corners, point_in_convex_polygon
from src.multimodal.violation_engine import (ObservedParkedVehicle, evaluate_parking_zone_violation,
                                            is_vehicle_violating_zone_rule, parse_functional_zone_rule)


@dataclass
class StickerTrack:
    rays: list = field(default_factory=list)
    colors: list = field(default_factory=list)
    hatched_ground: list = field(default_factory=list)
    categories: list = field(default_factory=list)
    ground_points: list = field(default_factory=list)

    def locate(self):
        if len(self.rays)<3 or max(math.dist(self.rays[0][:2],r[:2]) for r in self.rays)<1.5:
            return None
        # 各视线法向量构成超定线性方程，排除小视差和交点落在相机后方的解。
        xy=np.array([r[:2] for r in self.rays])
        headings=np.array([r[2] for r in self.rays])
        n=np.column_stack((-np.sin(headings),np.cos(headings)))
        solution,_,_,sv=np.linalg.lstsq(n, np.sum(n*xy,axis=1),rcond=None)
        if sv[-1]<0.08*sv[0]:
            return None
        delta=solution-xy
        fwd=np.column_stack((np.cos(headings),np.sin(headings)))
        if np.median(np.sum(delta*fwd,axis=1))<=0 or np.median(abs(np.sum(delta*n,axis=1)))>0.8:
            return None
        return tuple(solution)


def read_sticker_features(image, bbox):
    import cv2
    x0,y0,x1,y1=map(int,bbox)
    h,w=image.shape[:2]
    span=max(1,x1-x0)
    cx=(x1+x0)//2
    # 车门外侧与前盖提供漆面颜色，避开挡风玻璃。
    crop=image[max(0,int(y1+0.72*span)):min(h,int(y1+1.46*span)+1),
               max(0,cx-2*span):min(w,cx+2*span+1)]
    if crop.size==0:
        return "未知"
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(hsv)
    selected=(sat>95)&(val>42)
    if not np.any(selected):
        return "未知"
    red=np.mean(selected & ((hue<12)|(hue>145)))
    blue=np.mean(selected & (hue>92)&(hue<131))
    green=np.mean(selected & (hue>39)&(hue<88))
    yellow=np.mean(selected & (hue>=15)&(hue<=36))
    # 着色车窗和场地蓝色会同时出现；若检出连续的暖色车漆，使用其物体面积。
    colors={"红色":red, "绿色":green, "黄色":yellow}
    painted=max(colors,key=colors.get)
    if colors[painted]>0.12:
        return painted
    return "蓝色" if blue>0.22 else "未知"


def estimate_car_ground(image, box, cam, cx, cy, yaw):
    """在车顶编号下方找与标牌相连的车身外观，再用轮胎接地点反投影。"""
    import cv2
    x0,y0,x1,y1=map(int,box)
    h,w=image.shape[:2]
    bw=x1-x0
    if bw<9 or y1-y0<3 or len(cam.intrinsic_matrix)<9:
        return None
    mid=(x0+x1)//2
    xlo=max(0,mid-3*bw)
    top=max(0,y1)
    frame=image[top:min(h,y1+3*bw),xlo:min(w,mid+3*bw)]
    if frame.size<75:
        return None
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    # 车身比蓝色地面饱和且暗。红/蓝/绿车体均使用相同的连通区域判断。
    sat=hsv[:,:,1]
    val=hsv[:,:,2]
    mask=((sat>105)&(val>30)&(val<210)).astype(np.uint8)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    choices=[]
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        xx,yy,ww,hh=cv2.boundingRect(contour)
        if not (0.75*bw<=ww<=5.8*bw and 0.3*bw<=hh<=2*bw):
            continue
        if not xx-bw/3<=mid-xlo<=xx+ww+bw/3 or yy>bw*0.65:
            continue
        choices.append((cv2.contourArea(contour),xx,yy,ww,hh))
    if not choices:
        # 蓝色功能区与蓝色车漆会连成一片。从同一图像行的路面估计背景，定位车轮下缘。
        lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB).astype(np.float32)
        lo,hi=max(0,mid-2*bw),min(w,mid+2*bw)
        references=list(range(max(0,mid-7*bw),max(0,mid-3*bw),3))
        references+=list(range(min(w,mid+3*bw),min(w,mid+7*bw),3))
        if len(references)<5 or hi-lo<bw:
            return None
        rows=np.arange(max(top+2,h//2+2),min(h-2,int(top+3*bw)))
        if len(rows)<4:
            return None
        reference=np.median(lab[rows[:,None],references],axis=1)
        difference=np.linalg.norm(lab[rows,lo:hi]-reference[:,None,:],axis=2)
        visible=np.mean(difference>39,axis=1)>0.55
        if not np.any(visible) or visible[-1]:
            return None
        last=rows[np.flatnonzero(visible)[-1]]
        xx,yy,ww,hh=mid-xlo-bw,0,2*bw,max(1,(last-top)/1.12)
    else:
        _,xx,yy,ww,hh=max(choices)
    k=cam.intrinsic_matrix
    u=xlo+xx+ww/2
    row=top+yy+hh+max(1,0.12*hh)
    horizon=k[5]*h/cam.image_height
    if row<=horizon+5:
        return None
    depth=cam.position.z*(k[4]*h/cam.image_height)/(row-horizon)
    right=depth*(u-k[2]*w/cam.image_width)/(k[0]*w/cam.image_width)
    if not 1<depth<28:
        return None
    return (cx+depth*math.cos(yaw)+right*math.sin(yaw),
            cy+depth*math.sin(yaw)-right*math.cos(yaw))


def visible_open_cabin(image, box):
    """检查车顶牌下方横向顶棚和开敞车厢的支柱。"""
    import cv2
    x0,y0,x1,y1=map(int,box)
    span=x1-x0
    if span<8:
        return False
    mid=(x0+x1)//2
    h,w=image.shape[:2]
    lo,hi=max(0,mid-4*span),min(w,mid+4*span)
    top=max(0,y1-2)
    frame=image[top:min(h,int(y1+2.9*span)),lo:hi]
    if frame.shape[0]<span or frame.shape[1]<2*span:
        return False
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    roof=cv2.inRange(hsv,(12,50,85),(48,255,255))
    canopy=np.max(np.sum(roof[:max(2,span//2)]>0,axis=1))/span
    if canopy<2.2:
        return False
    cabin=hsv[max(2,span//2):min(len(hsv),2*span),:,:]
    if cabin.size==0:
        return False
    bright=np.mean(cabin[:,:,2]>126,axis=0)
    dark=np.mean(cabin[:,:,2]<91,axis=0)
    center=mid-lo
    for a in np.flatnonzero((bright>0.5) & (np.abs(np.arange(len(bright))-center)<2.2*span)):
        left=dark[max(0,a-2*span):a]
        right=dark[a+1:min(len(dark),a+2*span)]
        if len(left) and len(right) and left.max()>0.65 and right.max()>0.65:
            return True
    return False


def visible_sedan(image, box, paint):
    """核验连续的有色车身和较暗的挡风玻璃，保留证据不足的未知类别。"""
    import cv2
    x0,y0,x1,y1=map(int,box)
    span=x1-x0
    if span<10 or paint not in ("红色","蓝色"):
        return False
    cx=(x0+x1)//2
    h,w=image.shape[:2]
    upper=image[y1:min(h,int(y1+0.65*span)),max(0,cx-span):min(w,cx+span)]
    body=image[min(h,int(y1+0.7*span)):min(h,int(y1+1.45*span)),
               max(0,cx-int(1.5*span)):min(w,cx+int(1.5*span))]
    if upper.size<50 or body.size<50:
        return False
    glass=cv2.cvtColor(upper,cv2.COLOR_BGR2HSV)
    lower=cv2.cvtColor(body,cv2.COLOR_BGR2HSV)
    hue,sat,val=cv2.split(lower)
    painted=((hue<12)|(hue>145)) if paint=="红色" else ((hue>92)&(hue<131))
    return np.mean(glass[:,:,2]<145)>0.30 and np.mean(painted&(sat>100)&(val>45))>0.23


def ground_hatching(image, box):
    """从车身两侧及下方读取禁停区黄线，排除车顶标牌和天空。"""
    import cv2
    x0, y0, x1, y1 = map(int, box)
    scale = max(1, x1-x0)
    if scale < 10:
        return None
    height, width = image.shape[:2]
    cx = (x0+x1)//2
    ytop = max(height//2, int(y1+0.65*scale))
    yend = min(height, int(y1+1.8*scale))
    region = image[ytop:yend, max(0,cx-scale*2):min(width,cx+scale*2)]
    if region.size < 150:
        return None
    hsv=cv2.cvtColor(region,cv2.COLOR_BGR2HSV)
    marking=cv2.inRange(hsv,(14,70,110),(40,255,255))
    dark=(hsv[:,:,2]<110)
    fraction=np.mean(marking>0)
    if fraction>0.09 and np.mean(dark)>0.07:
        return True
    return False if fraction<0.025 else None


class LiveStickerObservations:
    def __init__(self, regions):
        self.regions=regions
        self.tracks=defaultdict(StickerTrack)
        self.rules={}
        self.rule_regions={}
        self.rule_quality={}
        self.rule_views=defaultdict(set)
        self.polygons={r.id:vehicle_obb_corners(r.pos_x,r.pos_y,-math.radians(r.ori_z),r.length,r.width)
                       for r in regions}

    def observe(self, readings, cameras, pose, frames):
        for cam_id, lines in readings:
            cam=cameras.get(cam_id)
            if cam is None:
                continue
            image=frames[cam_id]
            h,w=image.shape[:2]
            x,y,yaw=pose
            local_yaw=-math.radians(cam.orientation.ori_z)
            camera_yaw=yaw+local_yaw
            px=cam.position.x
            py=cam.position.y
            # 相机外参为安装位姿。部分训练版本提供世界系外参。
            if math.hypot(px,py)<8:
                cx=x+px*math.cos(yaw)-py*math.sin(yaw)
                cy=y+px*math.sin(yaw)+py*math.cos(yaw)
            else:
                cx,cy=px,py
                camera_yaw=local_yaw
            K=cam.intrinsic_matrix
            fx=float(K[0])*w/max(1,cam.image_width) if len(K)>=9 else w/(2*math.tan(math.radians(cam.fov/2)))
            u0=float(K[2])*w/max(1,cam.image_width) if len(K)>=9 else w/2
            functions=[r for r in self.regions if r.type.value==2]
            if functions:
                reg=min(functions,key=lambda r:math.hypot(cx-r.pos_x,cy-r.pos_y))
                for word,confidence,_ in lines:
                    marker=re.match(r"\s*([A-Za-z][O0-9]{1,4})[ .:：、-]*(.*)",word)
                    if not marker or confidence < 0.65:
                        continue
                    code=marker[1][0].upper()+marker[1][1:].replace("O","0")
                    phrase=marker[2]
                    try:
                        rule=parse_functional_zone_rule(code,phrase)
                    except ValueError:
                        continue
                    self.rule_views[code].add((round(cx,1),round(cy,1),cam_id))
                    if len(self.rule_views[code])<2 and confidence<0.86:
                        continue
                    quality=confidence + int(any(w in phrase for w in ("禁止","不允许","仅允许","不得","仅限")))
                    if quality>self.rule_quality.get(code,0):
                        self.rules[code]=rule
                        self.rule_regions[code]=reg.id
                        self.rule_quality[code]=quality
            for word,score,box in lines:
                value=word.replace(" ","").upper()
                match=re.fullmatch(r"(?:车辆编号|车号|编号|ID)[:：]?([A-Z0-9][A-Z0-9-]{1,11})",value)
                tag=match[1] if match else value
                if score<0.72 or not re.fullmatch(r"[A-Z]{1,3}-[0-9]{1,5}",tag):
                    continue
                track=self.tracks[tag]
                bearing=camera_yaw-math.atan2((box[0]+box[2])/2-u0,max(fx,1))
                if any(math.hypot(cx-a,cy-b)<0.55 and abs(math.sin(theta-bearing))<0.02 for a,b,theta in track.rays):
                    continue
                track.rays.append((cx,cy,bearing))
                approximation=estimate_car_ground(image,box,cam,cx,cy,camera_yaw)
                if approximation is not None:
                    track.ground_points.append(approximation)
                paint=read_sticker_features(image,box)
                track.colors.append(paint)
                if visible_open_cabin(image,box):
                    track.categories.append("三轮车")
                elif visible_sedan(image,box,paint):
                    track.categories.append("轿车")
                hatch=ground_hatching(image,box)
                if hatch is not None:
                    track.hatched_ground.append(hatch)
                for other,conf,near in lines:
                    if conf>0.7 and abs(near[1]-box[1])<3*(box[3]-box[1]) and other in ("三轮车","卡车","小汽车","摩托车","自行车","公交车"):
                        track.categories.append(other)

    def reports(self):
        parked=[]
        violations={key:[] for key in self.rules}
        normal=[self.polygons[r.id] for r in self.regions if r.type.value==0]
        restricted=[self.polygons[r.id] for r in self.regions if r.type.value==1]
        for tag,track in self.tracks.items():
            point=track.locate()
            if point is None and track.ground_points:
                cloud=np.array(track.ground_points)
                median=np.median(cloud,axis=0)
                if np.median(np.linalg.norm(cloud-median,axis=1))<2:
                    point=tuple(median)
            if not self.regions:
                continue
            direct_restricted = (restricted and sum(track.hatched_ground)>=2
                                 and sum(track.hatched_ground)>len(track.hatched_ground)*0.65)
            if direct_restricted:
                parked.append(tag)
            if point is None:
                continue
            region=min(self.regions,key=lambda r:math.hypot(r.pos_x-point[0],r.pos_y-point[1]))
            color=max(set(track.colors),key=track.colors.count) if track.colors else "未知"
            category=max(set(track.categories),key=track.categories.count) if track.categories else "未知"
            car=ObservedParkedVehicle(tag,*point,-math.radians(region.ori_z),4.6,1.85,sticker_color=color,vehicle_category=category)
            if (normal or restricted) and not direct_restricted and evaluate_parking_zone_violation(car,normal,restricted).is_violation:
                parked.append(tag)
            for key,rule in self.rules.items():
                if point_in_convex_polygon(*point,self.polygons[self.rule_regions[key]]) and is_vehicle_violating_zone_rule(car,rule):
                    violations[key].append(tag)
        return sorted(parked),violations
