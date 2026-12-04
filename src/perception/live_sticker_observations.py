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


@dataclass
class SurveyObstacle:
    pos_x: float
    pos_y: float
    ori_z: float = 0.0
    length: float = 4.0
    width: float = 3.0
    observations: int = 1
    inspection_attempts: int = 0


def visible_car_centers(image, camera, camera_pose):
    """在水平相机地平线下提取有色车体，从车轮下缘估算车身位置。"""
    import cv2
    h,w=image.shape[:2]
    k=camera.intrinsic_matrix
    if len(k)<9 or abs(camera.orientation.ori_y)>3 or abs(camera.orientation.ori_x)>3:
        return []
    fx,fy=k[0]*w/camera.image_width,k[4]*h/camera.image_height
    u0,v0=k[2]*w/camera.image_width,k[5]*h/camera.image_height
    hue,sat,val=cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
    # 蓝色功能区路面占满同一行；车漆要求与该行背景有色差，避免追逐地面纹理。
    background=np.median(image[:,::8,:],axis=1)
    contrast=np.max(np.abs(image.astype(np.int16)-background[:,None,:]),axis=2)
    vivid=(sat>95)&(val>25)&(contrast>43)&((sat>150)|(val<175))
    cx,cy,yaw=camera_pose
    centers=[]
    for paint in ((hue<12)|(hue>155),(hue>=83)&(hue<=142),(hue>=39)&(hue<=82)):
        mask=np.uint8(vivid & paint)*255
        mask[:int(v0)+3]=0
        mask[int(h*0.86):]=0
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,bw,bh=cv2.boundingRect(contour)
            if not (10<=bw<=0.62*w and bh>=4 and 0.8*bh<=bw<=8*bh and y+bh<h*0.85):
                continue
            depth=camera.position.z*fy/(y+bh+max(1,bh*0.12)-v0)
            if not 2.5<=depth<=22 or not 0.85<=bw*depth/fx<=6:
                continue
            right=(x+bw/2-u0)*depth/fx
            depth+=0.8
            centers.append((cx+depth*math.cos(yaw)+right*math.sin(yaw),
                            cy+depth*math.sin(yaw)-right*math.cos(yaw)))
    return centers


def inspection_corridor(image, cam):
    """由相机地平线与轮缘估计近处通道的车身。返回可见性及最近车体相对位置。"""
    import cv2
    h,w=image.shape[:2]
    k=cam.intrinsic_matrix
    if len(k)<9 or min(h,w)<64 or cam.position.z<=0:
        return False,None
    fx,fy=k[0]*w/cam.image_width,k[4]*h/cam.image_height
    u0,v0=k[2]*w/cam.image_width,k[5]*h/cam.image_height
    bottom=min(int(h*0.82),h)
    top=max(0,int(v0+cam.position.z*fy/5))
    if bottom<=top+4:
        return False,None
    crop=image[top:bottom:2,::2]
    hue,sat,val=cv2.split(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV))
    if np.mean(val)<35 or np.mean(val)>250 or np.std(crop)<4:
        return False,None
    bg=np.median(crop[:,::5],axis=1)
    contrast=np.max(abs(crop.astype(float)-bg[:,None,:]),axis=2)
    body=((hue<12)|(hue>146)|((hue>38)&(hue<137)))&(sat>100)&(val>22)
    body&=((sat>162)&(val<185))|((contrast>55)&(val<170))
    yy,xx=np.indices(val.shape)
    distance=cam.position.z*fy/(top+2*yy-v0)
    right=distance*(2*xx-u0)/fx
    occupied=(body & (abs(right)<1.15)).astype(np.uint8)
    points=np.where(occupied)
    if len(points[0])<28 or np.count_nonzero(occupied.sum(axis=1)>=4)<4:
        return True,None
    near=float(np.quantile(distance[points],0.12))
    return True,(near+0.65,float(np.median(right[points])))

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
    # 分别看两侧的车轮附近。只在黄漆和暗色路面纹理同时出现时确认黄网。
    votes=[]
    for side in (-1,1):
        lo,hi=sorted((round(cx+side*1.2*scale),round(cx+side*2.8*scale)))
        region=image[ytop:yend,max(0,lo):min(width,max(0,hi))]
        if region.size<150:
            continue
        hsv=cv2.cvtColor(region,cv2.COLOR_BGR2HSV)
        yellow=np.mean(cv2.inRange(hsv,(14,65,100),(40,255,255))>0)
        asphalt=np.mean((hsv[:,:,2]<125)&(hsv[:,:,1]<100))
        votes.append((yellow,asphalt))
    if votes and scale>=16 and any(y>0.17 and a>0.1 for y,a in votes):
        return True
    if votes and all(y<0.025 for y,_ in votes):
        return False
    return None


def visible_dividers(image, cam, camera_pose, region):
    """把摄像头中的地面颜色投到正常停车区，测量相邻车位白色隔线。"""
    import cv2
    if not 4.0 < region.width < 9.0 or region.length < 1.5 * region.width:
        return []
    k = cam.intrinsic_matrix
    if len(k) < 9 or max(abs(cam.orientation.ori_y), abs(cam.orientation.ori_x)) > 3:
        return []
    # 列沿长边、行沿短边。只检测确实位于相机前方且可分辨的地面。
    resolution = 0.08
    cols = np.arange(-region.length / 2, region.length / 2, resolution)
    rows = np.arange(-region.width / 2 + 0.25, region.width / 2 - 0.25, resolution)
    u, v = np.meshgrid(cols, rows)
    angle = -math.radians(region.ori_z)
    cx, cy, heading = camera_pose
    dx = region.pos_x + u * math.cos(angle) - v * math.sin(angle) - cx
    dy = region.pos_y + u * math.sin(angle) + v * math.cos(angle) - cy
    forward = dx * math.cos(heading) + dy * math.sin(heading)
    right = dx * math.sin(heading) - dy * math.cos(heading)
    depth = np.maximum(forward, 0.1)
    h, w = image.shape[:2]
    px = (k[2] + k[0] * right / depth) * w / cam.image_width
    py = (k[5] + k[4] * cam.position.z / depth) * h / cam.image_height
    valid = (forward > 1.0) & (forward < 24) & (px >= 1) & (px < w-1) & (py >= 1) & (py < h-1)
    bird = cv2.remap(image, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(bird, cv2.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2].astype(np.int16)
    # 一窄条白漆两侧都应比线本身暗，避免把车顶或阳光下的整块地面识别成隔线。
    shoulders = np.maximum(np.roll(brightness, 4, axis=1), np.roll(brightness, -4, axis=1))
    paint = valid & (hsv[:, :, 1] < 65) & (brightness > 155) & (brightness - shoulders > 22)
    paint[:, :4] = paint[:, -4:] = False
    peaks = np.flatnonzero(paint.sum(axis=0) * resolution > 1.0)
    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > 2) + 1)
    return [float(np.mean(cols[group])) for group in groups if 0 < len(group) <= 6]


class LiveStickerObservations:
    def __init__(self, regions):
        self.regions=regions
        self.tracks=defaultdict(StickerTrack)
        self.rules={}
        self.rule_regions={}
        self.rule_quality={}
        self.rule_views=defaultdict(set)
        self.board_codes=defaultdict(set)
        self.board_fragments={}
        self.fragment_views=defaultdict(set)
        self.dividers = defaultdict(list)
        self.parked_bodies = []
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
            parking_regions=[r for r in self.regions if r.type.value in (0,1,2)]
            if parking_regions:
                for ox,oy in visible_car_centers(image,cam,(cx,cy,camera_yaw)):
                    if not any(point_in_convex_polygon(ox,oy,self.polygons[r.id]) for r in parking_regions):
                        continue
                    near=min(self.parked_bodies,key=lambda b:math.hypot(b.pos_x-ox,b.pos_y-oy),default=None)
                    if near is None or math.hypot(near.pos_x-ox,near.pos_y-oy)>2.6:
                        self.parked_bodies.append(SurveyObstacle(ox,oy))
                    else:
                        near.observations+=1
                        weight=1/min(near.observations,8)
                        near.pos_x+=weight*(ox-near.pos_x)
                        near.pos_y+=weight*(oy-near.pos_y)
            for region in self.regions:
                if region.type.value != 0:
                    continue
                marks = self.dividers[region.id]
                for offset in visible_dividers(image, cam, (cx, cy, camera_yaw), region):
                    match = next((mark for mark in marks if abs(mark[0]-offset) < 0.32), None)
                    if match is None:
                        marks.append([offset, [(cx, cy)]])
                    elif all(math.dist((cx, cy), p) > 0.8 for p in match[1]) and len(match[1]) < 8:
                        match[0] += (offset-match[0]) / (len(match[1])+1)
                        match[1].append((cx, cy))
            fx=float(K[0])*w/max(1,cam.image_width) if len(K)>=9 else w/(2*math.tan(math.radians(cam.fov/2)))
            u0=float(K[2])*w/max(1,cam.image_width) if len(K)>=9 else w/2
            functions=[r for r in self.regions if r.type.value==2]
            if functions:
                reg=min(functions,key=lambda r:math.hypot(cx-r.pos_x,cy-r.pos_y))
                viewpoint=(round(cx,1),round(cy,1),cam_id)
                for word,confidence,_ in lines:
                    if confidence<0.65:
                        continue
                    marker=re.match(r"\s*([A-Za-z][O0-9]{1,4})[ .:：、-]*(.*)",word)
                    if marker:
                        code=marker[1][0].upper()+marker[1][1:].replace("O","0")
                        suffix=code[1:]
                        self.board_codes[reg.id,suffix].add(code)
                        phrase=marker[2]
                    else:
                        digits=re.match(r"\s*(?:[0-9])?([0-9]{2})[ .:：、-]*(.+)",word)
                        if not digits:
                            continue
                        suffix,phrase=digits.groups()
                        code=None
                    key=(reg.id,suffix,code)
                    try:
                        parse_functional_zone_rule(suffix,phrase)
                    except ValueError:
                        continue
                    quality=confidence+int(any(w in phrase for w in ("禁止","不允许","仅允许","不得","仅限")))
                    self.fragment_views[key,phrase].add(viewpoint)
                    old=self.board_fragments.get(key)
                    if old is None or quality>old[0]:
                        self.board_fragments[key]=(quality,phrase,confidence)
                # 同一块牌的正文和编号可在不同帧读全；只使用本区同一数字后缀的真实编号。
                for (area,suffix,observed_code),(quality,phrase,confidence) in self.board_fragments.items():
                    codes={observed_code} if observed_code else self.board_codes[area,suffix]
                    if area!=reg.id or len(codes)!=1:
                        continue
                    code=next(iter(codes))
                    self.rule_views[code].update(self.fragment_views[(area,suffix,observed_code),phrase])
                    if len(self.rule_views[code])<2 and confidence<0.86:
                        continue
                    if quality>self.rule_quality.get(code,0):
                        self.rules[code]=parse_functional_zone_rule(code,phrase)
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
        # 同一块牌、同一条款后缀且语义相同的易混读数，优先采用多视点支持的编号。
        codes={}
        for key,rule in self.rules.items():
            identity=(self.rule_regions[key],key[1:],rule.polarity,rule.feature_type,
                      rule.target_values,rule.required_categories)
            old=codes.get(identity)
            if old is None or (len(self.rule_views[key]),self.rule_quality[key]) > (
                    len(self.rule_views[old]),self.rule_quality[old]):
                codes[identity]=key
        violations={key:[] for key in codes.values()}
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
            direct_restricted = (restricted and any(track.hatched_ground)
                                 and sum(track.hatched_ground)>len(track.hatched_ground)*0.65)
            if direct_restricted:
                parked.append(tag)
            if point is None:
                continue
            region=min(self.regions,key=lambda r:math.hypot(r.pos_x-point[0],r.pos_y-point[1]))
            color=max(set(track.colors),key=track.colors.count) if track.colors else "未知"
            category=max(set(track.categories),key=track.categories.count) if track.categories else "未知"
            car=ObservedParkedVehicle(tag,*point,-math.radians(region.ori_z),4.6,1.85,sticker_color=color,vehicle_category=category)
            if (normal or restricted) and not direct_restricted:
                confirmed_area = track.locate() is not None or len(track.ground_points) >= 3
                if confirmed_area:
                    normal_areas = [r for r in self.regions if r.type.value == 0]
                    if normal_areas:
                        area = min(normal_areas, key=lambda r: math.dist(point, (r.pos_x, r.pos_y)))
                        heading = -math.radians(area.ori_z)
                        slots = normal
                        marks = sorted(offset for offset, views in self.dividers[area.id] if len(views) >= 2)
                        dx, dy = point[0]-area.pos_x, point[1]-area.pos_y
                        along = dx*math.cos(heading) + dy*math.sin(heading)
                        for lo, hi in zip(marks, marks[1:]):
                            if lo <= along <= hi and 2.0 <= hi-lo <= 4.3:
                                mid = (lo+hi)/2
                                slots = [vehicle_obb_corners(area.pos_x+mid*math.cos(heading),
                                         area.pos_y+mid*math.sin(heading),heading,hi-lo,area.width)]
                                break
                        # 成排垂直车位的纵向与可观测隔线平行。
                        if len(marks) >= 2 and 4.0 < area.width < 9.0:
                            car = ObservedParkedVehicle(tag, *point, heading+math.pi/2, 4.6, 1.85,
                                                        sticker_color=color, vehicle_category=category)
                        decision=evaluate_parking_zone_violation(car,slots,restricted,shrink_margin_m=0.18)
                        # 白线区域的单个稀疏交点不能可靠区分车身是否压线；
                        # 几何判断须由独立近距轮缘定位复核，避免将干净的白线车位误报。
                        ground_agrees=sum(math.dist(point,g)<1.8 for g in track.ground_points)>=2
                        if decision.is_violation and (ground_agrees or
                                any(point_in_convex_polygon(*point,poly) for poly in restricted)
                                and False not in track.hatched_ground):
                            parked.append(tag)
            for key in violations:
                rule=self.rules[key]
                if point_in_convex_polygon(*point,self.polygons[self.rule_regions[key]]) and is_vehicle_violating_zone_rule(car,rule):
                    violations[key].append(tag)
        return sorted(parked),violations
