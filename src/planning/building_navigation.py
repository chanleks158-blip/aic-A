"""由官方楼栋矩形与指令的单元号生成通道和门前停车位。"""
import heapq
import math
import re
from src.driving.geometry import vehicle_obb_corners, world_to_vehicle_frame, resample_polyline


def entrance_path(ego, building, buildings, instruction):
    yaw=-math.radians(building.ori_z)
    ux,uy=math.cos(yaw),math.sin(yaw)
    _,side=world_to_vehicle_frame(building.pos_x,building.pos_y,yaw,*ego)
    side=1 if side>=0 else -1
    match=re.search(r"([一二三四1234])单元",instruction.replace(" ",""))
    unit="一二三四".find(match[1])+1 if match and not match[1].isdigit() else int(match[1]) if match else 0
    # 门口侧沿建筑长轴分布。标牌提供更精确的到达点时由视觉修正。
    along=(unit-1.5)*building.length/2 if unit in (1,2) else 0
    outward=side*(building.width/2+3.5)
    target=(building.pos_x+along*ux-outward*uy,building.pos_y+along*uy+outward*ux)
    return path_around_buildings(ego,target,buildings)


def path_around_buildings(ego,target,buildings):
    obstacles=[(b.pos_x,b.pos_y,-math.radians(b.ori_z),b.length/2+2.1,b.width/2+2.1) for b in buildings]
    def clear(a,b):
        for cx,cy,heading,half_l,half_w in obstacles:
            ax,ay=world_to_vehicle_frame(cx,cy,heading,*a)
            bx,by=world_to_vehicle_frame(cx,cy,heading,*b)
            lo,hi=0.0,1.0
            for base,delta,size in ((ax,bx-ax,half_l),(ay,by-ay,half_w)):
                if abs(delta)<1e-8:
                    if abs(base)>=size:
                        hi=-1; break
                else:
                    t1,t2=(-size-base)/delta,(size-base)/delta
                    lo=max(lo,min(t1,t2)); hi=min(hi,max(t1,t2))
            if hi>lo+1e-7:
                return False
        return True
    points=[ego,target]
    for cx,cy,heading,hl,hw in obstacles:
        points.extend(vehicle_obb_corners(cx,cy,heading,2*hl+2.0,2*hw+2.0))
    queue=[(0.0,0)]
    prev={}
    best={0:0}
    while queue:
        dist,i=heapq.heappop(queue)
        if i==1:
            break
        if dist!=best[i]:
            continue
        for j,b in enumerate(points):
            cost=dist+math.dist(points[i],b)
            if cost<best.get(j,math.inf) and clear(points[i],b):
                best[j],prev[j]=cost,i
                heapq.heappush(queue,(cost,j))
    if 1 not in prev:
        return None,[]
    indices=[1]
    while indices[-1]:
        indices.append(prev[indices[-1]])
    # 分段线性加密，避免全局样条在楼体拐角过冲。
    coords=[points[i] for i in reversed(indices)]
    dense=[coords[0]]
    for a,b in zip(coords,coords[1:]):
        n=max(1,math.ceil(math.dist(a,b)/1.0))
        dense.extend([(a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n) for i in range(1,n+1)])
    return target,resample_polyline(dense)
