"""从官方实线折线计算车道内可用的横向偏移范围。"""
from collections import defaultdict
import math


class LaneClearance:
    cell = 8.0

    def __init__(self, roads):
        self.segments = defaultdict(list)
        seen = set()
        for road in roads:
            for lane in road.lanes:
                for border in (lane.left_border, lane.right_border):
                    if border.type.name not in {"MIDDLE_LINE", "SIDE_LINE", "SOLID_LINE"}:
                        continue
                    for a, b in zip(border.path_points, border.path_points[1:]):
                        key = tuple(sorted(((a.x,a.y),(b.x,b.y))))
                        if key in seen:
                            continue
                        seen.add(key)
                        dx,dy=b.x-a.x,b.y-a.y
                        length=math.hypot(dx,dy)
                        if length<0.05:
                            continue
                        segment=(a.x,a.y,dx/length,dy/length,length)
                        n=max(1,math.ceil(length/(self.cell*0.5)))
                        cells={self.tile(a.x+dx*i/n,a.y+dy*i/n) for i in range(n+1)}
                        for cell in cells:
                            self.segments[cell].append(segment)

    def tile(self,x,y):
        return math.floor(x/self.cell),math.floor(y/self.cell)

    def limits(self,point,half_width):
        tx,ty=self.tile(point.x,point.y)
        co,si=math.cos(point.yaw_rad),math.sin(point.yaw_rad)
        lower,upper=-0.45,0.45
        # 预留车身外侧及相邻采样之间的转弯扫掠空间。
        margin=half_width+0.34+min(0.25,2.8*abs(point.curvature))
        for i in (tx-1,tx,tx+1):
            for j in (ty-1,ty,ty+1):
                for x,y,ux,uy,length in self.segments.get((i,j),()):
                    if abs(ux*co+uy*si)<0.88:
                        continue
                    along=max(0.0,min(length,(point.x-x)*ux+(point.y-y)*uy))
                    dx,dy=x+along*ux-point.x,y+along*uy-point.y
                    if abs(dx*co+dy*si)>0.65:
                        continue
                    side=dy*co-dx*si
                    if 0.65<side<2.4:
                        upper=min(upper,side-margin)
                    elif -2.4<side<-0.65:
                        lower=max(lower,side+margin)
        lower=max(-0.45,min(0.45,lower))
        upper=max(-0.45,min(0.45,upper))
        if lower>upper:
            lower=upper=(lower+upper)/2
        return lower,upper
